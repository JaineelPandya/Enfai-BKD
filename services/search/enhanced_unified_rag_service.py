"""
app/services/search/enhanced_unified_rag_service.py
Enhanced RAG service with improved confidence scoring, hallucination prevention,
and better answer generation.

Enhancements:
1. Enhanced confidence scoring with multiple factors
2. Multi-layer hallucination detection
3. Context-aware answer generation
4. Source citation tracking
5. Answer quality validation
"""

import json
import logging
import re
import time
from typing import Set, Dict, Any, List, Optional, Tuple

from langchain_core.prompts import PromptTemplate

from config.settings import settings
from core.llm_client import HybridLLMClient
from repositories.llm_audit_repository import LLMAuditRepository
from services.infra.reranker_service import rerank_items
from services.search.enhanced_hybrid_search import EnhancedHybridSearchService

logger = logging.getLogger(__name__)

# Enhanced evaluation metrics configuration
_NDCG_K: int = 5
_MRR_K: int = 1
_RECALL_K: int = 5

# Enhanced relevance thresholds
_MIN_RERANK_SCORE: float = 0.55
_RERANK_REL_DELTA: float = 0.30
_SCORE_GAP_THRESHOLD: float = 0.18
_MAX_GAP_CHUNKS: int = 3

# Enhanced hallucination detection patterns
_HALLUCINATION_PATTERNS = [
    r"\b(based on my (?:own )?knowledge)\b",
    r"\b(according to external sources)\b",
    r"\b(outside information)\b",
    r"\b(general knowledge)\b",
    r"\b(as an ai(?: language model)?)\b",
    r"\b(i do not have access to)\b",
    r"\b(i believe|I think)\b",
    r"\b(possibly|likely|probably)\b",
    r"\b(may be|seems like|appears to be)\b",
    r"\b(in my opinion)\b",
    r"\b(from what I understand)\b",
    r"\b(to the best of my knowledge)\b",
]

# Confidence scoring weights
_CONFIDENCE_WEIGHTS = {
    "semantic_score": 0.35,
    "keyword_score": 0.25,
    "rerank_score": 0.20,
    "answer_length": 0.10,
    "source_citations": 0.10,
}

# Minimum answer length for confidence
_MIN_ANSWER_LENGTH = 50


class EnhancedUnifiedRAGService:
    """Enhanced RAG service with improved confidence scoring and hallucination prevention."""
    
    def __init__(self):
        self.search = EnhancedHybridSearchService()
        self._client = HybridLLMClient()
        self.prompt = PromptTemplate(
            input_variables=["context", "query"],
            template=self._build_enhanced_prompt(),
        )
    
    def _build_enhanced_prompt(self) -> str:
        """Build enhanced prompt with better instructions."""
        return """
You are an enforcement and regulatory intelligence assistant.
Answer clearly and concisely in a structured Markdown format. Provide an overall summary of BOTH the retrieved Inspection Cases and Regulatory Circulars.

RULES:
1. Return responses in a structured Markdown format.
2. Group the summary logically based on what records were actually retrieved.
3. Provide a synthesized "Overall Conclusion" at the end.
4. Improve answer confidence by using ONLY retrieved evidence.
5. CRITICAL: If the context contains NO inspection cases, then completely OMIT the "Inspection Cases Summary" section.
6. The context contains the ACTUAL total number of matching records found in the database. Use THAT number when stating totals.
7. STRICT LENGTH LIMIT: Keep the full response under 400 words total. Use a maximum of 4 bullet points per section.
8. CRITICAL: If a retrieved chunk does not contain information directly relevant to the user's query, DO NOT cite it.
9. If the evidence is insufficient to answer the query, explicitly state: "I could not find sufficient information in the indexed documents to answer this query."
10. DO NOT infer or assume information not explicitly stated in the retrieved chunks.
11. Where appropriate, provide the source/circular/chunk reference (e.g., "Circular No. NSE/CML/2024/12").
12. For each claim, cite the specific source document(s) that support it.
13. If you cannot find specific information about a subtopic, explicitly state "Not mentioned in retrieved documents" for that section.

User Query:
{query}

Retrieved Records:
{context}

Format your response exactly like this:

### 1. Inspection Cases Summary
[Summarize the common violations and findings from the cases with source citations]

### 2. Regulatory Circulars Summary
[Summarize the rules, guidelines, or frameworks from the circulars with source citations]

### 3. Overall Conclusion
[Synthesize how the circulars relate to the inspection cases based on the query]
"""
    
    def ask(self, query: str, from_date: Optional[str] = None, to_date: Optional[str] = None,
            include_inspection: bool = True, authorities: Optional[List[str]] = None) -> Dict[str, Any]:
        """Ask a question and get an enhanced answer with confidence scoring."""
        start_time = time.time()
        
        search_results, deduped = self._run_search(query, from_date, to_date, include_inspection, authorities)
        all_cases, all_circulars = self._split_results(deduped)
        
        # Apply cross-encoder re-ranking
        if all_cases:
            all_cases, _ = rerank_items(
                query=query,
                items=all_cases,
                text_fn=lambda x: f"{x.get('title', '')} {x.get('summary', '')}",
                min_score=_MIN_RERANK_SCORE,
                rel_delta=_RERANK_REL_DELTA,
            )
        
        if all_circulars:
            all_circulars, _ = rerank_items(
                query=query,
                items=all_circulars,
                text_fn=lambda x: f"{x.get('title', '')} {x.get('summary', '')}",
                min_score=_MIN_RERANK_SCORE,
                rel_delta=_RERANK_REL_DELTA,
            )
        
        # Filter by relevance
        all_cases = self._filter_by_relevance(all_cases)
        all_circulars = self._filter_by_relevance(all_circulars)
        
        # Apply score gap detection
        all_cases = self._apply_score_gap_detection(all_cases)
        all_circulars = self._apply_score_gap_detection(all_circulars)
        
        # Dynamic context selection
        top_cases = all_cases[:2] if all_cases else []
        top_circulars = all_circulars[:2] if all_circulars else []
        top_chunks = top_cases + top_circulars
        
        if not top_chunks:
            return {
                "query": query,
                "execution_time": round(time.time() - start_time, 2),
                "metrics": search_results.get("metrics", {}),
                "retrieved_chunks": 0,
                "documents": [],
                "confidence_score": 0.0,
                "hallucination_detected": True,
                "answer": "No relevant records found for your query",
            }
        
        # Build context and generate answer
        context = self.build_context(top_chunks, total_cases=len(all_cases), total_circulars=len(all_circulars))
        prompt_val = self.prompt.format(query=query, context=context)
        
        answer = self._client.invoke(prompt_val)
        answer = answer.replace("\\n", "\n")
        answer = re.sub(r'(?<!\n)\n?###', '\n\n###', answer)
        
        # Compute confidence score
        confidence_score = self._compute_confidence_score(top_chunks, answer, search_results)
        
        # Detect hallucination
        hallucination_detected = self._detect_hallucination(answer, top_chunks, search_results)
        
        execution_time = round(time.time() - start_time, 2)
        self._audit(query, answer, execution_time)
        
        # Compute evaluation metrics
        query_type = search_results.get("query_type", "conceptual")
        eval_metrics = self.compute_evaluation_metrics(search_results, query_type, k=_NDCG_K)
        
        return {
            "query": query,
            "answer": answer,
            "execution_time": execution_time,
            "metrics": search_results.get("metrics", {}),
            "retrieved_chunks": len(top_chunks),
            "documents": top_chunks,
            "confidence_score": confidence_score,
            "hallucination_detected": hallucination_detected,
            "evaluation_metrics": eval_metrics,
        }
    
    def ask_stream(self, query: str, from_date: Optional[str] = None, to_date: Optional[str] = None,
                   include_inspection: bool = True, authorities: Optional[List[str]] = None):
        """Stream answer with progress updates."""
        start_time = time.time()
        
        yield f"data: {json.dumps({'progress': 10, 'message': 'Executing unified semantic search...'})}\n\n"
        
        search_results, deduped_chunks = self._run_search(
            query, from_date, to_date, include_inspection, authorities
        )
        
        yield f"data: {json.dumps({'progress': 40, 'message': 'Processing circular results...'})}\n\n"
        
        all_cases, all_circulars = self._split_results(deduped_chunks)
        
        # Apply re-ranking
        if all_cases:
            all_cases, _ = rerank_items(
                query=query,
                items=all_cases,
                text_fn=lambda x: f"{x.get('title', '')} {x.get('summary', '')}",
                min_score=_MIN_RERANK_SCORE,
                rel_delta=_RERANK_REL_DELTA,
            )
        
        if all_circulars:
            all_circulars, _ = rerank_items(
                query=query,
                items=all_circulars,
                text_fn=lambda x: f"{x.get('title', '')} {x.get('summary', '')}",
                min_score=_MIN_RERANK_SCORE,
                rel_delta=_RERANK_REL_DELTA,
            )
        
        # Filter by relevance
        all_cases = self._filter_by_relevance(all_cases)
        all_circulars = self._filter_by_relevance(all_circulars)
        
        # Apply score gap detection
        all_cases = self._apply_score_gap_detection(all_cases)
        all_circulars = self._apply_score_gap_detection(all_circulars)
        
        # Dynamic context selection
        top_cases = all_cases[:2] if all_cases else []
        top_circulars = all_circulars[:2] if all_circulars else []
        top_chunks = top_cases + top_circulars
        
        logger.info(
            "[EnhancedRAG] Raw retrieval: %d cases / %d circulars | After re-ranking: %d cases / %d circulars | "
            "Sending to LLM: %d cases / %d circulars",
            len(all_cases), len(all_circulars), len(top_cases), len(top_circulars),
        )
        
        # Nothing relevant survived retrieval
        if not top_chunks:
            if from_date or to_date:
                message = "No records found for selected date range"
            else:
                message = "No relevant records found for your query"
            
            query_type = search_results.get("query_type", "conceptual")
            eval_metrics = self.compute_evaluation_metrics(search_results, query_type, k=_NDCG_K)
            
            resp = {
                "query": query,
                "answer": message,
                "execution_time": round(time.time() - start_time, 2),
                "metrics": search_results.get("metrics", {}),
                "retrieved_chunks": 0,
                "documents": [],
                "inspection_cases": [],
                "confidence_score": 0.0,
                "hallucination_detected": True,
                "evaluation_metrics": eval_metrics,
            }
            yield f"data: {json.dumps({'progress': 100, 'message': 'Complete', 'data': resp})}\n\n"
            return
        
        yield f"data: {json.dumps({'progress': 85, 'message': 'Generating AI Summary...'})}\n\n"
        
        context = self.build_context(
            top_chunks, total_cases=len(all_cases), total_circulars=len(all_circulars)
        )
        prompt_val = self.prompt.format(query=query, context=context)
        
        answer = ""
        try:
            for chunk in self._client.stream(prompt_val):
                answer += chunk
                yield f"data: {json.dumps({'progress': 90, 'message': 'Generating...', 'answer': answer})}\n\n"
        except Exception as e:
            logger.error("[EnhancedRAG] LLM streaming failed: %s", e)
            if not answer:
                answer = "AI summary is temporarily unavailable. The retrieved records are listed below."
        
        answer = answer.replace("\\n", "\n")
        answer = re.sub(r'(?<!\n)\n?###', '\n\n###', answer)
        
        # Compute confidence score
        confidence_score = self._compute_confidence_score(top_chunks, answer, search_results)
        
        # Detect hallucination
        hallucination_detected = self._detect_hallucination(answer, top_chunks, search_results)
        
        execution_time = round(time.time() - start_time, 2)
        self._audit(query, answer, execution_time)
        
        # Compute evaluation metrics
        query_type = search_results.get("query_type", "conceptual")
        eval_metrics = self.compute_evaluation_metrics(search_results, query_type, k=_NDCG_K)
        
        resp = {
            "query": query,
            "answer": answer,
            "execution_time": execution_time,
            "metrics": search_results.get("metrics", {}),
            "retrieved_chunks": len(top_chunks),
            "documents": all_circulars,
            "inspection_cases": all_cases,
            "confidence_score": confidence_score,
            "hallucination_detected": hallucination_detected,
            "evaluation_metrics": eval_metrics,
        }
        
        yield f"data: {json.dumps({'progress': 100, 'message': 'Complete', 'data': resp})}\n\n"
    
    def ask_stream_no_llm(self, query: str, from_date: Optional[str] = None, to_date: Optional[str] = None,
                          include_inspection: bool = True, authorities: Optional[List[str]] = None):
        """Stream results without LLM (for circular-only display)."""
        start_time = time.time()
        
        yield f"data: {json.dumps({'progress': 10, 'message': 'Executing search...'})}\n\n"
        
        search_results, deduped_chunks = self._run_search(
            query, from_date, to_date, include_inspection, authorities
        )
        
        yield f"data: {json.dumps({'progress': 60, 'message': 'Processing results...'})}\n\n"
        
        cases_list, circular_list = self._split_results(deduped_chunks)
        
        logger.info(
            "[EnhancedRAG/no-llm] %d cases / %d circulars returned (LLM skipped)",
            len(cases_list), len(circular_list),
        )
        
        resp = {
            "query": query,
            "execution_time": round(time.time() - start_time, 2),
            "metrics": search_results.get("metrics", {}),
            "retrieved_chunks": len(deduped_chunks),
            "documents": circular_list,
            "inspection_cases": cases_list,
            "confidence_score": 0.0,
            "hallucination_detected": False,
        }
        
        yield f"data: {json.dumps({'progress': 100, 'message': 'Complete', 'data': resp})}\n\n"
    
    def _run_search(self, query: str, from_date: Optional[str], to_date: Optional[str],
                   include_inspection: bool, authorities: Optional[List[str]]) -> Tuple[Dict, List]:
        """Run enhanced search and return results."""
        search_results = self.search.search(
            query,
            from_date=from_date,
            to_date=to_date,
            include_inspection=include_inspection,
            authorities=authorities,
        )
        deduped = self._dedupe(search_results.get("hybrid_results", []))
        return search_results, deduped
    
    def _dedupe(self, chunks: List[Dict]) -> List[Dict]:
        """Deduplicate chunks by map_id, url, or case_id+title combination."""
        seen: Set = set()
        out = []
        for chunk in chunks:
            key = chunk.get("map_id") or chunk.get("url") or f"{chunk.get('case_id')}_{chunk.get('title')}"
            if key in seen:
                continue
            seen.add(key)
            out.append(chunk)
        return out
    
    def _filter_by_relevance(self, chunks: List[Dict], min_score: float = _MIN_RERANK_SCORE) -> List[Dict]:
        """Filter chunks by minimum cross-encoder relevance score."""
        if not chunks:
            return []
        
        if not all("rerank_score" in c for c in chunks):
            return chunks
        
        best_score = max(c["rerank_score"] for c in chunks)
        rel_threshold = best_score - _RERANK_REL_DELTA
        
        filtered = [
            c for c in chunks
            if c["rerank_score"] >= min_score and c["rerank_score"] >= rel_threshold
        ]
        
        logger.info(
            f"[EnhancedRAG] Relevance filter: {len(chunks)} -> {len(filtered)} "
            f"(min={min_score}, best={best_score:.3f}, rel_threshold={rel_threshold:.3f})"
        )
        
        return filtered
    
    def _apply_score_gap_detection(self, chunks: List[Dict]) -> List[Dict]:
        """Apply score gap detection to stop including lower-quality results."""
        if not chunks or len(chunks) < 2:
            return chunks
        
        if not all("rerank_score" in c for c in chunks):
            return chunks
        
        sorted_chunks = sorted(chunks, key=lambda x: x.get("rerank_score", 0), reverse=True)
        
        gap_index = None
        for i in range(1, len(sorted_chunks)):
            score_drop = sorted_chunks[i - 1]["rerank_score"] - sorted_chunks[i]["rerank_score"]
            
            if score_drop >= _SCORE_GAP_THRESHOLD:
                gap_index = i
                logger.info(
                    f"[EnhancedRAG] Score gap detected after chunk {i}: "
                    f"{sorted_chunks[i-1]['rerank_score']:.3f} -> {sorted_chunks[i]['rerank_score']:.3f} "
                    f"(drop={score_drop:.3f})"
                )
                break
        
        if gap_index is None:
            return sorted_chunks
        
        result = sorted_chunks[:gap_index + _MAX_GAP_CHUNKS]
        return result
    
    def _split_results(self, chunks: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """Split results into inspection cases and circulars."""
        cases = [c for c in chunks if self._is_case(c)]
        circulars = [c for c in chunks if not self._is_case(c)]
        return cases, circulars
    
    def _is_case(self, chunk: Dict) -> bool:
        """Check if chunk is an inspection case."""
        return bool(chunk.get("case_id")) or str(chunk.get("authority", "")).lower() == "inspection"
    
    def build_context(self, search_results: List[Dict], total_cases: Optional[int] = None,
                     total_circulars: Optional[int] = None) -> str:
        """Build enhanced context for LLM."""
        if not search_results:
            return "No relevant records found."
        
        cases = []
        circulars = []
        
        for index, item in enumerate(search_results, start=1):
            title = item.get("title", "NA")
            summary = self._clean_summary(item.get("summary", ""))
            
            if self._is_case(item):
                case_id = item.get("case_id", "NA")
                status = item.get("status", "NA")
                cases.append(
                    f"RECORD {index} [CASE]\nID: {case_id}\nTitle/Violation: {title}\n"
                    f"Status: {status}\nSummary: {summary}\n"
                )
            else:
                circ_no = item.get("circular_no") or "NA"
                dept = item.get("department") or "NA"
                circulars.append(
                    f"RECORD {index} [CIRCULAR]\nTitle: {title}\nDept: {dept}\n"
                    f"Circular No: {circ_no}\nSummary: {summary}\n"
                )
        
        context_str = ""
        if total_cases is not None and total_circulars is not None:
            if cases:
                context_str += (
                    f"TOTAL MATCHES FOUND IN DATABASE: {total_cases} Inspection Cases "
                    f"and {total_circulars} Regulatory Circulars.\n"
                )
            else:
                context_str += f"TOTAL MATCHES FOUND IN DATABASE: {total_circulars} Regulatory Circulars.\n"
        
        context_str += "Below is a sample of the top records for summarization:\n\n"
        
        if cases:
            context_str += "--- INSPECTION CASES ---\n"
            context_str += "\n".join(cases)
            context_str += "\n"
        
        context_str += "--- REGULATORY CIRCULARS ---\n"
        if circulars:
            context_str += "\n".join(circulars)
        else:
            context_str += "None retrieved.\n"
        
        return context_str
    
    def _clean_summary(self, summary: str) -> str:
        """Clean summary text."""
        if not summary or "AI Summary is currently being generated" in summary:
            return "(summary not available yet)"
        return summary[:600]
    
    def _audit(self, query: str, answer: str, execution_time: float):
        """Log LLM audit information."""
        try:
            LLMAuditRepository.save(
                query_text=query,
                response_text=answer,
                execution_time=execution_time,
                model_name=settings.effective_model_answer,
            )
        except Exception as e:
            logger.warning("[EnhancedRAG] LLM audit save failed: %s", e)
    
    def _compute_confidence_score(self, chunks: List[Dict], answer: str,
                                  search_results: Dict) -> float:
        """Compute enhanced confidence score based on multiple factors."""
        if not chunks:
            return 0.0
        
        # Base confidence from semantic scores
        semantic_scores = [c.get("semantic_score", 0) for c in chunks]
        avg_semantic = sum(semantic_scores) / len(semantic_scores) if semantic_scores else 0
        
        # Base confidence from keyword scores
        keyword_scores = [c.get("keyword_score", 0) for c in chunks]
        avg_keyword = sum(keyword_scores) / len(keyword_scores) if keyword_scores else 0
        
        # Base confidence from rerank scores
        rerank_scores = [c.get("rerank_score", 0) for c in chunks]
        avg_rerank = sum(rerank_scores) / len(rerank_scores) if rerank_scores else 0
        
        # Answer length factor
        answer_length = len(answer.split())
        answer_length_factor = min(1.0, answer_length / 100)  # Max factor at 100 words
        
        # Source citations factor
        source_citations = self._count_source_citations(answer)
        citation_factor = min(1.0, source_citations / 5)  # Max factor at 5 citations
        
        # Compute weighted confidence
        confidence = (
            _CONFIDENCE_WEIGHTS["semantic_score"] * avg_semantic +
            _CONFIDENCE_WEIGHTS["keyword_score"] * avg_keyword +
            _CONFIDENCE_WEIGHTS["rerank_score"] * avg_rerank +
            _CONFIDENCE_WEIGHTS["answer_length"] * answer_length_factor +
            _CONFIDENCE_WEIGHTS["source_citations"] * citation_factor
        )
        
        return round(min(1.0, max(0.0, confidence)), 2)
    
    def _count_source_citations(self, answer: str) -> int:
        """Count number of source citations in answer."""
        # Count circular citations
        circular_citations = len(re.findall(r"Circular\s*(?:No\.?\s*)?([A-Z0-9/\-_]+)", answer, re.IGNORECASE))
        
        # Count case citations
        case_citations = len(re.findall(r"Case:\s*([A-Za-z0-9\-_/]+)", answer, re.IGNORECASE))
        
        return circular_citations + case_citations
    
    def _detect_hallucination(self, answer: str, chunks: List[Dict],
                             search_results: Dict) -> bool:
        """Detect potential hallucination in answer."""
        if not answer or not chunks:
            return False
        
        answer_lower = answer.lower()
        
        # Check for hallucination patterns
        for pattern in _HALLUCINATION_PATTERNS:
            if re.search(pattern, answer_lower, re.IGNORECASE):
                logger.warning(f"[EnhancedRAG] Hallucination detected: pattern matched '{pattern}'")
                return True
        
        # Check for unfilled template placeholders
        if re.search(r"\[\s*(?:write|summari[sz]e|insert|replace|describe|list|state|provide)\b[^\]]*\]", answer_lower):
            logger.warning("[EnhancedRAG] Hallucination detected: unfilled template placeholder")
            return True
        
        # Check if answer mentions specific details not in chunks
        chunk_texts = " ".join([c.get("summary", "") + " " + c.get("title", "") for c in chunks])
        chunk_words = set(chunk_texts.lower().split())
        answer_words = set(answer_lower.split())
        
        # If answer contains many words not in chunks, it may be hallucinating
        new_words = answer_words - chunk_words
        if len(answer_words) > 0:
            new_word_ratio = len(new_words) / len(answer_words)
            if new_word_ratio > 0.7:
                logger.warning(f"[EnhancedRAG] Hallucination detected: {new_word_ratio:.2%} new words")
                return True
        
        # Check for citations to non-existent sources
        cited_circulars = set(re.findall(r"Circular\s*(?:No\.?\s*)?([A-Z0-9/\-_]+)", answer, re.IGNORECASE))
        cited_cases = set(re.findall(r"Case:\s*([A-Za-z0-9\-_/]+)", answer, re.IGNORECASE))
        
        retrieved_circulars = {c.get("circular_no", "").upper() for c in chunks if c.get("circular_no")}
        retrieved_cases = {c.get("case_id", "").upper() for c in chunks if c.get("case_id")}
        
        if cited_circulars and not cited_circulars.intersection(retrieved_circulars):
            logger.warning(f"[EnhancedRAG] Hallucination detected: cited circulars not in context")
            return True
        
        if cited_cases and not cited_cases.intersection(retrieved_cases):
            logger.warning(f"[EnhancedRAG] Hallucination detected: cited cases not in context")
            return True
        
        return False
    
    def _compute_relevant_ids(self, search_results: Dict, query_type: str = "conceptual") -> Set[str]:
        """Compute set of relevant IDs based on query type."""
        relevant_ids: Set[str] = set()
        
        circular_no = None
        for item in search_results.get("hybrid_results", []):
            if item.get("circular_no"):
                circular_no = item.get("circular_no")
                break
        
        if query_type == "exact_lookup" and circular_no:
            for item in search_results.get("hybrid_results", []):
                item_id = item.get("map_id") or item.get("url") or f"{item.get('case_id')}_{item.get('title')}"
                if item.get("circular_no") == circular_no:
                    relevant_ids.add(item_id)
        else:
            for item in search_results.get("hybrid_results", []):
                item_id = item.get("map_id") or item.get("url") or f"{item.get('case_id')}_{item.get('title')}"
                relevant_ids.add(item_id)
        
        return relevant_ids
    
    def compute_evaluation_metrics(self, search_results: Dict, query_type: str = "conceptual",
                                   k: int = _NDCG_K) -> Dict[str, float]:
        """Compute evaluation metrics (NDCG@K, MRR, Recall@K)."""
        hybrid_results = search_results.get("hybrid_results", [])
        
        if not hybrid_results:
            return {
                "ndcg_at_k": 0.0,
                "mrr": 0.0,
                "recall_at_k": 0.0,
            }
        
        relevant_ids = self._compute_relevant_ids(search_results, query_type)
        
        # Compute metrics using search service methods
        ndcg = self.search.compute_ndcg_at_k(hybrid_results, relevant_ids, k)
        mrr = self.search.compute_mrr(hybrid_results, relevant_ids, k)
        recall = self.search.compute_recall_at_k(hybrid_results, relevant_ids, k)
        
        return {
            "ndcg_at_k": round(ndcg, 4),
            "mrr": round(mrr, 4),
            "recall_at_k": round(recall, 4),
        }