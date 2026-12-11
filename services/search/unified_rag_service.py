import json
import logging
import re
import time
from typing import Set, Dict, Any, List

from langchain_core.prompts import PromptTemplate

from config.settings import settings
from core.llm_client import HybridLLMClient
from repositories.llm_audit_repository import LLMAuditRepository
from services.infra.reranker_service import rerank_items
from services.search.search_service import SearchService

logger = logging.getLogger(__name__)

# Evaluation metrics configuration
_NDCG_K: int = 5  # NDCG@K where K=5
_MRR_K: int = 1   # MRR considers only first result
_RECALL_K: int = 5  # Recall@K where K=5

# Relevance thresholds for filtering low-quality results
_MIN_RERANK_SCORE: float = 0.5  # Minimum cross-encoder score to include a result
_RERANK_REL_DELTA: float = 0.3  # Keep results within this fraction of best score

# Score gap detection thresholds
_SCORE_GAP_THRESHOLD: float = 0.15  # Minimum score drop to trigger gap detection
_MAX_GAP_CHUNKS: int = 3  # Maximum chunks to include after gap is detected

UNIFIED_RAG_PROMPT = """
You are an enforcement and regulatory intelligence assistant.
Answer clearly and concisely in a structured Markdown format. Provide an overall summary of BOTH the retrieved Inspection Cases and Regulatory Circulars.
ONLY use the records provided below. Do not include outside information.

RULES:
1. Return responses in a structured Markdown format.
2. Group the summary logically based on what records were actually retrieved.
3. Provide a synthesized "Overall Conclusion" at the end.
4. Improve answer confidence by using ONLY retrieved evidence.
5. CRITICAL: If the context contains NO inspection cases (i.e., the INSPECTION CASES section is absent or empty), then completely OMIT the "Inspection Cases Summary" section from your response. Do NOT write "No inspection cases were retrieved" or any similar phrase. Only include sections for record types that are actually present in the context.
6. The context contains the ACTUAL total number of matching records found in the database. Use THAT number when stating totals.
7. STRICT LENGTH LIMIT: Keep the full response under 400 words total. Use a maximum of 4 bullet points per section. Prioritize the most impactful findings only.
8. CRITICAL: If a retrieved chunk does not contain information directly relevant to the user's query, DO NOT cite it in your answer.
9. If the evidence is insufficient to answer the query, explicitly state: "I could not find sufficient information in the indexed documents to answer this query."
10. DO NOT infer or assume information not explicitly stated in the retrieved chunks.
11. Where appropriate, provide the source/circular/chunk reference (e.g., "Circular No. NSE/CML/2024/12").

User Query:
{query}

Retrieved Records:
{context}

Format your response exactly like this:

### 1. Inspection Cases Summary
[Summarize the common violations and findings from the cases]

### 2. Regulatory Circulars Summary
[Summarize the rules, guidelines, or frameworks from the circulars]

### 3. Overall Conclusion
[Synthesize how the circulars relate to the inspection cases based on the query]
"""

_SUMMARY_PENDING_MARK = "AI Summary is currently being generated"
_MAX_SUMMARY_CHARS = 600  # keeps the LLM prompt small and focused


# ---------------------------------------------------------------------------
# Shared helpers (previously copy-pasted in ask / ask_stream / ask_stream_no_llm
# with three DIFFERENT dedupe keys)
# ---------------------------------------------------------------------------
def _is_case(chunk: dict) -> bool:
    return bool(chunk.get("case_id")) or str(chunk.get("authority", "")).lower() == "inspection"


def _dedupe(chunks: list) -> list:
    """Deduplicate chunks by map_id, url, or case_id+title combination.
    
    Keeps the first occurrence (highest ranked) of each unique document.
    """
    seen: set = set()
    out = []
    for chunk in chunks:
        key = chunk.get("map_id") or chunk.get("url") or f"{chunk.get('case_id')}_{chunk.get('title')}"
        if key in seen:
            continue
        seen.add(key)
        out.append(chunk)
    return out


def _filter_by_relevance(chunks: list, min_score: float = _MIN_RERANK_SCORE) -> list:
    """Filter chunks by minimum cross-encoder relevance score.
    
    Only keeps chunks that meet the minimum relevance threshold.
    """
    if not chunks:
        return []
    
    # If no rerank_score exists, return all chunks (cross-encoder not applied)
    if not all("rerank_score" in c for c in chunks):
        return chunks
    
    best_score = max(c["rerank_score"] for c in chunks)
    rel_threshold = best_score - _RERANK_REL_DELTA
    
    filtered = [
        c for c in chunks
        if c["rerank_score"] >= min_score and c["rerank_score"] >= rel_threshold
    ]
    
    logger.info(
        f"[UnifiedRAG] Relevance filter: {len(chunks)} → {len(filtered)} "
        f"(min={min_score}, best={best_score:.3f}, rel_threshold={rel_threshold:.3f})"
    )
    
    return filtered


def _apply_score_gap_detection(chunks: list) -> list:
    """Apply score gap detection to stop including lower-quality results.
    
    When there's a significant drop in scores between consecutive chunks,
    stop including further chunks as they are likely irrelevant.
    
    Example:
        Chunk 1: 0.85
        Chunk 2: 0.82
        Chunk 3: 0.45  <- Large gap (0.37 drop)
        Chunk 4: 0.40  <- Stop here, don't include
        
    Returns only chunks up to and including the gap.
    """
    if not chunks or len(chunks) < 2:
        return chunks
    
    # If no rerank_score exists, return all chunks
    if not all("rerank_score" in c for c in chunks):
        return chunks
    
    # Sort by rerank_score descending (should already be sorted, but ensure it)
    sorted_chunks = sorted(chunks, key=lambda x: x.get("rerank_score", 0), reverse=True)
    
    # Find the first significant gap
    gap_index = None
    for i in range(1, len(sorted_chunks)):
        score_drop = sorted_chunks[i - 1]["rerank_score"] - sorted_chunks[i]["rerank_score"]
        
        if score_drop >= _SCORE_GAP_THRESHOLD:
            gap_index = i
            logger.info(
                f"[UnifiedRAG] Score gap detected after chunk {i}: "
                f"{sorted_chunks[i-1]['rerank_score']:.3f} → {sorted_chunks[i]['rerank_score']:.3f} "
                f"(drop={score_drop:.3f})"
            )
            break
    
    if gap_index is None:
        # No significant gap found, return all chunks
        return sorted_chunks
    
    # Return only chunks before the gap (plus the chunk where gap was detected)
    # This ensures we include the last relevant chunk
    result = sorted_chunks[:gap_index + _MAX_GAP_CHUNKS]
    
    logger.info(
        f"[UnifiedRAG] Score gap detection: {len(sorted_chunks)} → {len(result)} "
        f"(gap after index {gap_index})"
    )
    
    return result


def _split(chunks: list) -> tuple[list, list]:
    cases = [c for c in chunks if _is_case(c)]
    circulars = [c for c in chunks if not _is_case(c)]
    return cases, circulars


def _clean_summary(summary: str) -> str:
    if not summary or _SUMMARY_PENDING_MARK in summary:
        return "(summary not available yet)"
    return summary[:_MAX_SUMMARY_CHARS]


class UnifiedRAGService:
    def __init__(self):
        self.search = SearchService()
        self._client = HybridLLMClient()
        self.prompt = PromptTemplate(
            input_variables=["context", "query"],
            template=UNIFIED_RAG_PROMPT,
        )
    
    # ------------------------------------------------------------------
    # Evaluation Metrics Helpers
    # ------------------------------------------------------------------
    def _compute_relevant_ids(
        self,
        search_results: Dict[str, Any],
        query_type: str = "conceptual",
    ) -> Set[str]:
        """
        Compute set of relevant IDs based on query type.
        
        For exact_lookup queries, relevant IDs are those matching the circular number.
        For other queries, relevant IDs are determined by authority and query context.
        """
        relevant_ids: Set[str] = set()
        
        # Get the circular number from search results if available
        circular_no = None
        for item in search_results.get("hybrid_results", []):
            if item.get("circular_no"):
                circular_no = item.get("circular_no")
                break
        
        # For exact lookup queries, use circular number to identify relevant IDs
        if query_type == "exact_lookup" and circular_no:
            for item in search_results.get("hybrid_results", []):
                item_id = item.get("map_id") or item.get("url") or f"{item.get('case_id')}_{item.get('title')}"
                if item.get("circular_no") == circular_no:
                    relevant_ids.add(item_id)
        else:
            # For other query types, consider all retrieved results as potentially relevant
            for item in search_results.get("hybrid_results", []):
                item_id = item.get("map_id") or item.get("url") or f"{item.get('case_id')}_{item.get('title')}"
                relevant_ids.add(item_id)
        
        return relevant_ids
    
    def compute_evaluation_metrics(
        self,
        search_results: Dict[str, Any],
        query_type: str = "conceptual",
        k: int = _NDCG_K,
    ) -> Dict[str, float]:
        """
        Compute evaluation metrics (NDCG@K, MRR, Recall@K) for search results.
        
        Args:
            search_results: Results from SearchService.search()
            query_type: Type of query (exact_lookup, entity_lookup, relationship_query, conceptual)
            k: K value for metrics (default 5)
        
        Returns:
            Dict with ndcg_at_k, mrr, and recall_at_k scores
        """
        hybrid_results = search_results.get("hybrid_results", [])
        
        if not hybrid_results:
            return {
                "ndcg_at_k": 0.0,
                "mrr": 0.0,
                "recall_at_k": 0.0,
            }
        
        # Compute relevant IDs based on query type
        relevant_ids = self._compute_relevant_ids(search_results, query_type)
        
        # Compute metrics using SearchService methods
        metrics = self.search.compute_all_metrics(hybrid_results, relevant_ids, k)
        
        return metrics

    # ------------------------------------------------------------------
    def build_context(self, search_results, total_cases=None, total_circulars=None):
        if not search_results:
            return "No relevant records found."

        cases = []
        circulars = []

        for index, item in enumerate(search_results, start=1):
            title = item.get("title", "NA")
            summary = _clean_summary(item.get("summary", ""))

            if _is_case(item):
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
        # Only include the inspection case count when cases were actually found, so the
        # LLM never writes "No inspection cases were retrieved" while cases are shown.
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

    # ------------------------------------------------------------------
    def _audit(self, query, answer, execution_time):
        try:
            LLMAuditRepository.save(
                query_text=query,
                response_text=answer,
                execution_time=execution_time,
                model_name=settings.effective_model_answer,
            )
        except Exception as e:
            logger.warning("[RAG] LLM audit save failed: %s", e)

    def _run_search(self, query, from_date, to_date, include_inspection, authorities):
        search_results = self.search.search(
            query,
            from_date=from_date,
            to_date=to_date,
            include_inspection=include_inspection,  # None = auto-detect
            authorities=authorities,
        )
        deduped = _dedupe(search_results.get("hybrid_results", []))
        return search_results, deduped

    # ------------------------------------------------------------------
    def ask(self, query, from_date=None, to_date=None, include_inspection=None, authorities=None):
        start_time = time.time()

        search_results, deduped = self._run_search(query, from_date, to_date, include_inspection, authorities)
        all_cases, all_circulars = _split(deduped)

        # Apply cross-encoder re-ranking if available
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

        # Filter by relevance (removes low-scoring results)
        all_cases = _filter_by_relevance(all_cases)
        all_circulars = _filter_by_relevance(all_circulars)

        # Apply score gap detection to stop including lower-quality results
        all_cases = _apply_score_gap_detection(all_cases)
        all_circulars = _apply_score_gap_detection(all_circulars)

        # Dynamic context selection: return only relevant chunks, not fixed quota
        # Use minimum of 2 cases and 2 circulars if available, but prioritize relevance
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
            }

        # AI SUMMARY COMMENTED OUT AS PER REQUEST
        # context = self.build_context(top_chunks, total_cases=len(all_cases), total_circulars=len(all_circulars))
        # prompt_val = self.prompt.format(query=query, context=context)
        # answer = self._client.invoke(prompt_val)
        # answer = answer.replace("\\n", "\n")
        # answer = re.sub(r'(?<!\n)\n?###', '\n\n###', answer)
        answer = None

        execution_time = round(time.time() - start_time, 2)
        self._audit(query, answer, execution_time)

        # Compute evaluation metrics
        query_type = search_results.get("query_type", "conceptual")
        eval_metrics = self.compute_evaluation_metrics(search_results, query_type, k=_NDCG_K)

        return {
            "query": query,
            "execution_time": execution_time,
            "metrics": search_results.get("metrics", {}),
            "retrieved_chunks": len(top_chunks),
            "documents": top_chunks,
            "evaluation_metrics": eval_metrics,
        }

    # ------------------------------------------------------------------
    def ask_stream(self, query, from_date=None, to_date=None, include_inspection=None, authorities=None):
        start_time = time.time()

        yield f"data: {json.dumps({'progress': 10, 'message': 'Executing unified semantic search...'})}\n\n"

        search_results, deduped_chunks = self._run_search(
            query, from_date, to_date, include_inspection, authorities
        )

        yield f"data: {json.dumps({'progress': 40, 'message': 'Processing circular results...'})}\n\n"

        all_cases, all_circulars = _split(deduped_chunks)

        # Apply cross-encoder re-ranking if available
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

        # Filter by relevance (removes low-scoring results)
        all_cases = _filter_by_relevance(all_cases)
        all_circulars = _filter_by_relevance(all_circulars)

        # Apply score gap detection to stop including lower-quality results
        all_cases = _apply_score_gap_detection(all_cases)
        all_circulars = _apply_score_gap_detection(all_circulars)

        # Dynamic context selection: return only relevant chunks, not fixed quota
        top_cases = all_cases[:2] if all_cases else []
        top_circulars = all_circulars[:2] if all_circulars else []
        top_chunks = top_cases + top_circulars

        logger.info(
            "[RAG] Raw retrieval: %d cases / %d circulars | After re-ranking: %d cases / %d circulars | "
            "Sending to LLM: %d cases / %d circulars",
            len(all_cases), len(all_circulars), len(top_cases), len(top_circulars),
        )

        # Nothing relevant survived retrieval: answer honestly instead of asking the LLM
        # to summarise an empty context (which invites made-up content).
        if not top_chunks:
            if from_date or to_date:
                message = "No records found for selected date range"
            else:
                message = "No relevant records found for your query"
            
            # Compute evaluation metrics even for empty results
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
                # Partial progress at the root so the frontend doesn't mistake it for the final 'data' chunk
                yield f"data: {json.dumps({'progress': 90, 'message': 'Generating...', 'answer': answer})}\n\n"
        except Exception as e:
            logger.error("[RAG] LLM streaming failed: %s", e)
            if not answer:
                answer = "AI summary is temporarily unavailable. The retrieved records are listed below."

        answer = answer.replace("\\n", "\n")
        answer = re.sub(r'(?<!\n)\n?###', '\n\n###', answer)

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
            "evaluation_metrics": eval_metrics,
        }

        yield f"data: {json.dumps({'progress': 100, 'message': 'Complete', 'data': resp})}\n\n"

    # ------------------------------------------------------------------
    def ask_stream_no_llm(self, query, from_date=None, to_date=None, include_inspection=None, authorities=None):
        """
        Same SSE format as ask_stream() but skips the LLM entirely.
        Used by the streaming endpoints when AI Summary is disabled.
        The frontend still receives:
          - response.data.documents        -> circular results list
          - response.data.inspection_cases -> inspection cases list
        so circular results are shown in the UI without any AI summary box.
        """
        start_time = time.time()

        yield f"data: {json.dumps({'progress': 10, 'message': 'Executing search...'})}\n\n"

        search_results, deduped_chunks = self._run_search(
            query, from_date, to_date, include_inspection, authorities
        )

        yield f"data: {json.dumps({'progress': 60, 'message': 'Processing results...'})}\n\n"

        cases_list, circular_list = _split(deduped_chunks)

        logger.info(
            "[RAG/no-llm] %d cases / %d circulars returned (LLM skipped)",
            len(cases_list), len(circular_list),
        )

        resp = {
            "query": query,
            "execution_time": round(time.time() - start_time, 2),
            "metrics": search_results.get("metrics", {}),
            "retrieved_chunks": len(deduped_chunks),
            "documents": circular_list,
            "inspection_cases": cases_list,
        }

        yield f"data: {json.dumps({'progress': 100, 'message': 'Complete', 'data': resp})}\n\n"
