import time

from services.search.enhanced_search_service import EnhancedSearchService
from services.search.summary_service import SummaryService
from services.search.prompt_service import PromptService
from services.search.llm_service import LLMService
from repositories.llm_audit_repository import LLMAuditRepository
from config.settings import settings
from services.search.confidence_scoring import get_confidence_scorer


class RAGService:

    def __init__(self):
        self.search = EnhancedSearchService()
        self.summary = SummaryService()
        self.prompt = PromptService()
        self.llm = LLMService()

    def ask(self, query, from_date=None, to_date=None):
        start_time = time.time()

        search_results = self.search.search(query, from_date=from_date, to_date=to_date)
        hybrid_results = search_results.get("hybrid_results", [])

        # ── Deduplicate & take top 7 chunks ─────────────────────────────
        seen_urls = set()
        deduped_chunks = []
        for chunk in hybrid_results:
            url = chunk.get("url")
            if url and url in seen_urls:
                continue
            if url:
                seen_urls.add(url)
            deduped_chunks.append(chunk)

        top_chunks = deduped_chunks[:5]  # Reduced from 7 to 5 for better precision

        if not top_chunks and (from_date or to_date):
            return {
                "query": query,
                "answer": "No records found for selected date range",
                "execution_time": round(time.time() - start_time, 2),
                "metrics": {},
                "retrieved_chunks": 0,
                "documents": [],
                "confidence_score": 0.0,
                "hallucination_detected": False,
                "confidence_breakdown": {},
                "response_type": "ANSWER",
            }

        context = self.summary.build_context(top_chunks)
        prompt = self.prompt.build_prompt(query=query, context=context)
        answer = self.llm.generate(prompt)

        execution_time = round(time.time() - start_time, 2)

        # Calculate confidence score using enhanced confidence scorer
        confidence_result = get_confidence_scorer().score(answer, top_chunks)

        try:
            # BUG FIX: was hardcoded to "qwen2.5:3b" regardless of which
            # model actually answered (lighter-model fallback could have
            # kicked in). Log the model settings actually say is effective.
            LLMAuditRepository.save(
                query_text=query,
                response_text=answer,
                execution_time=execution_time,
                model_name=settings.effective_model_answer,
            )
        except Exception as e:
            print(f"\nLLM Audit Error : {str(e)}")

        return {
            "query": query,
            "answer": answer,
            "execution_time": execution_time,
            "metrics": search_results.get("metrics", {}),
            "retrieved_chunks": len(top_chunks),
            "documents": top_chunks,
            "confidence_score": confidence_result.confidence_score,
            "hallucination_detected": confidence_result.hallucination_detected,
            "confidence_breakdown": confidence_result.confidence_breakdown,
            "response_type": confidence_result.response_type,
            "should_respond": confidence_result.should_respond,
            "hallucination_indicators": confidence_result.hallucination_indicators,
        }

    def _calculate_confidence(self, chunks, answer):
        """
        Calculate confidence score based on retrieval quality and answer characteristics.
        Enhanced with RRF score for better accuracy.
        
        Returns a score between 0.0 and 1.0
        """
        if not chunks:
            return 0.0
        
        # Base confidence from average semantic score
        semantic_scores = [c.get("semantic_score", 0) for c in chunks]
        avg_semantic = sum(semantic_scores) / len(semantic_scores) if semantic_scores else 0
        
        # Use RRF score if available (from enhanced search)
        rrf_scores = [c.get("rrf_score", 0) for c in chunks]
        avg_rrf = sum(rrf_scores) / len(rrf_scores) if rrf_scores else 0
        
        # Boost for high-quality chunks (score >= 0.6)
        high_quality_count = sum(1 for s in semantic_scores if s >= 0.6)
        high_quality_ratio = high_quality_count / len(semantic_scores) if semantic_scores else 0
        
        # Penalty for short answers (may indicate hallucination)
        answer_length_penalty = 0
        word_count = len(answer.split())
        if word_count < 20:
            answer_length_penalty = 0.2
        
        # Calculate final confidence (weighted average of semantic and RRF scores)
        confidence = (
            0.3 * avg_semantic +
            0.3 * avg_rrf +
            0.2 * high_quality_ratio +
            0.2 * (1.0 - answer_length_penalty)
        )
        
        return round(min(1.0, max(0.0, confidence)), 2)

    def _detect_hallucination(self, answer, chunks):
        """
        Detect potential hallucination in the answer.
        Enhanced with RRF score threshold for better accuracy.
        
        Returns True if hallucination is detected, False otherwise.
        """
        if not answer or not chunks:
            return False
        
        answer_lower = answer.lower()
        
        # Check for common hallucination patterns
        hallucination_indicators = [
            "based on my knowledge",
            "I believe",
            "I think",
            "possibly",
            "likely",
            "probably",
            "may be",
            "seems like",
            "appears to be",
            "according to external sources",
            "outside information",
            "general knowledge",
            "common practice",
            "industry standard",
        ]
        
        for indicator in hallucination_indicators:
            if indicator in answer_lower:
                return True
        
        # Check if answer mentions specific details not in chunks
        chunk_texts = " ".join([c.get("summary", "") + " " + c.get("title", "") for c in chunks])
        chunk_words = set(chunk_texts.lower().split())
        answer_words = set(answer_lower.split())
        
        # If answer contains many words not in chunks, it may be hallucinating
        new_words = answer_words - chunk_words
        if len(answer_words) > 0:
            new_word_ratio = len(new_words) / len(answer_words)
            if new_word_ratio > 0.7:  # More than 70% new words
                return True
        
        # Check RRF scores - if all are very low, retrieval may be poor
        rrf_scores = [c.get("rrf_score", 0) for c in chunks]
        if rrf_scores and max(rrf_scores) < 0.1:
            return True
        
        return False
