"""
app/services/search/regulations_rag_service.py — RAG answer generation over
NSE byelaws + SEBI circulars. Mirrors RAGService exactly (dedupe top
hybrid_results by URL, take top 7, build context, build prompt, call the
LLM, audit), reusing the existing shared SummaryService/PromptService/
LLMService/LLMAuditRepository unmodified — they're already source-agnostic
(no NSE/BSE-specific logic), so answers use the same Ollama model as
NSE/BSE's own RAG endpoint (settings.effective_model_answer).
"""
import time

from config.settings import settings
from repositories.llm_audit_repository import LLMAuditRepository
from services.search.llm_service import LLMService
from services.search.prompt_service import PromptService
from services.search.regulations_search_service import RegulationsSearchService
from services.search.summary_service import SummaryService


class RegulationsRagService:

    def __init__(self):
        self.search = RegulationsSearchService()
        self.summary = SummaryService()
        self.prompt = PromptService()
        self.llm = LLMService()

    def ask(self, query: str, from_date: str = None, to_date: str = None) -> dict:
        start_time = time.time()

        search_results = self.search.search(query, from_date=from_date, to_date=to_date)
        hybrid_results = search_results.get("hybrid_results", [])

        seen_urls = set()
        deduped_chunks = []
        for chunk in hybrid_results:
            url = chunk.get("url")
            if url and url in seen_urls:
                continue
            if url:
                seen_urls.add(url)
            deduped_chunks.append(chunk)

        top_chunks = deduped_chunks[:7]

        if not top_chunks:
            return {
                "query": query,
                "execution_time": round(time.time() - start_time, 2),
                "metrics": {},
                "retrieved_chunks": 0,
                "documents": [],
            }

        context = self.summary.build_context(top_chunks)
        prompt = self.prompt.build_prompt(query=query, context=context)
        # --- AI SUMMARY COMMENTED OUT AS PER REQUEST ---
        # answer = self.llm.generate(prompt)
        answer = None

        execution_time = round(time.time() - start_time, 2)

        try:
            LLMAuditRepository.save(
                query_text=query,
                response_text=answer,
                execution_time=execution_time,
                model_name=settings.effective_model_answer,
            )
        except Exception as exc:
            print(f"\nLLM Audit Error : {exc}")

        return {
            "query": query,
            "execution_time": execution_time,
            "metrics": search_results.get("metrics", {}),
            "retrieved_chunks": len(top_chunks),
            "documents": top_chunks,
        }
