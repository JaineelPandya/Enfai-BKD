"""
app/services/search/llm_service.py

This is the LLM path behind /api/rag/ask (plain NSE/BSE circular RAG). It shares
app.core.llm_client.HybridLLMClient with the Inspection pipeline so the RAM
management strategy (context window limits, prompt chunking, automatic fallback
to a lighter model) applies here too.

FIXES in this version:
  * `logger` was never defined -> the error path itself raised NameError.
  * The substring "hallucination indicator" list ("likely", "may be", "I think",
    "possibly" ...) rejected perfectly valid answers ("unlikely", "likelihood",
    "it may be submitted by ..."). Only explicit out-of-context markers remain.
  * Any answer containing "[" and "]" was rejected - but the prompts REQUIRE
    citations like [Record 1, Case: X], so valid answers were being thrown away.
    Now only unfilled template placeholders such as "[Write the ...]" are rejected.
  * Optional `valid_ids` check: if the answer cites a Case ID that is not in the
    retrieved context, the answer is rejected (real hallucination check).
  * Optional `valid_circulars` check: if the answer cites a circular number that
    is not in the retrieved context, the answer is rejected (real hallucination check).
"""
import logging
import re
from typing import Iterable, Optional

from core.llm_client import HybridLLMClient

logger = logging.getLogger(__name__)

NOT_FOUND = "Not Mentioned In Retrieved Circulars"

# Thinking models (e.g. Qwen3) emit <think>...</think> before the answer.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

# Phrases that mean the model went outside the supplied context.
_OUT_OF_CONTEXT_RE = re.compile(
    r"\b(based on my (?:own )?knowledge|according to external sources|outside information|"
    r"general knowledge|as an ai(?: language model)?|i do not have access to)\b",
    re.IGNORECASE,
)

# Unfilled template placeholders copied from the prompt, e.g. "[Write the single ...]".
_PLACEHOLDER_RE = re.compile(
    r"\[\s*(?:write|summari[sz]e|insert|replace|describe|list|state|provide)\b[^\]]*\]",
    re.IGNORECASE,
)

_CASE_CITATION_RE = re.compile(r"Case:\s*([A-Za-z0-9\-_/]+)")
_CIRC_CITATION_RE = re.compile(r"Circular\s*(?:No\.?\s*)?([A-Z0-9/\-_]+)")


def _strip_think(text: str) -> str:
    cleaned = _THINK_RE.sub("", text or "")
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
    return cleaned.strip()


class LLMService:
    def __init__(self):
        self._client = HybridLLMClient()

    def generate(self, prompt, valid_ids: Optional[Iterable[str]] = None, valid_circulars: Optional[Iterable[str]] = None):
        """Generate an answer from the LLM with hallucination guards.

        valid_ids: optional collection of case IDs present in the context; if the
        answer cites an ID outside this set it is rejected.
        
        valid_circulars: optional collection of circular numbers present in the context;
        if the answer cites a circular outside this set it is rejected.
        """
        if not prompt or not prompt.strip():
            return NOT_FOUND

        try:
            answer = _strip_think(self._client.invoke(prompt))

            if not answer:
                return NOT_FOUND

            if answer.strip().lower().startswith("not mentioned in retrieved"):
                return NOT_FOUND

            if _OUT_OF_CONTEXT_RE.search(answer):
                logger.warning("[LLMService] Answer rejected: out-of-context phrasing")
                return NOT_FOUND

            if _PLACEHOLDER_RE.search(answer):
                logger.warning("[LLMService] Answer rejected: unfilled template placeholder")
                return NOT_FOUND

            if valid_ids is not None:
                known = {str(v).upper() for v in valid_ids}
                cited = {m.upper() for m in _CASE_CITATION_RE.findall(answer)}
                unknown = cited - known
                if unknown:
                    logger.warning(f"[LLMService] Answer rejected: unknown cited IDs {sorted(unknown)}")
                    return NOT_FOUND

            if valid_circulars is not None:
                known_circs = {str(v).upper() for v in valid_circulars}
                cited_circs = {m.upper() for m in _CIRC_CITATION_RE.findall(answer)}
                unknown_circs = cited_circs - known_circs
                if unknown_circs:
                    logger.warning(f"[LLMService] Answer rejected: unknown cited circulars {sorted(unknown_circs)}")
                    return NOT_FOUND

            return answer

        except Exception as e:
            logger.error(f"[LLMService] Generation failed: {e}")
            return NOT_FOUND

# Future improvements (not implemented yet):
# 1. Check that cited circular numbers / titles exist in the retrieved context
# 2. Use the confidence score to filter low-quality answers
# 3. Simpler prompt: clear, actionable instructions rather than exhaustive lists
