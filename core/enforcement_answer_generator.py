import logging
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.prompts import PromptTemplate

from config.settings import settings as config
from core.llm_client import HybridLLMClient

logger = logging.getLogger(__name__)


class LLMGenerationError(RuntimeError):
    """Raised when the configured LLM backend cannot serve a request."""


# Thinking-enabled models (e.g. Qwen3 in default mode) wrap their reasoning in this block
# before the actual answer. It must be stripped before the answer is returned or scored,
# otherwise the reasoning text pollutes the citation/hallucination checks below.
_THINK_TAG_PATTERN = re.compile(r'<think>.*?</think>', re.DOTALL | re.IGNORECASE)


def _strip_think_tags(text: str) -> str:
    if not text:
        return text
    cleaned = _THINK_TAG_PATTERN.sub('', text)
    if '<think>' in cleaned.lower():
        cleaned = re.split(r'<think>', cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
    return cleaned.strip()


ENFORCEMENT_ANSWER_PROMPT = """\
You are an enforcement intelligence assistant for a financial market regulator.
Answer clearly and concisely in a structured Markdown format. Provide a high-level summary of the violations and trends across the records, followed by specific details.
ONLY use the violation records provided below. Do not include any outside information.

Cite the record number for every factual statement using:
[Record <id>, Case: <case_id>]

If information is not present respond exactly: Not Mentioned In Retrieved Documents. Do not invent data.

RULES:
1. Return responses in a consistent structured Markdown format exactly as shown below.
2. Avoid repeating the same inspection case if multiple violations exist; group them logically.
3. Avoid duplicate compliance points.
4. Identify the common violation across the retrieved cases.
5. Summarize common observations from all cases.
6. Show the distribution of case statuses (e.g., 4 IR Approved, 1 Pending Review).
7. Always explicitly state the compliance status.
8. Improve answer confidence by using ONLY retrieved evidence.
9. YOU MUST REPLACE the bracketed placeholder text (e.g. "[Write the single...]") with your actual generated summary based on the context. DO NOT output the bracketed text itself.
10. Never generate regulations/compliance from inspection data. If the query asks for compliance requirements, clearly state that inspection data contains historical violations and observations, not regulatory requirements.
11. Remove hallucinated content. Do NOT infer or assume information.
12. STRICT LENGTH LIMIT: Keep the full response under 350 words. Use a maximum of 4 bullet points per section. Prioritize the most severe or most recent findings. Do not list every case individually.

User Query:
{query}

Enforcement Records:
{context}

Format your response EXACTLY like this (replace bracketed text with your findings):

### 1. Common Violation
[Write the single most common violation across the retrieved cases here]

### 2. Findings Across Cases
[Group findings that appear in 2 or more cases together and clearly state how many cases share them (e.g. "Found in 3 cases: margin shortfall violations"). List findings that appear in only 1 case under a sub-heading "One-Off Observations".]

### 3. Status Distribution
[Write the distribution of case statuses here]

### 4. Top 5 Similar Cases
[Write the details grouped by unique case ID here]
"""


class EnforcementAnswerGenerator:
    def __init__(self):
        self._client = HybridLLMClient()
        self.max_chunks = getattr(config, "ollama_prompt_chunk_limit", 7)  # top N most relevant chunks
        self.answer_prompt = PromptTemplate(
            input_variables=["context", "query"],
            template=ENFORCEMENT_ANSWER_PROMPT,
        )

    def generate_answer(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        max_chunks: Optional[int] = None,
        _retry: bool = False,  # internal flag — prevents infinite recursion
    ) -> Dict[str, Any]:
        start = datetime.now()
        max_chunks = max_chunks or self.max_chunks
        top_chunks = chunks[:max_chunks]

        if not top_chunks:
            return {"answer": "I don't have enough information.", "confidence": 0.0}

        logger.info(
            "[LLM] Generating answer query=%r model=%s chunks=%d",
            query, self._client.apex_model, len(top_chunks),
        )

        context = self._format_context(top_chunks, total_cases=len(chunks))
        answer = self._call_llm(query, context)
        confidence, reasoning, score_breakdown = self._calculate_confidence(query, answer, top_chunks)

        # Adaptive retry, guarded by _retry flag to prevent infinite recursion
        # when confidence stubbornly stays low.
        if confidence < 50 and len(chunks) > max_chunks and not _retry:
            logger.info("[LLM] Low confidence %.1f — retrying with more chunks", confidence)
            return self.generate_answer(query, chunks, max_chunks=min(len(chunks), 20), _retry=True)

        generation_ms = (datetime.now() - start).total_seconds() * 1000
        return {
            "answer": answer,
            "confidence": confidence,
            "sources": self._extract_sources(top_chunks),
            "reasoning": reasoning,
            "chunks_used": len(top_chunks),
            "generation_time_ms": generation_ms,
        }

    def _format_context(self, chunks: List[Dict[str, Any]], total_cases: int) -> str:
        parts = [f"TOTAL CASES RETRIEVED FROM DATABASE: {total_cases}\n\nTop {len(chunks)} Sample Records for Summarization:"]
        for i, chunk in enumerate(chunks):
            case_id = chunk.get("case_id", "Unknown")
            lines = [f"[Record {i+1}, Case: {case_id}]"]
            if chunk.get("member_name"):
                lines.append(f"Member Name: {chunk['member_name']}")
            if chunk.get("status"):
                lines.append(f"Status: {chunk['status']}")
            if chunk.get("violation"):
                lines.append(f"Violation: {chunk['violation']}")
            if chunk.get("violation_summary"):
                lines.append(f"Observation: {chunk['violation_summary']}")
            if chunk.get("ick_qry"):
                lines.append(f"Query text: {chunk['ick_qry']}")
            parts.append(" \n".join(lines))
        return "\n\n".join(parts)

    def _call_llm(self, query: str, context: str) -> str:
        """Call the LLM with the query and context."""
        try:
            prompt = self.answer_prompt.format(query=query, context=context)
            answer = self._client.invoke(prompt)
            return _strip_think_tags(answer)
        except Exception as exc:
            logger.error("[LLM] LLM call failed: %s", exc)
            return "Failed to generate answer."

    def _extract_sources(self, chunks: List[Dict]) -> List[str]:
        return list({c.get("case_id") for c in chunks if c.get("case_id")})

    def _calculate_confidence(
        self, query: str, answer: str, chunks: List[Dict]
    ) -> Tuple[float, str, Dict]:
        if not answer:
            return 0.0, "No answer returned", {"overlap": 0.0}

        if "Not found" in answer:
            return 20.0, "Answer reports not found", {"overlap": 0.0}

        cited_ids = {m.upper() for m in re.findall(r"Case:\s*([A-Z0-9-]+)", answer)}
        known_ids = {str(c.get("case_id", "")).upper() for c in chunks}
        hallucinated = cited_ids - known_ids
        if hallucinated:
            return 30.0, f"Hallucinated case IDs: {sorted(hallucinated)}", {"hallucinated_ids": list(hallucinated)}

        ctx_text = " ".join(
            f"{c.get('violation_summary','')} {c.get('violation','')} {c.get('ick_qry','')}"
            for c in chunks
        ).lower()
        ans_tokens = set(re.findall(r"\w+", answer.lower()))
        ctx_tokens = set(re.findall(r"\w+", ctx_text))

        if not ans_tokens:
            return 0.0, "No answer tokens", {"overlap": 0.0}

        overlap = len(ans_tokens & ctx_tokens) / max(len(ans_tokens), 1)
        score = min(95.0, 30.0 + overlap * 65.0)
        return score, "token overlap", {"overlap": float(overlap)}


_instance: Optional[EnforcementAnswerGenerator] = None


def get_enforcement_answer_generator() -> EnforcementAnswerGenerator:
    global _instance
    if _instance is None:
        _instance = EnforcementAnswerGenerator()
    return _instance