"""
app/core/ollama_client.py — shared Ollama chat wrapper.

BUG FIX: The RAM/OOM management strategy described for this app (context
window limits, prompt chunking, automatic fallback to a lighter model on
OOM) was fully implemented in core/enforcement_answer_generator.py but NOT
in services/llm_service.py, which is the LLM path used by the plain
NSE/BSE circular RAG endpoint (/api/rag/ask). That service called the raw
`ollama` package directly with no num_ctx, no temperature, and no fallback
— so a heavy circular-RAG query could OOM the Ollama process with none of
the protections the Inspection pipeline already had.

This module centralises that logic in one place so both pipelines get the
same protection instead of drifting out of sync again.
"""
import logging
from typing import Any, Dict, Optional

from config.settings import settings

logger = logging.getLogger(__name__)

class OllamaChatClient:
    def __init__(
        self,
        primary_model: Optional[str] = None,
        lighter_model: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: Optional[float] = None,
        num_ctx: Optional[int] = None,
        verify_ssl: Optional[bool] = None,
    ):
        ChatOllama = None
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            try:
                from langchain_community.chat_models import ChatOllama  # type: ignore
            except ImportError:
                logger.error("[LLM] ChatOllama not installed — LLM generation will be disabled.")

        self._ChatOllama = ChatOllama
        self._primary_model = primary_model or settings.effective_model_answer
        self._lighter_model = lighter_model or settings.ollama_lighter_model
        self.base_url = base_url or settings.ollama_base_url
        self.temperature = settings.effective_temperature_answer if temperature is None else temperature
        self.num_ctx = num_ctx or settings.ollama_num_ctx or 16384
        self.verify_ssl = settings.ollama_verify_ssl if verify_ssl is None else verify_ssl

        self.llm = self._build_llm(self._primary_model)

    def _build_llm(self, model_name: str):
        if not self._ChatOllama:
            return None
        try:
            kwargs: Dict[str, Any] = dict(
                model=model_name,
                base_url=self.base_url,
                temperature=self.temperature,
                num_ctx=self.num_ctx,
                num_predict=3000,  #circular summaries need ~1000 words budget; 600 caused mid-sentence cutoffs
            )
            # Server Ollama uses https with a self-signed cert — pass
            # verify=False via client_kwargs so httpx doesn't reject it.
            if not self.verify_ssl:
                kwargs["client_kwargs"] = {"verify": False}
            return self._ChatOllama(**kwargs)
        except Exception as exc:
            logger.error("[LLM] Failed to initialise ChatOllama(%s): %s", model_name, exc)
            return None

    def invoke(self, prompt: str, max_retries: int = 3, retry_delay: int = 5) -> str:
        """Invoke the primary model; on an OOM/kill signal, retry once with
        the configured lighter model instead of failing the whole request.

        Args:
            prompt: The prompt to send to the LLM
            max_retries: Maximum number of retries for connection errors (default: 3)
            retry_delay: Delay between retries in seconds (default: 5)
        """
        if not self.llm:
            return "LLM backend not available."

        last_exception = None

        for attempt in range(max_retries):
            try:
                response = self.llm.invoke(prompt)
                return getattr(response, "content", str(response))
            except Exception as exc:
                last_exception = exc
                msg = str(exc).lower()

                # Check for OOM/kill signals - retry with lighter model
                if any(kw in msg for kw in ("killed", "terminated", "oom", "out of memory")):
                    if self._lighter_model and self._lighter_model != self._primary_model:
                        logger.warning("[LLM] OOM — retrying once with lighter model %s", self._lighter_model)
                        lighter_llm = self._build_llm(self._lighter_model)
                        if lighter_llm:
                            try:
                                response = lighter_llm.invoke(prompt)
                                return getattr(response, "content", str(response))
                            except Exception as retry_exc:
                                logger.error("[LLM] Lighter model retry failed: %s", retry_exc)
                    return (
                        "Failed to generate answer — LLM process was terminated or ran out of memory. "
                        "Retry with a smaller model or lower OLLAMA_NUM_CTX."
                    )

                # Check for connection errors - retry with exponential backoff
                if any(kw in msg for kw in ("disconnected", "connection", "timeout", "reset", "broken")):
                    if attempt < max_retries - 1:
                        logger.warning("[LLM] Connection error (attempt %d/%d): %s. Retrying in %d seconds...",
                                      attempt + 1, max_retries, exc, retry_delay)
                        import time
                        time.sleep(retry_delay)
                        retry_delay *= 2  # Exponential backoff
                        continue

                # For other errors, don't retry
                logger.error("[LLM] Call failed: %s", exc)
                break

        return (
            f"Failed to generate answer after {max_retries} attempts. "
            f"Last error: {last_exception}"
        )

    def stream(self, prompt: str):
        """Stream tokens from the primary model."""
        if not self.llm:
            yield "LLM backend not available."
            return

        try:
            for chunk in self.llm.stream(prompt):
                yield getattr(chunk, "content", str(chunk))
        except Exception as exc:
            logger.error("[LLM] Stream call failed: %s", exc)
            yield "\n[Error generating answer]"