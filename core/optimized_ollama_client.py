"""
Optimized Ollama client for high-throughput inspection indexing.
Implements concurrent LLM requests, batch processing, and caching to
significantly reduce processing time for large datasets.
"""
import logging
from typing import Any, Dict, Optional, List
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import time

from config.settings import settings

logger = logging.getLogger(__name__)

class OptimizedOllamaChatClient:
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
        self._primary_model = primary_model or settings.ollama_lighter_model  # Use lighter model by default
        self._lighter_model = lighter_model or settings.ollama_lighter_model
        self.base_url = base_url or settings.ollama_base_url
        self.temperature = settings.effective_temperature_answer if temperature is None else temperature
        self.num_ctx = num_ctx or settings.ollama_num_ctx or 16384
        self.verify_ssl = settings.ollama_verify_ssl if verify_ssl is None else verify_ssl

        # Cache configuration
        self.cache_enabled = True
        self.cache_size = 1000
        self.cache_ttl = 3600  # 1 hour
        self.cache: Dict[str, tuple] = {}  # {prompt_hash: (response, timestamp)}

        # Concurrent request pool
        self.max_concurrent_requests = 4  # Reduced from 8 to avoid OOM
        self.request_semaphore = None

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
                num_predict=1000,  # Reduced from 3000 for faster responses
            )
            if not self.verify_ssl:
                kwargs["client_kwargs"] = {"verify": False}
            return self._ChatOllama(**kwargs)
        except Exception as exc:
            logger.error("[LLM] Failed to initialise ChatOllama(%s): %s", model_name, exc)
            return None

    def _get_cache_key(self, prompt: str) -> str:
        """Generate cache key from prompt content."""
        return hashlib.md5(prompt.encode('utf-8')).hexdigest()

    def _is_cache_valid(self, timestamp: float) -> bool:
        """Check if cache entry is still valid."""
        return (time.time() - timestamp) < self.cache_ttl

    def _clean_cache(self):
        """Remove expired cache entries."""
        current_time = time.time()
        expired = [key for key, (_, ts) in self.cache.items() if not self._is_cache_valid(ts)]
        for key in expired:
            del self.cache[key]
        if len(expired) > 0:
            logger.debug(f"[LLM] Cleaned {len(expired)} expired cache entries")

    def invoke(self, prompt: str) -> str:
        """Invoke LLM with caching and fallback to lighter model."""
        if not self.llm:
            return "LLM backend not available."

        # Check cache first
        if self.cache_enabled:
            cache_key = self._get_cache_key(prompt)
            if cache_key in self.cache and self._is_cache_valid(self.cache[cache_key][1]):
                logger.debug("[LLM] Cache hit for prompt")
                return self.cache[cache_key][0]

        try:
            response = self.llm.invoke(prompt)
            result = getattr(response, "content", str(response))

            # Cache the result
            if self.cache_enabled and len(self.cache) < self.cache_size:
                self.cache[cache_key] = (result, time.time())
                # Clean cache periodically
                if len(self.cache) % 100 == 0:
                    self._clean_cache()

            return result
        except Exception as exc:
            msg = str(exc).lower()
            logger.error("[LLM] Call failed: %s", exc)

            if any(kw in msg for kw in ("killed", "terminated", "oom", "out of memory")):
                if self._lighter_model and self._lighter_model != self._primary_model:
                    logger.warning("[LLM] OOM — retrying once with lighter model %s", self._lighter_model)
                    lighter_llm = self._build_llm(self._lighter_model)
                    if lighter_llm:
                        try:
                            response = lighter_llm.invoke(prompt)
                            result = getattr(response, "content", str(response))
                            return result
                        except Exception as retry_exc:
                            logger.error("[LLM] Lighter model retry failed: %s", retry_exc)
                return (
                    "Failed to generate answer — LLM process was terminated or ran out of memory. "
                    "Retry with a smaller model or lower OLLAMA_NUM_CTX."
                )
            return "Failed to generate answer."

    def invoke_batch(self, prompts: List[str]) -> List[str]:
        """
        Process multiple prompts concurrently for better throughput.
        Returns list of responses in the same order as input prompts.
        """
        if not self.llm:
            return ["LLM backend not available."] * len(prompts)

        results = [""] * len(prompts)
        completed = [False] * len(prompts)

        def process_prompt(idx, prompt):
            try:
                result = self.invoke(prompt)
                return idx, result
            except Exception as e:
                logger.error(f"[LLM] Error processing prompt {idx}: {e}")
                return idx, f"Failed to generate answer: {str(e)}"

        # Process in batches to avoid overwhelming the system
        batch_size = min(10, len(prompts))
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            batch_indices = list(range(i, min(i + batch_size, len(prompts))))

            with ThreadPoolExecutor(max_workers=self.max_concurrent_requests) as executor:
                futures = [executor.submit(process_prompt, idx, prompt)
                          for idx, prompt in zip(batch_indices, batch)]

                for future in as_completed(futures):
                    try:
                        idx, result = future.result()
                        results[idx] = result
                        completed[idx] = True
                    except Exception as e:
                        logger.error(f"[LLM] Batch processing error: {e}")

        return results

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

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        self._clean_cache()
        return {
            "enabled": self.cache_enabled,
            "size": len(self.cache),
            "max_size": self.cache_size,
            "hit_rate": "N/A"  # Would need tracking to calculate
        }