"""
app/core/llm_client.py — Hybrid LLM client (APEX primary, Ollama fallback).
"""
import logging
import requests
import json
from typing import Any, Dict, Optional

from config.settings import settings

logger = logging.getLogger(__name__)


class HybridLLMClient:
    def __init__(
        self,
        primary_model: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: Optional[float] = None,
        num_ctx: Optional[int] = None,
        verify_ssl: Optional[bool] = None,
    ):
        # Fallback (Ollama) setup
        ChatOllama = None
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            try:
                from langchain_community.chat_models import ChatOllama  # type: ignore
            except ImportError:
                logger.error("[LLM] ChatOllama not installed — fallback will be disabled.")

        self._ChatOllama = ChatOllama
        self._fallback_model = primary_model or settings.effective_model_answer
        self.fallback_base_url = base_url or settings.ollama_base_url
        self.fallback_temperature = settings.effective_temperature_answer if temperature is None else temperature
        self.fallback_num_ctx = num_ctx or settings.ollama_num_ctx or 8192
        self.fallback_verify_ssl = settings.ollama_verify_ssl if verify_ssl is None else verify_ssl
        self.fallback_llm = self._build_fallback_llm(self._fallback_model)

        # Primary (APEX Coder Max) setup
        self.apex_base_url = settings.apex_coder_max_base_url
        self.apex_api_key = settings.apex_coder_max_api_key
        self.apex_model = settings.apex_coder_max_model
        self.apex_endpoint = settings.apex_coder_max_endpoint
        self.apex_timeout = settings.apex_coder_max_timeout
        self.apex_verify_ssl = settings.apex_coder_max_verify_ssl

    def _build_fallback_llm(self, model_name: str):
        if not self._ChatOllama:
            return None
        try:
            kwargs: Dict[str, Any] = dict(
                model=model_name,
                base_url=self.fallback_base_url,
                temperature=self.fallback_temperature,
                num_ctx=self.fallback_num_ctx,
                num_predict=3000,
            )
            if not self.fallback_verify_ssl:
                kwargs["client_kwargs"] = {"verify": False}
            return self._ChatOllama(**kwargs)
        except Exception as exc:
            logger.error("[LLM] Failed to initialise fallback ChatOllama(%s): %s", model_name, exc)
            return None

    def _invoke_apex(self, prompt: str) -> str:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.apex_api_key}"
        }
        payload = {
            "model": self.apex_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.fallback_temperature
        }
        url = f"{self.apex_base_url}{self.apex_endpoint}"
        
        logger.debug(f"[LLM] APEX payload size: {len(str(payload))} chars")
        
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=self.apex_timeout,
            verify=self.apex_verify_ssl
        )
        response.raise_for_status()
        
        data = response.json()
        if "choices" in data and len(data["choices"]) > 0:
            content = data["choices"][0]["message"]["content"]
            logger.debug(f"[LLM] APEX response length: {len(content)} chars")
            logger.debug(f"[LLM] APEX response preview (first 500 chars): {content[:500]}")
            logger.debug(f"[LLM] APEX response tail (last 500 chars): {content[-500:]}")
            return content
        
        raise ValueError("Invalid response structure from APEX API")

    def _stream_apex(self, prompt: str):
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.apex_api_key}",
            "Accept": "text/event-stream"
        }
        payload = {
            "model": self.apex_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.fallback_temperature,
            "stream": True
        }
        url = f"{self.apex_base_url}{self.apex_endpoint}"
        
        with requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=self.apex_timeout,
            verify=self.apex_verify_ssl,
            stream=True
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line:
                    line_str = line.decode('utf-8')
                    if line_str.startswith("data: ") and line_str != "data: [DONE]":
                        data_str = line_str[6:]
                        try:
                            data = json.loads(data_str)
                            if "choices" in data and len(data["choices"]) > 0:
                                delta = data["choices"][0].get("delta", {})
                                if "content" in delta:
                                    yield delta["content"]
                        except json.JSONDecodeError:
                            continue

    def invoke(self, prompt: str) -> str:
        """Invoke primary APEX model; on failure, fallback to Ollama."""
        try:
            logger.info("[LLM] Attempting APEX model: %s", self.apex_model)
            answer = self._invoke_apex(prompt)
            logger.info("[LLM] APEX generation successful.")
            return answer
        except Exception as exc:
            logger.error("[LLM] APEX invoke failed: %s. Falling back to Ollama.", exc)
            
            if not self.fallback_llm:
                return "Failed to generate answer — APEX failed and no fallback available."

            try:
                logger.info("[LLM] Attempting fallback Ollama model: %s", self._fallback_model)
                response = self.fallback_llm.invoke(prompt)
                logger.info("[LLM] Fallback Ollama generation successful.")
                return getattr(response, "content", str(response))
            except Exception as fallback_exc:
                logger.error("[LLM] Fallback invoke failed: %s", fallback_exc)
                return "Failed to generate answer — both APEX and fallback failed."

    def stream(self, prompt: str):
        """Stream from primary APEX model; on failure, fallback to Ollama."""
        apex_success = False
        try:
            logger.info("[LLM] Attempting APEX stream: %s", self.apex_model)
            for chunk in self._stream_apex(prompt):
                apex_success = True
                yield chunk
        except Exception as exc:
            logger.error("[LLM] APEX stream failed: %s. Falling back to Ollama.", exc)
            
            # If we already yielded some chunks from APEX before it failed,
            # we shouldn't restart the stream with the fallback to avoid duplicate text.
            # We just append an error.
            if apex_success:
                yield "\n[Error: Stream interrupted]"
                return

            if not self.fallback_llm:
                yield "\n[Error generating answer — APEX failed and no fallback available]"
                return

            try:
                logger.info("[LLM] Attempting fallback Ollama stream: %s", self._fallback_model)
                for chunk in self.fallback_llm.stream(prompt):
                    yield getattr(chunk, "content", str(chunk))
            except Exception as fallback_exc:
                logger.error("[LLM] Fallback stream failed: %s", fallback_exc)
                yield "\n[Error generating answer — both APEX and fallback failed]"
