"""
LLM Service for RAG Q&A system.
Wrapper for LLM generation with error handling.
"""
from typing import Optional
from utils.logger import get_logger
from core.llm_client import HybridLLMClient

logger = get_logger(__name__)


class LLMService:
    """
    LLM service for generating answers.
    Wraps HybridLLMClient with additional error handling.
    """
    
    def __init__(self):
        """Initialize LLM service."""
        self._client = HybridLLMClient()
        logger.info("LLMService initialized with HybridLLMClient")
    
    def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None
    ) -> str:
        """
        Generate text from LLM.
        
        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            
        Returns:
            Generated text
        """
        try:
            if not prompt or not prompt.strip():
                logger.warning("Empty prompt provided")
                return ""
            
            # Use the client's invoke method
            answer = self._client.invoke(prompt)
            
            if not answer or not answer.strip():
                logger.warning("LLM generated empty response")
                return ""
            
            logger.info(f"LLM generated response ({len(answer)} chars)")
            return answer
            
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return ""
    
    def stream(self, prompt: str):
        """
        Stream text from LLM.
        
        Args:
            prompt: Input prompt
            
        Yields:
            Generated text chunks
        """
        try:
            if not prompt or not prompt.strip():
                logger.warning("Empty prompt provided")
                return
            
            for chunk in self._client.stream(prompt):
                yield chunk
                
        except Exception as e:
            logger.error(f"LLM streaming failed: {e}")
            yield ""


# Convenience function
def get_llm_service() -> LLMService:
    """Get LLM service instance."""
    return LLMService()


def user_friendly_error(e: Exception) -> str:
    """Convert exception to user-friendly error message."""
    error_msg = str(e).lower()
    
    if "timeout" in error_msg:
        return "Request timed out. Please try again."
    elif "connection" in error_msg or "network" in error_msg:
        return "Network error. Please check your connection."
    elif "authentication" in error_msg or "auth" in error_msg:
        return "Authentication failed. Please check your credentials."
    elif "rate" in error_msg or "quota" in error_msg:
        return "Rate limit exceeded. Please try again later."
    else:
        return "An error occurred while processing your request. Please try again."