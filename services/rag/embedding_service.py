"""
Embedding Service for RAG Q&A system.

Generates vector embeddings using sentence-transformers.
Optimized for CPU-only operation.
"""

import gc
import os
import numpy as np
from typing import List, Optional
from sentence_transformers import SentenceTransformer
from utils.logger import get_logger
from config.settings import settings

logger = get_logger("embedding_service")

# Configuration - from environment
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", str(settings.embedding_dimension)))
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", settings.embedding_model_name)

logger.info(f"Embedding model path: {EMBEDDING_MODEL}")

# BGE (English) retrieval models are trained so that SHORT QUERIES carry this instruction
# while passages do not. Without it, question-to-passage matching is noticeably weaker.
# Set EMBEDDING_QUERY_INSTRUCTION="" in .env to disable, or to a custom string.
_DEFAULT_BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def _resolve_query_instruction() -> str:
    env = os.getenv("EMBEDDING_QUERY_INSTRUCTION")
    if env is not None:
        return env
    name = (EMBEDDING_MODEL or "").lower()
    if "bge" in name and "m3" not in name and "zh" not in name:
        return _DEFAULT_BGE_QUERY_INSTRUCTION
    return ""


class EmbeddingService:
    """
    Service for generating text embeddings using BGE-large model.
    """
    
    _instance: Optional["EmbeddingService"] = None
    
    def __init__(self):
        """Initialize embedding model."""
        logger.info(f"Inside INIT")

        self.model_name = EMBEDDING_MODEL
        self.device = EMBEDDING_DEVICE
        self.model = None
        self._load_model()
    
    @classmethod
    def get_instance(cls) -> "EmbeddingService":
        """Get singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def _load_model(self):
        """Load the embedding model once."""
        if self.model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            logger.info(f"Device: {self.device}")
            
            try:
                # Clear memory before loading
                gc.collect()
                
                # Load model
                self.model = SentenceTransformer(
                    self.model_name,
                    device=self.device
                )
                
                logger.info(f"? Embedding model loaded (dim={EMBEDDING_DIM})")
            
            except Exception as e:
                logger.error(f"? Failed to load embedding model: {e}")
                raise
    
    def encode_query(self, text: str) -> Optional[List[float]]:
        """
        Generate embedding for a single query.
        
        Args:
            text: Query text
            
        Returns:
            Embedding vector as list of floats, or None if error
        """
        if not text or not text.strip():
            logger.warning("Empty query provided")
            return None
        
        try:
            instruction = _resolve_query_instruction()
            embedding = self.model.encode(
                f"{instruction}{text}" if instruction else text,
                convert_to_numpy=True,
                normalize_embeddings=True  # Normalize for cosine similarity
            )
            
            return embedding.tolist()
        
        except Exception as e:
            logger.error(f"Error encoding query: {e}")
            return None
    
    def encode_batch(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts.
        
        Args:
            texts: List of text chunks
            batch_size: Size of processing batches
            show_progress: Show progress bar
            
        Returns:
            List of embedding vectors
        """
        if not texts:
            logger.warning("Empty text list provided")
            return []
        
        try:
            all_embeddings = []
            
            # Process in batches to manage memory
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i+batch_size]
                batch_num = (i // batch_size) + 1
                total_batches = (len(texts) - 1) // batch_size + 1
                
                logger.info(f"Processing batch {batch_num}/{total_batches} ({len(batch)} texts)")
                
                # Generate embeddings for batch
                batch_embeddings = self.model.encode(
                    batch,
                    convert_to_numpy=True,
                    show_progress_bar=show_progress and len(batch) > 10,
                    normalize_embeddings=True
                )
                
                # Add to results
                all_embeddings.extend(batch_embeddings.tolist())
                
                # Clear memory between batches
                if i + batch_size < len(texts):
                    gc.collect()
            
            logger.info(f"? Generated {len(all_embeddings)} embeddings")
            return all_embeddings
        
        except Exception as e:
            logger.error(f"Error encoding batch: {e}", exc_info=True)
            return []


# Convenience function for backward compatibility
def generate_query_embedding(query: str) -> Optional[List[float]]:
    """Generate embedding for a query string."""
    return EmbeddingService.get_instance().encode_query(query)


def generate_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for a batch of texts."""
    return EmbeddingService.get_instance().encode_batch(texts)