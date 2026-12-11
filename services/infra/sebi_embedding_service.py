"""
app/services/infra/sebi_embedding_service.py

SEBI-specific embedding model (bge-m3, 1024-dim). A separate class from the
shared `EmbeddingService` (MiniLM, 384-dim, used by NSE/BSE/byelaws) is
required rather than an optional constructor argument, because
`EmbeddingService` caches its model on a CLASS-level `_model` attribute
shared by every instance — passing a different model name into that class
would either reuse a wrongly-dimensioned cached model or silently
re-clobber the cache for every other caller in the process. Same
class-level-singleton pattern, just isolated under its own class.
"""
from sentence_transformers import SentenceTransformer

from config.regulations_settings import SEBI_EMBEDDING_DIMENSION, SEBI_EMBEDDING_MODEL_NAME


class SebiEmbeddingService:

    _model = None

    def __init__(self):
        if SebiEmbeddingService._model is None:
            print(f"\nLoading SEBI Embedding Model ({SEBI_EMBEDDING_MODEL_NAME})...")
            SebiEmbeddingService._model = SentenceTransformer(SEBI_EMBEDDING_MODEL_NAME)
            print("SEBI Embedding Model Loaded")

        self.model = SebiEmbeddingService._model

    @property
    def dimension(self) -> int:
        return SEBI_EMBEDDING_DIMENSION

    def generate_embedding(self, text):
        if not text:
            return []
        return self.model.encode(text, normalize_embeddings=True).tolist()
