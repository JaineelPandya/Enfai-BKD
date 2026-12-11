from sentence_transformers import SentenceTransformer

from config.settings import settings


class EmbeddingService:
    """
    Lightweight embedding model used for NSE/BSE circular chunk ingestion
    and for querying the nse_circulars / bse_circulars Qdrant collections
    (384-dim, all-MiniLM-L6-v2 by default).

    NOTE: This is intentionally a *different* model from the one used for
    Inspection semantic search (BAAI/bge-large-en-v1.5, 1024-dim — see
    app/ingestion/inspection_indexer.py and app/api/inspection.py). Mixing
    the two up will silently produce zero/garbage results against whichever
    collection was built with the other model, because Qdrant enforces a
    fixed vector dimension per collection. Query code must pick the
    embedder that matches the collection it's about to search — see
    app/services/search/search_service.py for how that's kept straight.
    """

    _model = None

    def __init__(self):
        if EmbeddingService._model is None:
            model_path = settings.circular_embedding_model_path
            model_name = settings.circular_embedding_model_name
            
            if model_path.exists():
                print(f"\nLoading Circular Embedding Model from local path ({model_path})...")
                EmbeddingService._model = SentenceTransformer(str(model_path), local_files_only=True)
            else:
                print(f"\nLoading Circular Embedding Model ({model_name})...")
                EmbeddingService._model = SentenceTransformer(model_name)
            
            print("Embedding Model Loaded")

        self.model = EmbeddingService._model

    @property
    def dimension(self) -> int:
        return settings.circular_embedding_dimension

    def generate_embedding(self, text):
        if not text:
            return []
        return self.model.encode(text).tolist()
