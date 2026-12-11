# quadranr_service.py
from httpx import HTTPTransport
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)

from config.settings import settings
from services.infra.backend_proxy import backend_proxy_url


class QdrantService:
    """
    Thin wrapper around QdrantClient.

    BUG FIX: previously hardcoded host="localhost", port=6333 — ignored
    settings.qdrant_host/qdrant_port entirely, so server deployments (where
    Qdrant isn't on localhost) silently connected to nothing or the wrong
    instance. Now uses settings.qdrant_url.

    BUG FIX: previously defaulted collection_name to "nse_circulars" — the
    BSE ingestion service instantiated `QdrantService()` with no argument
    and ended up writing BSE vectors into the NSE collection. Callers must
    now pass an explicit collection_name (still keeps a default for
    call-sites that only ever touch one collection, but the default matches
    the source it's declared for).
    """

    def __init__(self, collection_name: str = settings.qdrant_collection_nse, vector_size: int = 384):
        self.collection_name = collection_name
        self.vector_size = vector_size
        proxy_url = backend_proxy_url("QDRANT_PROXY_URL")
        # The SDK's compatibility probe uses a separate HTTP client.
        self.client = QdrantClient(
            url=settings.qdrant_url,
            check_compatibility=False,
            transport=HTTPTransport(proxy=proxy_url, trust_env=False),
            trust_env=False,
        )

    def create_collection(self):
        collections = self.client.get_collections()
        names = [c.name for c in collections.collections]

        if self.collection_name in names:
            print("Qdrant Collection Already Exists")
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            # vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            vectors_config=VectorParams(size=self.vector_size, distance=Distance.DOT),
        )
        print("Qdrant Collection Created")

    def insert_document(self, doc_id, vector, payload):
        return self.client.upsert(
            collection_name=self.collection_name,
            points=[PointStruct(id=doc_id, vector=vector, payload=payload)],
            wait=True,
        )

    def search(self, vector, limit=20, collection_name=None, score_threshold: float = 0.30, query_filter=None, **kwargs):
        """
        Search *collection_name* (or the default collection) for the *limit*
        nearest neighbours of *vector*.
        
        Args:
            vector: The embedding vector to search with
            limit: Maximum number of results to return
            collection_name: Target collection (uses default if None)
            score_threshold: Minimum score threshold for results
            query_filter: Optional Qdrant Filter object for authority-based filtering
        """
        from utils.logger import get_logger
        logger = get_logger(__name__)
        
        target_collection = collection_name if collection_name else self.collection_name
        query_params = {
            "collection_name": target_collection,
            "query": vector,
            "limit": limit,
        }
        if score_threshold is not None:
            query_params["score_threshold"] = score_threshold
        if query_filter is not None:
            query_params["query_filter"] = query_filter
            logger.info(f"[Qdrant] Filter applied to collection '{target_collection}'")

        response = self.client.query_points(**query_params)
        points = response.points
        
        # Log retrieved chunks with scores
        logger.info(
            f"[Qdrant] Collection='{target_collection}' | "
            f"ScoreThreshold={score_threshold} | "
            f"Limit={limit} | "
            f"Retrieved={len(points)} points"
        )
        
        for idx, point in enumerate(points[:10]):  # Log top 10 for brevity
            payload = point.payload or {}
            logger.info(
                f"[Qdrant] Rank={idx+1} | "
                f"ID={point.id} | "
                f"Score={point.score:.4f} | "
                f"Title='{payload.get('title', 'N/A')}' | "
                f"Authority='{payload.get('source_name', payload.get('authority', 'N/A'))}' | "
                f"CaseID='{payload.get('ins_case_id', payload.get('case_id', 'N/A'))}' | "
                f"URL='{payload.get('document_url', 'N/A')}'"
            )
        
        if len(points) > 10:
            logger.info(f"[Qdrant] ... and {len(points) - 10} more results")
        
        return points

    def search_by_department(self, vector, department, limit=20):
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            query_filter=Filter(
                must=[FieldCondition(key="department", match=MatchValue(value=department))]
            ),
            limit=limit,
        )
        return response.points

    def get_collection_count(self):
        return self.client.count(collection_name=self.collection_name).count

    def get_collection_info(self):
        return self.client.get_collection(self.collection_name)

    def delete_collection(self):
        collections = self.client.get_collections()
        names = [c.name for c in collections.collections]
        if self.collection_name in names:
            self.client.delete_collection(collection_name=self.collection_name)
            print("Qdrant Collection Deleted")

    def recreate_collection(self):
        self.delete_collection()
        self.create_collection()
 
