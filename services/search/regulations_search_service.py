"""
app/services/search/regulations_search_service.py — hybrid search across
NSE byelaws + SEBI Master Circulars + SEBI Circulars.

Follows the same CORE technique as SearchService (multi-collection Qdrant
search + multi-index Elasticsearch search + Reciprocal Rank Fusion), but
deliberately does NOT port SearchService's NSE/BSE-specific extras (query
pre-processing, adaptive semantic threshold, title-match boost, the
inspection-linked violation-context boost, cross-encoder reranking) — this
is a scoped-down "core RRF hybrid search", not a byte-for-byte port. See
the integration plan's "deliberate scope simplification" note.

Result shape matches the frontend's existing `CircularResult` type (title,
url, summary, department, publish_date, authority, status, hybrid_score) —
see enforcement-ai/src/app/features/chat-bot/models/chat-bot.model.ts —
so this data is directly usable if the frontend's unwired SEBI/NSE
authority checkboxes are ever wired up to call this endpoint.
"""
import time

from config.regulations_settings import (
    ELASTICSEARCH_INDEX_BYELAWS,
    ELASTICSEARCH_INDEX_SEBI,
    QDRANT_COLLECTION_BYELAWS,
    QDRANT_COLLECTION_SEBI_CIRCULARS,
    QDRANT_COLLECTION_SEBI_MASTER,
)
from repositories.search_audit_repository import SearchAuditRepository
from services.infra.elasticsearch_service import ElasticsearchService
from services.infra.embedding_service import EmbeddingService
from services.infra.qdrant_service import QdrantService
from services.infra.sebi_embedding_service import SebiEmbeddingService
from utils.logger import get_logger

logger = get_logger(__name__)

_MIN_SEMANTIC_SCORE = 0.30
_RRF_K = 60


def _rrf_key(item: dict) -> str:
    return item.get("url") or item.get("title") or ""


def _compute_rrf_scores(keyword_results: list[dict], semantic_results: list[dict], k: int = _RRF_K) -> dict:
    rrf: dict[str, float] = {}
    for rank, item in enumerate(keyword_results, start=1):
        key = _rrf_key(item)
        rrf[key] = rrf.get(key, 0.0) + 1.0 / (k + rank)
    for rank, item in enumerate(semantic_results, start=1):
        key = _rrf_key(item)
        rrf[key] = rrf.get(key, 0.0) + 1.0 / (k + rank)
    return rrf


class RegulationsSearchService:

    def __init__(self):
        self.elastic = ElasticsearchService(index_name=ELASTICSEARCH_INDEX_BYELAWS)
        self.byelaws_embedding = EmbeddingService()
        self.sebi_embedding = SebiEmbeddingService()
        self.qdrant = QdrantService(collection_name=QDRANT_COLLECTION_BYELAWS)

    def search(
        self,
        query: str,
        from_date: str = None,
        to_date: str = None,
        include_sebi: bool = True,
        include_byelaws: bool = True,
        log_audit: bool = True,
    ) -> dict:
        start_time = time.time()
        logger.info(
            f"Regulations search: {query!r} (include_sebi={include_sebi}, include_byelaws={include_byelaws})"
        )

        results: dict = {
            "circular_results": [],
            "keyword_results": [],
            "semantic_results": [],
            "hybrid_results": [],
        }

        # ── Semantic (one vector per embedder, one search per collection) ────
        byelaws_vector = self.byelaws_embedding.generate_embedding(query) if include_byelaws else None
        sebi_vector = self.sebi_embedding.generate_embedding(query) if include_sebi else None

        raw_semantic = []
        for vector, collection in (
            (byelaws_vector, QDRANT_COLLECTION_BYELAWS),
            (sebi_vector, QDRANT_COLLECTION_SEBI_MASTER),
            (sebi_vector, QDRANT_COLLECTION_SEBI_CIRCULARS),
        ):
            if not vector:
                continue
            try:
                raw_semantic.extend(
                    self.qdrant.search(
                        vector=vector, limit=20, collection_name=collection,
                        score_threshold=_MIN_SEMANTIC_SCORE,
                    )
                )
            except Exception as exc:
                logger.warning(f"Qdrant {collection} error: {exc}")

        raw_semantic.sort(key=lambda x: x.score, reverse=True)

        seen_semantic = set()
        for item in raw_semantic:
            payload = item.payload or {}
            key = payload.get("document_url") or payload.get("title")
            if not key or key in seen_semantic:
                continue
            seen_semantic.add(key)
            results["semantic_results"].append({
                "score": item.score,
                "title": payload.get("title", ""),
                "url": payload.get("document_url", ""),
                "summary": payload.get("document_summary") or "✨ *AI Summary is currently being generated in the background. Please check back in a few minutes.*",
                "department": payload.get("department", ""),
                "published_date": payload.get("published_date", ""),
                "circular_no": payload.get("circular_no", ""),
                "authority": payload.get("source_name", ""),
                "status": "",
            })
            if len(results["semantic_results"]) >= 20:
                break

        # ── Keyword (Elasticsearch, enabled indices comma-joined) ────────────
        keyword_index_name = ",".join(
            idx for idx, enabled in (
                (ELASTICSEARCH_INDEX_BYELAWS, include_byelaws),
                (ELASTICSEARCH_INDEX_SEBI, include_sebi),
            ) if enabled
        )
        try:
            if keyword_index_name:
                keyword_raw = self.elastic.search(
                    query, size=50, from_date=from_date, to_date=to_date,
                    index_name=keyword_index_name,
                )
                seen_keyword = set()
                for hit in keyword_raw:
                    source = hit["_source"]
                    url = source.get("document_url", "")
                    key = url or source.get("title", "")
                    if key in seen_keyword:
                        continue
                    seen_keyword.add(key)
                    results["keyword_results"].append({
                        "score": hit.get("_score", 0.0),
                        "title": source.get("title", ""),
                        "url": url,
                        "summary": source.get("document_summary") or "✨ *AI Summary is currently being generated in the background. Please check back in a few minutes.*",
                        "department": source.get("department", ""),
                        "published_date": source.get("published_date", ""),
                        "circular_no": source.get("circular_no", ""),
                        "authority": source.get("authority", ""),
                        "status": "",
                    })
                    if len(results["keyword_results"]) >= 20:
                        break
        except Exception as exc:
            logger.error(f"Elasticsearch error: {exc}")

        # ── RRF fusion ────────────────────────────────────────────────────────
        keyword_map = {_rrf_key(item): item for item in results["keyword_results"]}
        semantic_map = {_rrf_key(item): item for item in results["semantic_results"]}
        rrf_scores = _compute_rrf_scores(results["keyword_results"], results["semantic_results"])

        hybrid_map = {}
        for key in set(keyword_map) | set(semantic_map):
            base = keyword_map.get(key) or semantic_map.get(key)
            hybrid_map[key] = {
                **base,
                "hybrid_score": round(rrf_scores.get(key, 0.0), 6),
                "keyword_score": keyword_map.get(key, {}).get("score", 0.0),
                "semantic_score": semantic_map.get(key, {}).get("score", 0.0),
            }

        hybrid_results = sorted(hybrid_map.values(), key=lambda x: x["hybrid_score"], reverse=True)
        results["hybrid_results"] = hybrid_results
        results["circular_results"] = hybrid_results

        try:
            if log_audit:
                SearchAuditRepository.log_search(
                    query, len(results["keyword_results"]), len(results["semantic_results"]),
                    len(results["hybrid_results"]),
                )
        except Exception as exc:
            logger.error(f"Search audit error: {exc}")

        execution_time = round(time.time() - start_time, 2)
        results["execution_time"] = execution_time
        results["metrics"] = {"total_execution_time": execution_time}
        logger.info(f"Regulations search complete in {execution_time}s — {len(hybrid_results)} result(s)")
        return results
