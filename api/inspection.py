"""
app/api/inspection.py — Inspection AI Search
Hybrid retrieval: Elasticsearch BM25 + Qdrant ANN → RRF merge → CrossEncoder rerank
"""
import asyncio
import logging
import re
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field

from core.async_utils import safe_to_thread

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/inspection", tags=["Inspection NLP Search"])

# ---------------------------------------------------------------------------
# Lazy singletons
# ---------------------------------------------------------------------------
_qdrant_client = None
_embedder = None
_es_client = None
_reranker = None


def _get_qdrant():
    global _qdrant_client
    if _qdrant_client is None:
        from qdrant_client import QdrantClient
        from config.settings import settings
        _qdrant_client = QdrantClient(url=settings.qdrant_url, timeout=10)
        logger.info("[router] Qdrant connected: %s", settings.qdrant_url)
    return _qdrant_client


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        from config.settings import settings
        from pathlib import Path
        model_path = Path(str(settings.embedding_model_path))
        if model_path.exists():
            src, local_only = str(model_path), True
        else:
            # Force local_files_only=True to prevent HF network hangs.
            # The model should already be in ~/.cache/huggingface/hub.
            src, local_only = settings.embedding_model_name, True
        logger.info("[router] Loading embedder: %s (local=%s)", src, local_only)
        _embedder = SentenceTransformer(src, local_files_only=local_only)
    return _embedder


def _get_es():
    global _es_client
    if _es_client is None:
        from elasticsearch import Elasticsearch
        from config.settings import settings
        kwargs: Dict[str, Any] = dict(
            hosts=[settings.elasticsearch_url],
            basic_auth=(settings.elasticsearch_username, settings.elasticsearch_password),
            request_timeout=30,
        )
        if settings.elasticsearch_verify_certs:
            if settings.elasticsearch_ca_certs:
                kwargs["ca_certs"] = settings.elasticsearch_ca_certs
            else:
                logger.warning(
                    "[router] elasticsearch_verify_certs=True but elasticsearch_ca_certs "
                    "is not set — disabling cert verification to avoid SSL errors. "
                    "Set ELASTICSEARCH_CA_CERTS in the environment to fix this."
                )
                kwargs["verify_certs"] = False
                kwargs["ssl_show_warn"] = False
        else:
            kwargs["verify_certs"] = False
            kwargs["ssl_show_warn"] = False

        _es_client = Elasticsearch(**kwargs)

        try:
            if not _es_client.ping():
                raise RuntimeError(
                    f"Elasticsearch ping failed — check URL/credentials: {settings.elasticsearch_url}"
                )
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Elasticsearch connection error: {exc}") from exc

        logger.info("[router] Elasticsearch connected: %s", settings.elasticsearch_url)
    return _es_client


def _get_reranker():
    global _reranker
    if _reranker is None:
        try:
            from sentence_transformers import CrossEncoder
            from config.settings import settings
            _reranker = CrossEncoder(settings.reranker_model_name)
            logger.info("[router] CrossEncoder loaded: %s", settings.reranker_model_name)
        except Exception as exc:
            logger.warning("[router] CrossEncoder unavailable, skipping rerank: %s", exc)
            _reranker = False  # False = "tried and failed"; None = "not tried yet"
    return _reranker if _reranker is not False else None


# ---------------------------------------------------------------------------
# Query intent — decide whether to invoke RAG
# ---------------------------------------------------------------------------
# NOTE: "find" intentionally excluded from lookup patterns — it matched NL
# queries like "find cases where funds were diverted", bypassing RAG for
# synthesis queries that actually need it.
_LOOKUP_RE = re.compile(
    r"\b\d{4}-[A-Z]{3,4}-\d+\b"  # case ID  e.g. 2026-BLK-87
    r"|\bstatus\s+of\b"
    r"|\bwhat is the\b.{0,40}\bcase\b"
    r"|\bshow me\b|\bget me\b|\bfetch\b|\bgive me\b",
    re.IGNORECASE,
)


def _should_use_rag(query: str) -> bool:
    return not bool(_LOOKUP_RE.search(query))


# ---------------------------------------------------------------------------
# Elasticsearch BM25 search
# ---------------------------------------------------------------------------
def _es_search(query: str, size: int = 20, from_date: Optional[str] = None, to_date: Optional[str] = None) -> List[tuple]:
    from config.settings import settings

    bool_query = {
        "should": [
            {
                "multi_match": {
                    "query": query,
                    "fields": [
                        "ick_enf_vltn_txt^3",
                        "ick_qry^2",
                        "violation_summary^2",
                        "text",
                        "ins_mem_nm^2",
                    ],
                    "type": "best_fields",
                    "operator": "or",
                }
            },
            {"term": {"ins_case_id": {"value": query, "boost": 5.0}}},
            {"term": {"ins_mem_cd": {"value": query, "boost": 4.0}}},
        ],
        "minimum_should_match": 1,
    }

    if from_date or to_date:
        date_range = {}
        if from_date:
            date_range["gte"] = from_date
        if to_date:
            date_range["lte"] = to_date
        bool_query["filter"] = [{"range": {"ick_crtd_dt": date_range}}]

    body = {
        "query": {"bool": bool_query},
        "size": size,
        "_source": [
            "ins_case_id", "ins_mem_cd", "ins_mem_nm",
            "ick_enf_vltn_txt", "ick_qry", "violation_summary",
            "stat_value", "ick_crtd_dt", "ick_updt_dt", "text",
            "ick_map_id",
        ],
    }
    try:
        resp = _get_es().search(
            index=settings.elasticsearch_index, 
            body=body,
            ignore_unavailable=True
        )
        return [
            (hit["_source"], hit.get("_score", 0.0))
            for hit in resp.get("hits", {}).get("hits", [])
        ]
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"[router] Elasticsearch {settings.elasticsearch_index} error: {e}")
        return []


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion merge
# ---------------------------------------------------------------------------
def _rrf_merge(vector_hits: List[tuple], bm25_hits: List[tuple], k: int = 60) -> List[Dict[str, Any]]:
    scores: Dict[str, float] = {}
    payload_by_id: Dict[str, Dict] = {}

    def _key(p: Dict) -> str:
        return p.get("ins_case_id") or p.get("ins_id") or str(id(p))

    for rank, (payload, _) in enumerate(vector_hits):
        key = _key(payload)
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
        payload_by_id.setdefault(key, payload)

    for rank, (payload, _) in enumerate(bm25_hits):
        key = _key(payload)
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
        payload_by_id.setdefault(key, payload)

    return [
        payload_by_id[cid]
        for cid, _ in sorted(scores.items(), key=lambda x: -x[1])
        if cid in payload_by_id
    ]


# ---------------------------------------------------------------------------
# Cross-encoder rerank
# ---------------------------------------------------------------------------
def _rerank(query: str, payloads: List[Dict], top_k: int) -> List[Dict]:
    reranker = _get_reranker()
    if not reranker or not payloads:
        return payloads[:top_k]

    texts = [
        (
            query,
            " ".join(
                str(p.get(f, ""))
                for f in ["violation_summary", "ick_qry", "ick_enf_vltn_txt"]
                if p.get(f)
            ),
        )
        for p in payloads
    ]
    scores = reranker.predict(texts)  # type: ignore
    ranked = sorted(zip(scores, payloads), key=lambda x: -float(x[0]))
    return [p for _, p in ranked[:top_k]]


# ---------------------------------------------------------------------------
# Date helpers
# ---------------------------------------------------------------------------
_DATE_FMTS = ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d"]


def _parse_case_date(raw: str) -> Optional[datetime]:
    for fmt in _DATE_FMTS:
        try:
            return datetime.strptime(raw.strip().split(".")[0], fmt)
        except (ValueError, AttributeError):
            continue
    return None


def _passes_date_filter(payload: Dict, from_date: Optional[str], to_date: Optional[str]) -> bool:
    if not from_date and not to_date:
        return True

    parsed_from = datetime.strptime(from_date, "%Y-%m-%d") if from_date else None
    parsed_to = (
        datetime.strptime(to_date, "%Y-%m-%d") + timedelta(days=1) - timedelta(seconds=1)
        if to_date else None
    )

    crtd = _parse_case_date(payload.get("ick_crtd_dt", ""))
    updt = _parse_case_date(payload.get("ick_updt_dt", ""))

    if crtd is None and updt is None:
        return True

    if parsed_from:
        if not ((crtd and crtd >= parsed_from) or (updt and updt >= parsed_from)):
            return False
    if parsed_to:
        if not ((crtd and crtd <= parsed_to) or (updt and updt <= parsed_to)):
            return False
    return True


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class InspectionSearchRequest(BaseModel):
    query: str = Field(..., description="Natural language or keyword query")
    top_k: int = Field(default=20, ge=1, le=50)
    from_date: Optional[str] = Field(default=None, description="DD-MM-YYYY")
    to_date: Optional[str] = Field(default=None, description="DD-MM-YYYY")


class EnforcementCaseCard(BaseModel):
    map_id: str
    case_id: str
    member_name: str
    violation: str
    status: str
    violation_summary: str
    case_summary: str
    created_date: str
    updated_date: str


class InspectionSearchResponse(BaseModel):
    query: str
    total_results: int
    retrieval_time_ms: float
    cases: List[EnforcementCaseCard]
    answer: Optional[str] = None
    answer_confidence: Optional[float] = None


# ---------------------------------------------------------------------------
# Search endpoint
# ---------------------------------------------------------------------------
@router.get(
    "/search",
    response_model=InspectionSearchResponse,
    summary="Search inspection cases",
    description="""Search enforcement inspection cases using NLP. Supports natural language queries and keyword search.
    Requires authentication."""
)
async def search_inspection_cases(request: InspectionSearchRequest = Depends()):
    start = time.time()

    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        from repositories.search_history_repository import SearchHistoryRepository
        SearchHistoryRepository.upsert_query("", request.query.strip(), "INSPECTION_SEARCH")
    except Exception as e:
        logger.warning(f"[router] Failed to save search history: {e}")

    _from_dt = _to_dt = None
    try:
        if request.from_date:
            _from_dt = datetime.strptime(request.from_date, "%d-%m-%Y")
            request.from_date = _from_dt.strftime("%Y-%m-%d")
        if request.to_date:
            _to_dt = datetime.strptime(request.to_date, "%d-%m-%Y")
            request.to_date = _to_dt.strftime("%Y-%m-%d")
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date format. Use DD-MM-YYYY.")

    if _from_dt and _to_dt and _to_dt < _from_dt:
        raise HTTPException(status_code=400, detail="End date cannot precede start date.")

    try:
        from config.settings import settings
        embedder = _get_embedder()
        qdrant = _get_qdrant()

        query_vector: List[float] = embedder.encode(request.query, normalize_embeddings=True).tolist()

        fetch_limit = 20

        def _qdrant_search():
            try:
                return qdrant.query_points(
                    collection_name=settings.qdrant_collection,
                    query=query_vector,
                    limit=fetch_limit,
                    with_payload=True,
                )
            except Exception as e:
                logger.warning(f"[router] Qdrant {settings.qdrant_collection} error: {e}")
                return None

        qdrant_resp, es_hits = await asyncio.gather(
            safe_to_thread(_qdrant_search),
            safe_to_thread(_es_search, request.query, fetch_limit, request.from_date, request.to_date),
        )

        vector_hits = [
            (getattr(h, "payload", {}) or {}, getattr(h, "score", 0.0))
            for h in (getattr(qdrant_resp, "points", []) or [])
            if getattr(h, "score", 0.0) >= 0.65
        ]

        merged = _rrf_merge(vector_hits, es_hits)
        reranked = _rerank(request.query, merged, top_k=fetch_limit)

        reranked = [p for p in reranked if _passes_date_filter(p, request.from_date, request.to_date)]

        cases: List[EnforcementCaseCard] = []
        raw_chunks: List[Dict] = []
        seen: set = set()

        for payload in reranked:
            case_id = payload.get("ins_case_id", "")

            # BUG FIX: the indexer writes the map/watermark field as
            # "ick_map_id" (see app/ingestion/inspection_indexer.py
            # _build_payload). This previously read "map_id", a key that was
            # never written, so map_id was always empty and EVERY result
            # fell through to the hash-based synthetic-ID branch below —
            # defeating true dedup and making "status of case <id>" lookups
            # match on a hash instead of the real Oracle watermark ID.
            map_id = payload.get("ick_map_id", "")

            if not case_id or not map_id:
                if case_id:
                    v_txt = payload.get("ick_enf_vltn_txt", "").strip()
                    map_id = str(abs(hash(f"{case_id}_{v_txt}")))
                else:
                    continue

            map_id = str(map_id)
            if map_id in seen:
                continue
            seen.add(map_id)
            raw_chunks.append({
                "case_id": case_id,
                "member_name": payload.get("ins_mem_nm", "Unknown"),
                "status": payload.get("stat_value", "Unknown"),
                "violation": payload.get("ick_enf_vltn_txt", ""),
                "violation_summary": payload.get("violation_summary", ""),
                "case_summary": payload.get("document_summary", ""),
                "ick_qry": payload.get("ick_qry", ""),
            })
            cases.append(EnforcementCaseCard(
                map_id=map_id,
                case_id=case_id,
                member_name=payload.get("ins_mem_nm", ""),
                violation=payload.get("ick_enf_vltn_txt", ""),
                status=payload.get("stat_value", ""),
                violation_summary=payload.get("violation_summary", ""),
                case_summary=payload.get("document_summary", ""),
                created_date=payload.get("ick_crtd_dt", ""),
                updated_date=payload.get("ick_updt_dt", ""),
            ))
            if len(cases) >= request.top_k:
                break

        if not cases and (request.from_date or request.to_date):
            return InspectionSearchResponse(
                query=request.query,
                total_results=0,
                retrieval_time_ms=round((time.time() - start) * 1000, 2),
                cases=[],
                answer="No records found for selected date range",
                answer_confidence=1.0,
            )

        answer: Optional[str] = None
        confidence: Optional[float] = None

        if settings.use_answer_generation and cases and _should_use_rag(request.query):
            try:
                from core.enforcement_answer_generator import get_enforcement_answer_generator
                llm_start = time.time()
                result = get_enforcement_answer_generator().generate_answer(request.query, raw_chunks[:7])
                answer = result.get("answer")
                confidence = result.get("confidence")
                llm_time = round((time.time() - llm_start) * 1000, 2)
                logger.info(f"[router] LLM generation time: {llm_time}ms")
            except Exception as exc:
                logger.warning("[router] RAG failed: %s", exc)
        elif settings.use_answer_generation and cases:
            logger.info("[router] Skipping RAG for lookup query: %r", request.query)

        retrieval_ms = round((time.time() - start) * 1000, 2)
        logger.info("[router] query=%r results=%d time=%.1fms", request.query, len(cases), retrieval_ms)

        return InspectionSearchResponse(
            query=request.query,
            total_results=len(cases),
            retrieval_time_ms=retrieval_ms,
            cases=cases,
            answer=answer,
            answer_confidence=confidence,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("[router] Search failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error during NLP search.")
