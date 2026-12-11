"""
app/ingestion/inspection_indexer_custom.py

Unified Elasticsearch + Qdrant indexer for Inspection cases.
Custom version with hardcoded collection/index names.

Modes:
  full_reindex  — wipe both stores and re-index everything (first run / recovery).
  incremental   — fetch only rows with ICK_MAP_ID > last_indexed_map_id,
                  then upsert into both stores. Safe to run on a schedule.

Usage:
  python -m app.ingestion.inspection_indexer_custom               # incremental (default)
  python -m app.ingestion.inspection_indexer_custom --full         # full reindex
  python -m app.ingestion.inspection_indexer_custom --since "2023-05-24 00:00:00"
"""
import argparse
import json
import logging
import uuid
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.document_summarizer import get_document_summarizer
from db.oracle_inspection_client import is_indexable_row

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

# State file that persists the last indexed watermark between runs.
_STATE_PATH = Path("data/indexer_state.json")

# ── HARDCODED COLLECTION/INDEX NAMES ────────────────────────────────────────
# Qdrant collection name (hardcoded)
QDRANT_COLLECTION_NAME = "inspection_cases_custom"

# Elasticsearch index name (hardcoded)
ELASTICSEARCH_INDEX_NAME = "inspection_non_compliance_custom"
# ─────────────────────────────────────────────────────────────────────────────


def _load_state() -> Dict[str, Any]:
    if _STATE_PATH.exists():
        try:
            return json.loads(_STATE_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("[indexer] Could not read state file: %s", exc)
    return {"last_updt_dt": "2000-01-01 00:00:00", "last_run": None}


def _save_state(state: Dict[str, Any]) -> None:
    _STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


# ── Text builder ─────────────────────────────────────────────────────────
def _build_index_text(row: Dict[str, Any]) -> str:
    """Construct the dense, human-readable string that gets embedded."""
    parts = [
        f"Member: {row.get('ins_mem_nm', '')} ({row.get('ins_mem_cd', '')})",
        f"Case ID: {row.get('ins_case_id', '')}",
        f"Stage: {row.get('stat_value', '')}",
    ]
    vltn = (row.get("ick_enf_vltn_txt") or "").strip()
    qry = (row.get("ick_qry") or "").strip()
    if vltn:
        parts.append(f"Violation: {vltn}")
    if qry:
        parts.append(f"Query: {qry}")
    return ". ".join(p for p in parts if p)


# ── Payload builder ──────────────────────────────────────────────────────
def _build_payload(row: Dict[str, Any], chunk_text: str) -> Dict[str, Any]:
    vltn = str(row.get("ick_enf_vltn_txt") or "").strip()
    qry = str(row.get("ick_qry") or "").strip()
    case_id = str(row.get("ins_case_id", "")).strip()
    stat_val = str(row.get("stat_value", "")).strip()

    summary_parts = []
    if case_id:
        summary_parts.append(f"Case ID: {case_id}")
    if vltn:
        summary_parts.append(f"Violation: {vltn}")
    if stat_val:
        summary_parts.append(f"Status: {stat_val}")
    if qry:
        summary_parts.append(f"Details: {qry}")

    combined_summary = " | ".join(summary_parts)

    return {
        "ins_id":            str(row.get("ins_id", "")),
        "ins_case_id":       str(row.get("ins_case_id", "")),
        "ins_mem_cd":        str(row.get("ins_mem_cd", "")),
        "ins_mem_nm":        str(row.get("ins_mem_nm", "")),
        "stat_value":        str(row.get("stat_value", "")),
        "ick_enf_vltn_txt":  str(row.get("ick_enf_vltn_txt", "")),
        "ick_qry":           str(row.get("ick_qry", "")),
        "violation_summary": combined_summary,
        "map_id":            str(row.get("ick_map_id", "")),
        "ick_crtd_dt":       str(row.get("ick_crtd_dt", "")),
        "ick_updt_dt":       str(row.get("ick_updt_dt", "")),
        "text":              chunk_text,
        "document_summary":  str(row.get("document_summary", "")),
        "violation_type":    str(row.get("violation_type", "")),
        "keywords":          str(row.get("keywords", "")),
        "named_entities":    str(row.get("named_entities", "")),
        "authority":         str(row.get("authority", "")),
        "department":        str(row.get("department", "")),
        "published_date":    str(row.get("published_date", "")),
        "circular_no":       str(row.get("circular_no", "")),
        "stage":             str(row.get("stage", "")),
    }


class UnifiedIndexer:
    def __init__(self) -> None:
        from config.settings import settings
        from sentence_transformers import SentenceTransformer
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from qdrant_client import QdrantClient
        from qdrant_client.models import PointStruct, VectorParams, Distance
        from elasticsearch import Elasticsearch
        from db.oracle_inspection_client import get_inspection_oracle_client

        logger.info("[indexer] Initialising …")

        self.settings = settings
        self.PointStruct = PointStruct
        self.VectorParams = VectorParams
        self.Distance = Distance

        self.qdrant = QdrantClient(url=settings.qdrant_url, timeout=60)

        es_kwargs: Dict[str, Any] = {
            "basic_auth": (settings.elasticsearch_username, settings.elasticsearch_password),
            "verify_certs": settings.elasticsearch_verify_certs,
            "request_timeout": 30,
        }
        if not settings.elasticsearch_verify_certs:
            import urllib3
            urllib3.disable_warnings()
        self.es = Elasticsearch(settings.elasticsearch_url, **es_kwargs)
        if not self.es.ping():
            logger.warning("[indexer] Elasticsearch ping failed — check URL/credentials")

        model_path = Path(settings.embedding_model_path)
        if model_path.exists():
            load_from = str(model_path)
            local_files_only = True
        else:
            load_from = settings.embedding_model_name
            local_files_only = False
        logger.info(
            "[indexer] Loading embedding model from: %s (%s)",
            load_from,
            "local-only" if local_files_only else "hf",
        )
        self.model = SentenceTransformer(load_from, local_files_only=local_files_only)

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        self.oracle = get_inspection_oracle_client()

    # ── Collection / index management ────────────────────────────────
    def _ensure_qdrant_collection(self, wipe: bool = False) -> None:
        # HARDCODED collection name
        cname = QDRANT_COLLECTION_NAME
        exists = self.qdrant.collection_exists(cname)
        if wipe and exists:
            self.qdrant.delete_collection(cname)
            logger.info("[indexer] Deleted Qdrant collection '%s'", cname)
            exists = False
        if not exists:
            self.qdrant.create_collection(
                collection_name=cname,
                vectors_config=self.VectorParams(
                    size=self.settings.embedding_dimension,
                    distance=self.Distance.COSINE,
                ),
            )
            logger.info("[indexer] Created Qdrant collection '%s'", cname)

    def _ensure_es_index(self, wipe: bool = False) -> None:
        # HARDCODED index name
        idx = ELASTICSEARCH_INDEX_NAME
        if wipe and self.es.indices.exists(index=idx):
            self.es.indices.delete(index=idx)
            logger.info("[indexer] Deleted ES index '%s'", idx)
        if not self.es.indices.exists(index=idx):
            self.es.indices.create(
                index=idx,
                body={
                    "settings": {
                        "analysis": {
                            "filter": {
                                "english_stemmer": {"type": "stemmer", "name": "english"}
                            },
                            "analyzer": {
                                "english_text": {
                                    "type": "custom",
                                    "tokenizer": "standard",
                                    "filter": ["lowercase", "english_stemmer"],
                                }
                            },
                        }
                    },
                    "mappings": {
                        "properties": {
                            "ins_id":            {"type": "keyword"},
                            "ins_case_id":       {"type": "keyword"},
                            "ins_mem_cd":        {"type": "keyword"},
                            "ins_mem_nm":        {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
                            "stat_value":        {"type": "keyword"},
                            "ick_enf_vltn_txt":  {"type": "text", "analyzer": "english_text"},
                            "ick_qry":           {"type": "text", "analyzer": "english_text"},
                            "violation_summary": {"type": "text", "analyzer": "english_text"},
                            "ick_map_id":        {"type": "long"},
                            "ick_updt_dt":       {"type": "keyword"},
                            "text":              {"type": "text", "analyzer": "english_text"},
                            "document_summary":  {"type": "text", "analyzer": "english_text"},
                            "violation_type":    {"type": "keyword"},
                            "keywords":          {"type": "text"},
                            "named_entities":    {"type": "text"},
                            "authority":         {"type": "keyword"},
                            "department":        {"type": "keyword"},
                            "published_date":    {"type": "keyword"},
                            "circular_no":       {"type": "keyword"},
                            "stage":             {"type": "keyword"},
                            "embedding":         {"type": "dense_vector", "dims": self.settings.embedding_dimension},
                        }
                    },
                },
            )
            logger.info("[indexer] Created ES index '%s'", idx)

    # ── Delete propagation ────────────────────────────────────────────
    def _delete_by_map_ids(self, map_ids: List[str], batch_size: int = 1000) -> int:
        """Remove every existing chunk/point for these map_ids from both
        Qdrant and Elasticsearch, matched on the payload's map_id field
        (not the deterministic point id) so this works regardless of how
        many chunks the row previously produced.

        Batches into groups of `batch_size` and issues ONE Qdrant delete +
        ONE ES delete_by_query per batch (MatchAny / terms), instead of one
        network round-trip per map_id. At production scale (~85L rows,
        incremental runs that can touch tens of thousands of changed rows)
        a per-id loop here would dominate total run time; this cuts a
        50,000-id run from 100,000 calls down to ~50-100.

        Used for two purposes:
          1. Rows that are no longer indexable (IS_DEL != 0, or status
             deleted) — permanent removal.
          2. Rows being updated — old entries are wiped before the fresh
             chunks/embeddings for the new content are inserted, per the
             delete-then-insert strategy for updates.
        """
        from qdrant_client.models import Filter, FieldCondition, MatchAny

        cleaned = sorted({str(m).strip() for m in map_ids if str(m).strip()})
        if not cleaned:
            return 0

        for i in range(0, len(cleaned), batch_size):
            batch = cleaned[i:i + batch_size]

            try:
                self.qdrant.delete(
                    collection_name=QDRANT_COLLECTION_NAME,  # HARDCODED
                    points_selector=Filter(
                        must=[FieldCondition(key="map_id", match=MatchAny(any=batch))]
                    ),
                )
            except Exception as e:
                logger.warning("[indexer] Qdrant batch delete failed (%d ids): %s", len(batch), e)

            try:
                self.es.delete_by_query(
                    index=ELASTICSEARCH_INDEX_NAME,  # HARDCODED
                    body={"query": {"terms": {"map_id": batch}}},
                    conflicts="proceed",
                    refresh=False,
                )
            except Exception as e:
                logger.warning("[indexer] ES batch delete_by_query failed (%d ids): %s", len(batch), e)

        n_batches = (len(cleaned) + batch_size - 1) // batch_size
        logger.info("[indexer] Deleted existing entries for %d map_id(s) in %d batch(es)", len(cleaned), n_batches)
        return len(cleaned)

    # ── Core indexing logic ──────────────────────────────────────────
    def _index_rows(self, rows: List[Dict[str, Any]]) -> Tuple[int, int]:
        """Chunk, embed, and upsert rows into Qdrant + Elasticsearch.
        Returns (qdrant_points_count, es_docs_count)."""
        from elasticsearch.helpers import bulk
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from config.settings import IS_LOCAL
        import threading

        # 1. Deduplicate rows by ick_map_id
        unique_rows = []
        seen_ids = set()
        for row in rows:
            map_id = row.get("ick_map_id", "")
            if map_id and map_id not in seen_ids:
                seen_ids.add(map_id)
                unique_rows.append(row)
        
        if not unique_rows:
            return 0, 0

        # 2. Batch Summarization
        # We will summarize rows concurrently but NOT update Oracle or Qdrant/ES yet.
        def fetch_summary(row):
            full_text = _build_index_text(row)
            if not row.get("document_summary"):
                if IS_LOCAL:
                    row["document_summary"] = "Summary unavailable (local mock)"
                    row["violation_type"] = ""
                    row["keywords"] = []
                    row["named_entities"] = []
                    row["authority"] = ""
                    row["department"] = ""
                    row["published_date"] = ""
                    row["circular_no"] = ""
                    row["stage"] = ""
                else:
                    summarizer = get_document_summarizer()
                    try:
                        summary_data = summarizer.summarize_and_extract(full_text, document_type="inspection")
                        row["document_summary"] = summary_data.get("summary", "Summary unavailable")
                        row["violation_type"] = summary_data.get("violation_type", "")
                        row["keywords"] = summary_data.get("keywords", [])
                        row["named_entities"] = summary_data.get("named_entities", [])
                        row["authority"] = summary_data.get("authority", "")
                        row["department"] = summary_data.get("department", "")
                        row["published_date"] = summary_data.get("published_date", "")
                        row["circular_no"] = summary_data.get("circular_no", "")
                        row["stage"] = summary_data.get("stage", "")
                    except Exception as e:
                        logger.error(f"Summarizer failed for INS_ID {row.get('ins_id')}: {e}")
                        row["document_summary"] = "Summary unavailable"
                        row["violation_type"] = ""
                        row["keywords"] = []
                        row["named_entities"] = []
                        row["authority"] = ""
                        row["department"] = ""
                        row["published_date"] = ""
                        row["circular_no"] = ""
                        row["stage"] = ""
            return row, full_text

        # Use 50 workers for concurrent LLM API calls.
        # Change this limit (up or down) as per your LLM provider's rate limits (RPM/TPM).
        max_workers = min(4, len(unique_rows))
        summarized_data = [] # List of tuples (row, full_text)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(fetch_summary, r) for r in unique_rows]
            for future in as_completed(futures):
                try:
                    summarized_data.append(future.result())
                except Exception as e:
                    logger.error(f"[indexer] Error in processing row summary: {e}")

        # 3. Bulk Oracle Update
        if not IS_LOCAL and summarized_data:
            update_data = []
            for row, _ in summarized_data:
                rid = str(row.get("ins_id", ""))
                if not rid: continue
                
                kw_str = json.dumps(row["keywords"]) if isinstance(row["keywords"], (dict, list)) else row["keywords"]
                ne_str = json.dumps(row["named_entities"]) if isinstance(row["named_entities"], (dict, list)) else row["named_entities"]
                pub_date = "".join(filter(str.isdigit, str(row["published_date"])))[:8] if row.get("published_date") else None
                
                update_data.append((
                    row["document_summary"], row["violation_type"], kw_str, ne_str, 
                    row["authority"], row["department"], pub_date, 
                    row["circular_no"], row["stage"], rid
                ))
                
            if update_data:
                try:
                    from db.oracle_connection import OracleConnection
                    conn = OracleConnection.get_connection()
                    cursor = conn.cursor()
                    cursor.executemany(
                        """
                        UPDATE INSPECTION_CASES_RAW
                        SET DOCUMENT_SUMMARY = :1, VIOLATION_TYPE = :2, KEYWORDS = :3,
                            NAMED_ENTITIES = :4, AUTHORITY = :5, DEPARTMENT = :6,
                            PUBLISHED_DATE = TO_DATE(:7, 'YYYYMMDD'), CIRCULAR_NO = :8, STAGE = :9
                        WHERE INS_ID = :10
                        """,
                        update_data
                    )
                    conn.commit()
                    cursor.close()
                    conn.close()
                    logger.info(f"[indexer] Bulk updated {len(update_data)} rows in Oracle.")
                except Exception as e:
                    logger.error(f"[indexer] Failed bulk Oracle update: {e}")

        # 4. Batch Text Splitting & Embedding
        all_chunks = []
        chunk_metadata = [] # Tracks (row, chunk_text, map_id, chunk_index)

        for row, full_text in summarized_data:
            map_id = row.get("ick_map_id", "")
            chunks = self.splitter.split_text(full_text)
            if not chunks:
                chunks = [full_text]
            for i, chunk_text in enumerate(chunks):
                all_chunks.append(chunk_text)
                chunk_metadata.append((row, chunk_text, map_id, i))

        if not all_chunks:
            return 0, 0

        # Encode all chunks in one batch call
        embeddings = self.model.encode(
            all_chunks,
            batch_size=self.settings.embedding_batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).tolist()

        # 5. Bulk Qdrant & Elasticsearch Inserts
        qdrant_points = []
        es_actions = []

        for embedding, (row, chunk_text, map_id, chunk_idx) in zip(embeddings, chunk_metadata):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{map_id}::{chunk_idx}"))
            payload = _build_payload(row, chunk_text)
            
            qdrant_points.append(
                self.PointStruct(id=point_id, vector=embedding, payload=payload)
            )
            
            es_actions.append({
                "_index": ELASTICSEARCH_INDEX_NAME,
                "_id": point_id,
                "_source": {
                    **payload,
                    "embedding": embedding,
                }
            })

        # Bulk insert to Qdrant
        if qdrant_points:
            try:
                self.qdrant.upsert(
                    collection_name=QDRANT_COLLECTION_NAME,
                    points=qdrant_points,
                )
            except Exception as e:
                logger.error(f"[indexer] Qdrant upsert failed: {e}")

        # Bulk insert to Elasticsearch
        if es_actions:
            try:
                bulk(self.es, es_actions, refresh=False)
            except Exception as e:
                logger.error(f"[indexer] ES bulk index failed: {e}")

        total_qp = len(qdrant_points)
        total_ed = len(es_actions)
        
        return total_qp, total_ed

             

    # ── Public run methods ────────────────────────────────────────────
    def run_full_reindex(self, limit: int = None, batch_size: int = 200) -> None:
        """Streams through Oracle in pages of `batch_size` rows (keyset
        pagination on ICK_MAP_ID), indexing each page as it arrives, rather
        than fetchall()-ing the entire ~85L-row active dataset into memory
        and holding one Oracle cursor open for the whole run."""
        logger.info("[indexer] ── FULL REINDEX (batch_size=%d) ──", batch_size)

        log_id = None
        try:
            if hasattr(self.oracle, "log_indexing_start"):
                log_id = self.oracle.log_indexing_start("FULL", "2000-01-01 00:00:00")
        except Exception as e:
            logger.warning("[indexer] Failed to log start to Oracle: %s", e)

        try:
            self._ensure_qdrant_collection(wipe=True)
            self._ensure_es_index(wipe=True)

            after_id = 0
            total_rows = 0
            total_skipped = 0
            total_qp = 0
            total_ed = 0
            max_dt = "2000-01-01 00:00:00"

            while True:
                page = self.oracle.fetch_all_cases_page(after_map_id=after_id, batch_size=batch_size)
                if not page:
                    break

                # Defensive filter — the SQL itself already restricts to
                # INS_IS_DEL=0 (all compliance statuses are indexed), but
                # keep this here too in case that changes upstream.
                active = [r for r in page if is_indexable_row(r)]
                total_skipped += len(page) - len(active)

                if limit and total_rows + len(active) > limit:
                    active = active[: max(0, limit - total_rows)]

                if active:
                    qp, ed = self._index_rows(active)
                    total_qp += qp
                    total_ed += ed
                    total_rows += len(active)

                for r in page:
                    dt = max(str(r.get("ick_updt_dt") or ""), str(r.get("ick_crtd_dt") or ""))
                    if dt > max_dt:
                        max_dt = dt
                    try:
                        after_id = max(after_id, int(r.get("ick_map_id") or 0))
                    except (TypeError, ValueError):
                        pass

                logger.info(
                    "[indexer] Full reindex progress: %d rows indexed so far (last ick_map_id=%d)",
                    total_rows, after_id,
                )

                if limit and total_rows >= limit:
                    break

            if total_skipped:
                logger.info("[indexer] Skipped %d row(s) not indexable (deleted)", total_skipped)
            logger.info("[indexer] Full reindex complete — %d rows, %d Qdrant points, %d ES docs", total_rows, total_qp, total_ed)

            _save_state({"last_updt_dt": max_dt, "last_run": datetime.utcnow().isoformat()})
            logger.info("[indexer] Watermark saved: last_updt_dt=%s", max_dt)

            if log_id is not None and hasattr(self.oracle, "log_indexing_end"):
                try:
                    self.oracle.log_indexing_end(log_id, "COMPLETED", total_rows, total_qp, total_ed, None, max_dt)
                except Exception as e:
                    logger.warning("[indexer] Failed to log end to Oracle: %s", e)

        except Exception as e:
            if log_id is not None and hasattr(self.oracle, "log_indexing_end"):
                try:
                    self.oracle.log_indexing_end(log_id, "FAILED", 0, 0, 0, str(e), "2000-01-01 00:00:00")
                except Exception:
                    pass
            raise

    def run_incremental(self, since_date: Optional[str] = None, batch_size: int = 5000) -> None:
        """Fetch rows where ICK_UPDT_DT or ICK_CRTD_DT > watermark, paging
        through in batches of `batch_size` (keyset pagination on
        ICK_MAP_ID) rather than one unbounded fetch — a stale watermark
        (e.g. the job missed a few days) can otherwise return a very large
        result set at ~85L-row scale.

        Each page is split on is_indexable_row(), which checks only
        INS_IS_DEL:
          - INS_IS_DEL != 0  → deleted / pending delete
        Deleted rows are removed from Qdrant + ES. All non-deleted rows are
        active regardless of ICK_CMP_STAT — compliance status is stored as a
        payload field and can be filtered at query time.
        Deletes are batched (MatchAny/terms), not one call per id.

        The watermark is only advanced after every page has been processed
        successfully — both delete and insert here are idempotent
        (delete-then-insert), so if the run dies partway through, the next
        run simply reprocesses the same window from scratch. That's
        preferable to advancing the watermark early and silently skipping
        rows that were never actually indexed."""
        state = _load_state()
        watermark = since_date if since_date is not None else state.get("last_updt_dt", "2000-01-01 00:00:00")
        logger.info("[indexer] ── INCREMENTAL (since date=%s, batch_size=%d) ──", watermark, batch_size)

        log_id = None
        try:
            if hasattr(self.oracle, "log_indexing_start"):
                log_id = self.oracle.log_indexing_start("INCREMENTAL", watermark)
        except Exception as e:
            logger.warning("[indexer] Failed to log start to Oracle: %s", e)

        try:
            self._ensure_qdrant_collection(wipe=False)
            self._ensure_es_index(wipe=False)

            after_id = 0
            total_rows = 0
            total_removed = 0
            total_qp = 0
            total_ed = 0
            max_dt = watermark

            while True:
                page = self.oracle.fetch_updated_cases_page(
                    since_date=watermark, after_map_id=after_id, batch_size=batch_size
                )
                if not page:
                    break

                active_rows = [r for r in page if is_indexable_row(r)]
                removed_rows = [r for r in page if not is_indexable_row(r)]

                removed_map_ids = [str(r.get("ick_map_id", "")) for r in removed_rows]
                active_map_ids = [str(r.get("ick_map_id", "")) for r in active_rows]

                # Wipe old entries for BOTH groups: removed rows (deleted)
                # are gone for good, active rows get their stale chunks
                # cleared before the fresh content is inserted (delete-then-insert).
                self._delete_by_map_ids(removed_map_ids + active_map_ids)

                if active_rows:
                    qp, ed = self._index_rows(active_rows)
                    total_qp += qp
                    total_ed += ed

                total_rows += len(page)
                total_removed += len(removed_map_ids)

                for r in page:
                    dt = max(str(r.get("ick_updt_dt") or ""), str(r.get("ick_crtd_dt") or ""))
                    if dt > max_dt:
                        max_dt = dt
                    try:
                        after_id = max(after_id, int(r.get("ick_map_id") or 0))
                    except (TypeError, ValueError):
                        pass

                logger.info(
                    "[indexer] Incremental progress: %d rows processed so far (last ick_map_id=%d)",
                    total_rows, after_id,
                )

            if total_rows == 0:
                logger.info("[indexer] No new rows since date=%s", watermark)
                if log_id is not None and hasattr(self.oracle, "log_indexing_end"):
                    try:
                        self.oracle.log_indexing_end(log_id, "COMPLETED", 0, 0, 0, None, watermark)
                    except Exception as e:
                        logger.warning("[indexer] Failed to log end to Oracle: %s", e)
                return

            logger.info(
                "[indexer] Incremental complete — %d rows processed, %d removed, %d Qdrant points, %d ES docs",
                total_rows, total_removed, total_qp, total_ed,
            )

            _save_state({"last_updt_dt": max_dt, "last_run": datetime.utcnow().isoformat()})
            logger.info("[indexer] Watermark updated: last_updt_dt=%s", max_dt)

            if log_id is not None and hasattr(self.oracle, "log_indexing_end"):
                try:
                    self.oracle.log_indexing_end(log_id, "COMPLETED", total_rows, total_qp, total_ed, None, max_dt)
                except Exception as e:
                    logger.warning("[indexer] Failed to log end to Oracle: %s", e)

        except Exception as e:
            if log_id is not None and hasattr(self.oracle, "log_indexing_end"):
                try:
                    self.oracle.log_indexing_end(log_id, "FAILED", 0, 0, 0, str(e), watermark)
                except Exception:
                    pass
            raise


# ── CLI entry point ──────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Inspection case indexer (custom with hardcoded names)")
    parser.add_argument("--full", action="store_true", help="Full reindex (wipes both stores)")
    parser.add_argument("--since", type=str, default=None, help="Incremental reindex since date")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of items to process")
    parser.add_argument("--batch-size", type=int, default=2000, help="Oracle fetch page size (default 2000)")
    args = parser.parse_args()

    indexer = UnifiedIndexer()
    if args.full:
        indexer.run_full_reindex(limit=args.limit, batch_size=args.batch_size)
    else:
        indexer.run_incremental(since_date=args.since, batch_size=args.batch_size)