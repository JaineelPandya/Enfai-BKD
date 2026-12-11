"""
app/ingestion/services/regulations_document_processor.py

Mirrors DocumentProcessor.process_from_metadata()'s pipeline (extract ->
summarize -> index ES -> chunk -> embed -> index Qdrant -> save
CIRCULAR_MASTER) exactly, but takes its Qdrant/Elasticsearch/embedding
collaborators as explicit constructor arguments instead of looking them up
from DocumentProcessor's internal `_QDRANT_COLLECTIONS`/`_ES_INDICES` dicts
(which only know "NSE"/"BSE" and live in an existing, unmodified file).
This lets byelaws and SEBI each point at their own collection/index/model
without editing that shared class.
"""
from datetime import date, datetime
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from elasticsearch.helpers import streaming_bulk
from qdrant_client.models import (
    FieldCondition, Filter, HasIdCondition, IsNullCondition, MatchValue, PayloadField, UpdateStatus,
)

from repositories.circular_repository import CircularRepository
from services.infra.elasticsearch_service import ElasticsearchService
from services.infra.qdrant_service import QdrantService
from ingestion.services.extraction_service import ExtractionService
from core.document_summarizer import get_document_summarizer
from utils.chunker import Chunker
from utils.logger import get_logger

logger = get_logger(__name__)


class RegulationsDocumentProcessor:
    """Process one downloaded document into ES + Qdrant + CIRCULAR_MASTER."""

    def __init__(self, elastic: ElasticsearchService, qdrant: QdrantService, embedding_service):
        self.elastic = elastic
        self.qdrant = qdrant
        self.embedding = embedding_service
        self.extractor = ExtractionService()

    @staticmethod
    def _chunk_id(document_url: str, chunk_number: int) -> str:
        return str(uuid5(NAMESPACE_URL, f"{document_url}#chunk={chunk_number}"))

    def has_sebi_chunks(self, document_url: str, metadata_hash: str) -> bool:
        """Check that the current SEBI document exists in both stores."""
        first = self.elastic.es.options(ignore_status=404).get(
            index=self.elastic.index_name, id=self._chunk_id(document_url, 1),
        )
        manifest = first.get("_source", {})
        expected = manifest.get("ingestion_chunk_count", 0)
        if not expected or manifest.get("ingestion_metadata_hash") != metadata_hash:
            return False

        hash_field = "ingestion_metadata_hash"
        hash_filter = (
            FieldCondition(key=hash_field, match=MatchValue(value=metadata_hash))
            if metadata_hash is not None else IsNullCondition(is_null=PayloadField(key=hash_field))
        )
        for start in range(1, expected + 1, 500):
            stop = min(start + 500, expected + 1)
            ids = [self._chunk_id(document_url, number) for number in range(start, stop)]
            response = self.elastic.es.mget(
                index=self.elastic.index_name, ids=ids, source_includes=[hash_field],
            )
            if any("error" in doc for doc in response["docs"]):
                raise RuntimeError("Elasticsearch could not verify existing SEBI chunks")
            matching_docs = sum(
                doc.get("found", False) and doc.get("_source", {}).get(hash_field) == metadata_hash
                for doc in response["docs"]
            )
            if matching_docs != len(ids):
                return False
            points = self.qdrant.client.count(
                collection_name=self.qdrant.collection_name,
                count_filter=Filter(must=[HasIdCondition(has_id=ids), hash_filter]),
                exact=True,
            )
            if points.count != len(ids):
                return False
        return True

    def process_from_metadata(
        self, metadata: dict, file_path: str, source_name: str, document_url: str = None,
        *, counts: dict | None = None,
    ) -> None:
        effective_url = document_url or metadata.get("document_url") or ""
        strict = counts is not None

        logger.info(f"[{source_name}] Processing (from metadata): {file_path}")

        content = self.extractor.extract(file_path)
        if not content or not content.strip():
            if strict:
                raise ValueError(f"No content extracted from {file_path}")
            logger.warning(f"[{source_name}] No content extracted from {file_path}")
            return

        logger.info(f"[{source_name}] Content length: {len(content)}")

        summarizer = get_document_summarizer()
        summary_data = summarizer.summarize_and_extract(content)
        document_summary = summary_data.get("summary", "")

        title = metadata.get("title") or ""
        department = metadata.get("department") or summary_data.get("department", "")
        category = metadata.get("category") or ""
        circular_no = metadata.get("circular_no", metadata.get("circular_id")) or ""
        circular_fields = {"circular_no": circular_no}
        if metadata.get("circular_no_norm"):
            circular_fields["circular_no_norm"] = metadata["circular_no_norm"]
        # BUG FIX: metadata comes from *MetadataRepository.get_pending(), which
        # reads ISSUE_DATE back from Oracle as a Python datetime/date object
        # (not the original string) — oracledb always returns DATE columns
        # that way. Sending that object straight into the ES doc gets
        # JSON-serialized to an ISO datetime string ("2026-06-03T00:00:00"),
        # which doesn't match the index's date format (dd-MM-yyyy||yyyy-MM-dd)
        # and raises a 400 document_parsing_exception on every index_document
        # call. Convert explicitly instead of relying on truthiness.
        issue_date_value = metadata.get("issue_date")
        if isinstance(issue_date_value, (datetime, date)):
            published_date = issue_date_value.strftime("%Y-%m-%d")
        else:
            published_date = issue_date_value or ""
        file_type = Path(file_path).suffix or metadata.get("file_type") or ""

        # ── Elasticsearch ────────────────────────────────────────────────────
        # BUG FIX: the ES index's mapping declares published_date as a `date`
        # field — byelaws documents have no per-document issue date, and
        # sending "" (rather than omitting/nulling the field) makes ES try
        # and fail to parse an empty string as a date (400
        # document_parsing_exception). None is accepted (means "no value").
        es_doc = {
            "title": title,
            "content": content,
            "document_summary": document_summary,
            "violation_type": summary_data.get("violation_type", ""),
            "keywords": summary_data.get("keywords", ""),
            "named_entities": summary_data.get("named_entities", ""),
            "authority": source_name,
            "department": department,
            "category": category,
            **circular_fields,
            "file_type": file_type,
            "published_date": published_date or None,
            "document_url": effective_url,
            "file_name": Path(file_path).name,
        }
        es_id = None
        if not strict:
            es_id = self.elastic.index_document(es_doc)
            logger.info(f"[{source_name}] ES ID: {es_id}")

        # ── Chunking ─────────────────────────────────────────────────────────
        chunker = Chunker()
        chunk_meta = {
            "title": title,
            "department": department,
            "category": category,
            "circular_no": circular_no,
            "published_date": published_date,
            "document_url": effective_url,
            "file_name": Path(file_path).name,
            "file_type": file_type,
            "source_name": source_name,
            "document_summary": document_summary,
        }
        chunks = chunker.chunk_document(text=content, metadata=chunk_meta)
        if strict:
            chunks = [chunk for chunk in chunks if chunk["content"].strip()]
            if not chunks:
                raise ValueError(f"No indexable chunks for {effective_url}")
            counts["expected_chunks"] = len(chunks)
            for number, chunk in enumerate(chunks, start=1):
                chunk.update(
                    chunk_number=number,
                    chunk_id=self._chunk_id(effective_url, number),
                    ingestion_metadata_hash=metadata.get("metadata_hash"),
                )
        logger.info(f"[{source_name}] Total chunks: {len(chunks)}")

        # ── Qdrant ───────────────────────────────────────────────────────────
        for idx, chunk in enumerate(chunks):
            try:
                chunk.update(circular_fields)
                vector = self.embedding.generate_embedding(chunk["content"])
                if not vector:
                    if strict:
                        raise ValueError("Embedding service returned an empty vector")
                    continue
                qdrant_id = chunk["chunk_id"] if strict else abs(hash(effective_url + file_path + str(idx)))
                result = self.qdrant.insert_document(doc_id=qdrant_id, vector=vector, payload=chunk)
                if strict:
                    if result.status != UpdateStatus.COMPLETED:
                        raise RuntimeError(f"Qdrant write status was {result.status}")
                    counts["qdrant_chunks"] += 1
            except Exception as exc:
                if strict:
                    raise RuntimeError(f"Qdrant or embedding failed at chunk {idx + 1}/{len(chunks)}") from exc
                logger.error(f"[{source_name}] Chunk error: {exc}")

        if strict:
            es_id = chunks[0]["chunk_id"]
            actions = (
                {
                    "_index": self.elastic.index_name,
                    "_id": chunk["chunk_id"],
                    "_source": {
                        **es_doc, **chunk,
                        "published_date": published_date or None,
                        "ingestion_chunk_count": len(chunks),
                    },
                }
                for chunk in chunks
            )
            for ok, item in streaming_bulk(
                self.elastic.es, actions, refresh="wait_for", raise_on_error=False,
            ):
                if ok:
                    counts["elasticsearch_chunks"] += 1
                else:
                    failure = item["index"]
                    logger.error(
                        "SEBI Elasticsearch chunk failed url=%s id=%s status=%s error=%s",
                        effective_url, failure.get("_id"), failure.get("status"), failure.get("error"),
                    )
            if counts["elasticsearch_chunks"] != len(chunks):
                raise RuntimeError(f"Elasticsearch indexed {counts['elasticsearch_chunks']}/{len(chunks)} chunks")

        # ── Oracle CIRCULAR_MASTER ───────────────────────────────────────────
        try:
            if strict and CircularRepository.exists(effective_url):
                CircularRepository.update_index_ids(effective_url, es_id, "MULTI_CHUNK")
                logger.info("[%s] Oracle index references updated: %s", source_name, effective_url)
                return
            CircularRepository.save({
                "source_name": source_name,
                "title": title,
                "document_url": effective_url,
                "file_type": file_type,
                "published_date": published_date,
                "content": content,
                "department": department,
                "category": category,
                "circular_no": circular_no,
                "file_name": Path(file_path).name,
                "file_size": Path(file_path).stat().st_size,
                "object_path": None,
                "es_document_id": es_id,
                "qdrant_point_id": "MULTI_CHUNK",
                "document_summary": document_summary,
                "violation_type": summary_data.get("violation_type", ""),
                "keywords": summary_data.get("keywords", ""),
                "named_entities": summary_data.get("named_entities", ""),
                "authority": source_name,
            })
            logger.info(f"[{source_name}] Oracle inserted: {circular_no} | {effective_url}")
        except Exception as exc:
            if strict:
                raise RuntimeError(f"Oracle CIRCULAR_MASTER write failed for {effective_url}") from exc
            logger.error(f"[{source_name}] Oracle insert error: {exc}")
