"""
app/ingestion/services/sat_ingestion_service.py

Orchestrator for SAT case orders ingestion.
Follows the same pattern as SEBI/BSE/NSE services with a two-phase pipeline:
crawl → process (download → extract → index → persist).
"""

from datetime import datetime

from config.regulations_settings import (
    ELASTICSEARCH_INDEX_SAT,
    QDRANT_COLLECTION_SAT,
)
from config.settings import settings
from ingestion.crawlers.sat_crawler import SATCrawler
from ingestion.services.download_service import DownloadService
from ingestion.services.regulations_document_processor import RegulationsDocumentProcessor
from repositories.circular_repository import CircularRepository
from repositories.ingestion_tracker_repository import IngestionTrackerRepository
from repositories.sat_metadata_repository import SATMetadataRepository
from services.infra.elasticsearch_service import ElasticsearchService
from services.infra.qdrant_service import QdrantService
from services.infra.sebi_embedding_service import SebiEmbeddingService
from utils.logger import get_logger

logger = get_logger(__name__)

_SOURCE = "SAT"

class SATIngestionService:
    """
    Orchestrator for SAT case orders ingestion.

    Pipeline per case order:
    SATCrawler → SATMetadataRepository.upsert()
                  → _process_pending()
                    → FileDownloader → downloads/sat/{filename}
                    → ExtractionService → text content
                    → DocumentSummarizer → summary / keywords
                    → ElasticsearchService → sat_cases index
                    → QdrantService → sat_cases collection
                    → CircularRepository.save() → CIRCULAR_MASTER
                    → SATMetadataRepository.mark_processed()
    """

    def __init__(self, crawler=None, metadata_repo=None):
        self.crawler = crawler or SATCrawler()
        self.metadata_repo = metadata_repo or SATMetadataRepository
        self.download_service = DownloadService()

        # Initialize document processor with SAT-specific services
        embedding = SebiEmbeddingService()  # bge-m3, 1024-dim
        qdrant = QdrantService(
            collection_name=QDRANT_COLLECTION_SAT, vector_size=embedding.dimension
        )
        try:
            qdrant.create_collection()
        except Exception as exc:
            logger.warning(f"Could not create Qdrant collection {QDRANT_COLLECTION_SAT}: {exc}")
        elastic = ElasticsearchService(index_name=ELASTICSEARCH_INDEX_SAT)
        try:
            elastic.create_index()
        except Exception as exc:
            logger.warning(f"Could not create ES index {ELASTICSEARCH_INDEX_SAT}: {exc}")

        self.document_processor = RegulationsDocumentProcessor(elastic, qdrant, embedding)

    # ── Public entry points ───────────────────────────────────────────────

    def load_historical_data(self, from_date: str = None, limit: int = None) -> int:
        """Full historical crawl: from_date (or settings default) → today."""
        from_date = from_date or settings.sat_historical_from_date
        to_date = datetime.now().strftime("%d-%m-%Y")
        logger.info(f"SAT HISTORICAL LOAD  from={from_date}  to={to_date}")
        return self._run(from_date, to_date, limit=limit)

    def load_incremental_data(self, limit: int = None) -> int:
        """Incremental crawl: from the last recorded SAT watermark → today."""
        last_run_date = IngestionTrackerRepository.get_last_run_date("SAT")
        from_date = (
            last_run_date.strftime("%d-%m-%Y")
            if last_run_date
            else settings.sat_historical_from_date
        )
        to_date = datetime.now().strftime("%d-%m-%Y")
        logger.info(f"SAT INCREMENTAL LOAD  from={from_date}  to={to_date}")
        return self._run(from_date, to_date, limit=limit)

    # ── Internal pipeline ─────────────────────────────────────────────────

    def _run(self, from_date: str, to_date: str, limit: int = None) -> int:
        """Crawl → upsert metadata → process pending → update watermark."""
        # Phase 1: crawl & stage metadata
        records = self.crawler.fetch_metadata(from_date, to_date)
        if limit:
            records = records[:limit]
        logger.info(f"SAT crawler returned {len(records)} canonical records")

        # Phase 2: upsert metadata
        upsert_ok = upsert_err = 0
        for rec in records:
            try:
                self.metadata_repo.upsert(rec)
                upsert_ok += 1
            except Exception as exc:
                logger.error(f"SAT metadata upsert failed for {rec.get('circular_id')!r}: {exc}")
                upsert_err += 1

        logger.info(f"SAT metadata upsert — ok={upsert_ok}, errors={upsert_err}")

        # Phase 3: process pending
        count = self._process_pending(limit=limit)

        # Phase 4: update watermark
        try:
            IngestionTrackerRepository.update_last_run_date("SAT", datetime.now())
            logger.info("SAT tracker updated")
        except Exception as exc:
            logger.error(f"SAT tracker update failed: {exc}")

        logger.info(f"SAT total documents processed: {count}")
        return count

    def _process_pending(self, limit: int = None) -> int:
        """Process pending SAT metadata records."""
        pending = self.metadata_repo.get_pending(limit=limit)
        logger.info(f"SAT pending metadata rows to process: {len(pending)}")

        count = 0
        for meta in pending:
            circular_id = meta.get("circular_id") or ""
            document_url = meta.get("document_url") or ""
            file_type = (meta.get("file_type") or "").lower()

            if file_type not in ("pdf", "html"):
                logger.info(f"SAT: skipping unsupported type {circular_id!r} (type={file_type!r})")
                self.metadata_repo.mark_skipped(circular_id)
                continue

            # Level-2 dedup: already in CIRCULAR_MASTER?
            if CircularRepository.exists(document_url):
                logger.info(f"SAT: already in CIRCULAR_MASTER, skipping {document_url!r}")
                self.metadata_repo.mark_skipped(circular_id)
                continue

            try:
                file_path = self.download_service.download_document(
                    source_name="sat", document_url=document_url
                )
                logger.info(f"SAT downloaded: {file_path}")

                self.document_processor.process_from_metadata(
                    metadata=meta,
                    file_path=file_path,
                    source_name=_SOURCE,
                    document_url=document_url,
                )

                self.metadata_repo.mark_processed(circular_id)
                count += 1

            except Exception as exc:
                logger.error(f"SAT pipeline error for {document_url!r}: {exc}")

        logger.info(f"SAT _process_pending done: {count} documents processed")
        return count