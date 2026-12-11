"""
app/ingestion/services/nse_regulations_ingestion_service.py

Refactored to separate crawl / metadata-staging from document processing.

New pipeline:
  1. Crawler (RegTechNSERegulationsCrawler by default, or NSERegulationsCrawler via --crawler=direct)
     fetches listing metadata and normalises it into canonical dicts.
  2. NseMetadataRepository.upsert() stages each record in NSE_CIRCULAR_METADATA.
     The MERGE-based upsert only resets STATUS='NEW' when METADATA_HASH changes,
     so already-processed rows are never re-queued unless the upstream changes.
  3. _process_pending() loads STATUS IN ('NEW','PENDING') rows from the metadata
     table and runs the full document pipeline (download → extract → summarise
     → index ES/Qdrant → save CIRCULAR_MASTER → mark_processed).

First load vs incremental
  load_historical_data(from_date)  → crawls from settings.nse_historical_from_date
  load_incremental_data()          → crawls from the INGESTION_TRACKER watermark

Backward compatibility
  The old NSERegulationsCrawler (direct NSE API) is still available via
  `--crawler=direct` in run_nse_regulations_crawler.py.  The constructor accepts an
  optional `crawler` argument so the service is easily unit-testable.
"""
from datetime import datetime

from ingestion.crawlers.regtech_nse_regulations_crawler import RegTechNSERegulationsCrawler
from ingestion.crawlers.nse_crawler import NSECrawler
from repositories.ingestion_tracker_repository import IngestionTrackerRepository
from repositories.nse_regulations_metadata_repository import NseRegulationsMetadataRepository
from repositories.nse_metadata_repository import NseMetadataRepository
from repositories.circular_repository import CircularRepository
from ingestion.services.download_service import DownloadService
from ingestion.services.document_processor import DocumentProcessor
from ingestion.extractors.zip_extractor import ZipExtractor
from utils.logger import get_logger
from config.settings import settings
from db.oracle_connection import OracleConnection

logger = get_logger(__name__)

_SOURCE = "NSE_REGULATIONS"

def _make_crawler(crawler_type: str):
    """Instantiate the right crawler based on the type string."""
    if crawler_type == "direct":
        logger.info("NSERegulationsIngestionService: using direct NSECrawler")
        return NSECrawler()
    logger.info("NSERegulationsIngestionService: using RegTechNSERegulationsCrawler (RegSignal API)")
    return RegTechNSERegulationsCrawler()

class NSERegulationsIngestionService:
    """
    Orchestrator for NSE regulations documents ingestion.

    Constructor parameters
    ----------------------
    crawler : BaseCrawler | None
        Override the crawler.  None → chosen by settings.nse_crawler_type.
    metadata_repo : NseMetadataRepository type | None
        Override the metadata repository class (mainly for testing).
    """

    def __init__(self, crawler=None, metadata_repo=None):
        self.crawler = crawler or _make_crawler(settings.nse_crawler_type)
        # Use the dedicated NSE regulations metadata repository for isolation
        self.metadata_repo = metadata_repo or NseRegulationsMetadataRepository
        self.download_service = DownloadService()
        self.document_processor = DocumentProcessor()

    # ── Public entry points ───────────────────────────────────────────────

    def load_historical_data(self, from_date: str = None, limit: int = None) -> int:
        """Full historical crawl: from_date (or settings default) → today."""
        from_date = from_date or settings.nse_historical_from_date
        to_date = datetime.now().strftime("%d-%m-%Y")
        logger.info(f"NSE REGULATIONS HISTORICAL LOAD  from={from_date}  to={to_date}")
        return self._run(from_date, to_date, limit=limit)

    def load_incremental_data(self, limit: int = None) -> int:
        """Incremental crawl: from the last recorded NSE watermark → today."""
        last_run_date = IngestionTrackerRepository.get_last_run_date(_SOURCE)
        from_date = (
            last_run_date.strftime("%d-%m-%Y")
            if last_run_date
            else settings.nse_historical_from_date
        )
        to_date = datetime.now().strftime("%d-%m-%Y")
        logger.info(f"NSE REGULATIONS INCREMENTAL LOAD  from={from_date}  to={to_date}")
        return self._run(from_date, to_date, limit=limit)

    # ── Internal pipeline ─────────────────────────────────────────────────

    def _run(self, from_date: str, to_date: str, limit: int = None) -> int:
        """
        1. Crawl → upsert metadata rows.
        2. Load pending rows → process each.
        3. Update watermark.
        """
        # ── Phase 1: crawl & stage metadata ──────────────────────────────
        records = self.crawler.fetch_metadata(from_date, to_date)
        if limit:
            records = records[:limit]
        logger.info(f"NSE regulations crawler returned {len(records)} canonical records")

        upsert_ok = upsert_err = 0
        for rec in records:
            try:
                self.metadata_repo.upsert(rec)
                upsert_ok += 1
            except Exception as exc:
                logger.error(
                    f"NSE regulations metadata upsert failed for "
                    f"{rec.get('circular_id')!r}: {exc}"
                )
                upsert_err += 1

        logger.info(
            f"NSE regulations metadata upsert — ok={upsert_ok}, errors={upsert_err}"
        )

        # ── Phase 2: process pending metadata rows ────────────────────────
        count = self._process_pending(limit=limit)

        # ── Phase 3: update watermark ─────────────────────────────────────
        try:
            IngestionTrackerRepository.update_last_run_date(_SOURCE, datetime.now())
            logger.info("NSE regulations tracker updated")
        except Exception as exc:
            logger.error(f"NSE regulations tracker update failed: {exc}")

        logger.info(f"NSE regulations total documents processed: {count}")
        return count

    def _process_pending(self, limit: int = None) -> int:
        """
        Load NEW/PENDING rows from NSE_CIRCULAR_METADATA and run the
        full document pipeline on each.

        Deduplication (level 2):
          - If document_url already exists in CIRCULAR_MASTER → mark_skipped
            (the metadata-level upsert already handles re-queueing when the
             hash changes, so this skip is only for truly identical documents)

        Retry mechanism:
          - Documents that fail to download will be marked as SKIPPED after
            MAX_RETRIES attempts to avoid infinite retries
        """
        pending = self.metadata_repo.get_pending(limit=limit)
        logger.info(f"NSE regulations pending metadata rows to process: {len(pending)}")

        count = 0
        MAX_RETRIES = 3  # Maximum number of retries before marking as skipped

        for meta in pending:
            circular_id = meta.get("circular_id") or ""
            document_url = meta.get("document_url") or ""
            file_type = (meta.get("file_type") or "").lower()

            # Check retry count from metadata (handle missing column gracefully)
            retry_count = meta.get("retry_count", 0) if meta.get("retry_count") is not None else 0

            if file_type not in ("pdf", "zip"):
                logger.info(
                    f"NSE regulations: skipping non-pdf/zip {circular_id!r} (type={file_type!r})"
                )
                self.metadata_repo.mark_skipped(circular_id)
                continue

            # Level-2 dedup: already in CIRCULAR_MASTER?
            if CircularRepository.exists(document_url):
                logger.info(f"NSE regulations: already in CIRCULAR_MASTER, skipping {document_url!r}")
                self.metadata_repo.mark_skipped(circular_id)
                continue

            # Check if we've exceeded max retries
            if retry_count >= MAX_RETRIES:
                last_error = meta.get('last_error', 'unknown') if meta.get('last_error') is not None else 'unknown'
                logger.warning(
                    f"NSE regulations: max retries ({MAX_RETRIES}) exceeded for {circular_id!r}, "
                    f"skipping permanently. Last error: {last_error}"
                )
                self.metadata_repo.mark_skipped(circular_id)
                continue

            try:
                file_path = self.download_service.download_document(
                    source_name="nse", document_url=document_url
                )
                logger.info(f"NSE regulations downloaded: {file_path}")

                if file_path.lower().endswith(".zip"):
                    logger.info("NSE regulations: ZIP detected, extracting")
                    extracted = ZipExtractor.extract(file_path)
                    logger.info(f"NSE regulations: extracted {len(extracted)} file(s)")
                    for extracted_file in extracted:
                        try:
                            self.document_processor.process_from_metadata(
                                metadata=meta,
                                file_path=extracted_file,
                                source_name=_SOURCE,
                                document_url=document_url,
                            )
                        except Exception as exc:
                            logger.error(
                                f"NSE regulations extracted file error ({extracted_file}): {exc}"
                            )
                else:
                    self.document_processor.process_from_metadata(
                        metadata=meta,
                        file_path=file_path,
                        source_name=_SOURCE,
                        document_url=document_url,
                    )

                self.metadata_repo.mark_processed(circular_id)
                count += 1

                if count % 10 == 0:
                    logger.info(f"NSE regulations: processed {count} documents so far")

            except Exception as exc:
                logger.error(f"NSE regulations pipeline error for {document_url!r}: {exc}")
                # Increment retry count and update metadata
                self._update_retry_count(circular_id, retry_count + 1, str(exc))
                # Leave STATUS as NEW so the next run will retry

        logger.info(f"NSE regulations _process_pending done: {count} documents processed")
        return count

    def _update_retry_count(self, circular_id: str, retry_count: int, error_message: str) -> None:
        """
        Update the retry count and last error for a metadata record.

        Parameters
        ----------
        circular_id : str
            The circular ID to update
        retry_count : int
            The new retry count
        error_message : str
            The error message from the last attempt
        """
        # Use the repository's method to update retry count
        self.metadata_repo.update_retry_count(circular_id, retry_count, error_message)