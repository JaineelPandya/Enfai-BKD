"""
app/ingestion/services/nse_ingestion_service.py

Refactored to separate crawl / metadata-staging from document processing.

New pipeline:
  1. Crawler (RegTechNSECrawler by default, or NSECrawler via --crawler=direct)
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
  The old NSECrawler (direct NSE API) is still available via
  `--crawler=direct` in run_nse_crawler.py.  The constructor accepts an
  optional `crawler` argument so the service is easily unit-testable.
"""
from datetime import datetime
from pathlib import Path

from ingestion.crawlers.regtech_nse_crawler import RegTechNSECrawler
from ingestion.crawlers.nse_crawler import NSECrawler
from repositories.ingestion_tracker_repository import IngestionTrackerRepository
from repositories.nse_metadata_repository import NseMetadataRepository
from repositories.circular_repository import CircularRepository
from ingestion.services.crawl_history import save_crawl_history
from ingestion.services.download_service import DownloadService
from ingestion.services.document_processor import DocumentProcessor
from ingestion.extractors.zip_extractor import ZipExtractor
from utils.logger import get_logger
from config.settings import settings

logger = get_logger(__name__)

_SOURCE = "NSE"


def _make_crawler(crawler_type: str):
    """Instantiate the right crawler based on the type string."""
    if crawler_type == "direct":
        logger.info("NSEIngestionService: using direct NSECrawler")
        return NSECrawler()
    logger.info("NSEIngestionService: using RegTechNSECrawler (RegSignal API)")
    return RegTechNSECrawler()


class NSEIngestionService:
    """
    Orchestrator for NSE circular ingestion.

    Constructor parameters
    ----------------------
    crawler : BaseCrawler | None
        Override the crawler.  None → chosen by settings.nse_crawler_type.
    metadata_repo : NseMetadataRepository type | None
        Override the metadata repository class (mainly for testing).
    """

    def __init__(self, crawler=None, metadata_repo=None):
        self.crawler = crawler or _make_crawler(settings.nse_crawler_type)
        self.metadata_repo = metadata_repo or NseMetadataRepository
        self.download_service = DownloadService()
        self.document_processor = DocumentProcessor()

    # ── Public entry points ───────────────────────────────────────────────

    def load_historical_data(self, from_date: str = None, limit: int = None) -> int:
        """Full historical crawl: from_date (or settings default) → today."""
        from_date = from_date or settings.nse_historical_from_date
        to_date = datetime.now().strftime("%d-%m-%Y")
        logger.info(f"NSE HISTORICAL LOAD  from={from_date}  to={to_date}")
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
        logger.info(f"NSE INCREMENTAL LOAD  from={from_date}  to={to_date}")
        return self._run(from_date, to_date, limit=limit)

    # ── Internal pipeline ─────────────────────────────────────────────────

    def _run(self, from_date: str, to_date: str, limit: int = None) -> int:
        """
        1. Crawl → upsert metadata rows.
        2. Load pending rows → process each.
        3. Update watermark.
        """
        # ── Phase 1: crawl & stage metadata ──────────────────────────────
        crawled = self.crawler.fetch_metadata(from_date, to_date)
        records = crawled[:limit] if limit else crawled
        save_crawl_history(
            _SOURCE, from_date, to_date, crawled,
            Path(settings.download_dir) / "nse", selected_count=len(records),
        )
        logger.info(f"NSE crawler returned {len(records)} canonical records")

        upsert_ok = upsert_err = 0
        for rec in records:
            try:
                self.metadata_repo.upsert(rec)
                upsert_ok += 1
            except Exception as exc:
                logger.error(
                    f"NSE metadata upsert failed for "
                    f"{rec.get('circular_id')!r}: {exc}"
                )
                upsert_err += 1

        logger.info(
            f"NSE metadata upsert — ok={upsert_ok}, errors={upsert_err}"
        )

        # ── Phase 2: process pending metadata rows ────────────────────────
        # Pass the limit to _process_pending to respect the --limit parameter
        count = self._process_pending(limit=limit)

        # ── Phase 3: update watermark ─────────────────────────────────────
        try:
            IngestionTrackerRepository.update_last_run_date(_SOURCE, datetime.now())
            logger.info("NSE tracker updated")
        except Exception as exc:
            logger.error(f"NSE tracker update failed: {exc}")

        logger.info(f"NSE total documents processed: {count}")
        return count

    def _process_pending(self, limit: int = None) -> int:
        """
        Load NEW/PENDING rows from NSE_CIRCULAR_METADATA and run the
        full document pipeline on each.

        Deduplication (level 2):
          - If document_url already exists in CIRCULAR_MASTER → mark_skipped
            (the metadata-level upsert already handles re-queueing when the
             hash changes, so this skip is only for truly identical documents)
        """
        # Get all pending records first, then apply limit to processing
        pending = self.metadata_repo.get_pending(limit=None)
        # Apply limit to the processing loop
        pending_to_process = pending[:limit] if limit is not None else pending
        logger.info(f"NSE pending metadata rows to process: {len(pending_to_process)}")

        count = 0
        for meta in pending_to_process:
            circular_id = meta.get("circular_id") or ""
            document_url = meta.get("document_url") or ""
            file_type = (meta.get("file_type") or "").lower()

            if file_type not in ("pdf", "zip"):
                logger.info(
                    f"NSE: skipping non-pdf/zip {circular_id!r} (type={file_type!r})"
                )
                self.metadata_repo.mark_skipped(circular_id)
                continue

            # Level-2 dedup: already in CIRCULAR_MASTER?
            if CircularRepository.exists(document_url):
                logger.info(f"NSE: already in CIRCULAR_MASTER, skipping {document_url!r}")
                self.metadata_repo.mark_skipped(circular_id)
                continue

            try:
                file_path = self.download_service.download_document(
                    source_name="nse", document_url=document_url
                )
                logger.info(f"NSE downloaded: {file_path}")

                if file_path.lower().endswith(".zip"):
                    logger.info("NSE: ZIP detected, extracting")
                    extracted = ZipExtractor.extract(file_path)
                    logger.info(f"NSE: extracted {len(extracted)} file(s)")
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
                                f"NSE extracted file error ({extracted_file}): {exc}"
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
                    logger.info(f"NSE: processed {count} documents so far")

            except Exception as exc:
                logger.error(f"NSE pipeline error for {document_url!r}: {exc}")
                # Leave STATUS as NEW so the next run will retry

        logger.info(f"NSE _process_pending done: {count} documents processed")
        return count
