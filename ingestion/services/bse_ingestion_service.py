"""
app/ingestion/services/bse_ingestion_service.py

Refactored to use the two-phase crawl → process pipeline that mirrors
NSEIngestionService.

New pipeline:
  1. RegTechBSECrawler (or BSECrawler via --crawler=direct) fetches listing
     metadata and normalises it into canonical dicts.
  2. BseMetadataRepository.upsert() stages each record in BSE_CIRCULAR_METADATA.
     MERGE-based upsert only resets STATUS='NEW' when METADATA_HASH changes.
  3. _process_pending() loads STATUS IN ('NEW','PENDING') rows and runs the
     full document pipeline for each:
       download → extract → summarise → index ES/Qdrant → save CIRCULAR_MASTER
       → mark_processed / mark_skipped in metadata table.

The original BSECrawler (direct BSE API) is preserved and injectable via
the `crawler` constructor argument or the --crawler=direct CLI flag.
"""
from datetime import datetime, timedelta
from pathlib import Path

from ingestion.crawlers.regtech_bse_crawler import RegTechBSECrawler
from ingestion.crawlers.bse_crawler import BSECrawler
from repositories.bse_metadata_repository import BseMetadataRepository
from repositories.circular_repository import CircularRepository
from repositories.ingestion_tracker_repository import IngestionTrackerRepository
from ingestion.services.crawl_history import save_crawl_history
from ingestion.services.download_service import DownloadService
from ingestion.services.document_processor import DocumentProcessor
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

_SOURCE = "BSE"


def _make_crawler(crawler_type: str):
    """Instantiate the right crawler based on the type string."""
    if crawler_type == "direct":
        logger.info("BSEIngestionService: using direct BSECrawler")
        return BSECrawler()
    logger.info("BSEIngestionService: using RegTechBSECrawler (RegSignal API)")
    return RegTechBSECrawler()


class BSEIngestionService:
    """
    Orchestrator for BSE circular ingestion.

    Pipeline per circular:
    ─────────────────────────────────────────────────────────────────────
    RegTechBSECrawler → BSE_CIRCULAR_METADATA (upsert)
                      → _process_pending()
                        → FileDownloader → downloads/bse/{filename}
                        → ExtractionService → text content
                        → DocumentSummarizer → summary / keywords
                        → ElasticsearchService → bse_circulars index
                        → QdrantService → bse_circulars collection
                        → CircularRepository.save() → CIRCULAR_MASTER
                        → BseMetadataRepository.mark_processed()
    ─────────────────────────────────────────────────────────────────────

    Constructor parameters
    ----------------------
    crawler : BaseCrawler | None
        Override the crawler.  None → chosen by settings.bse_crawler_type.
    metadata_repo : BseMetadataRepository type | None
        Override the metadata repository class (mainly for testing).
    """

    def __init__(self, crawler=None, metadata_repo=None):
        self.crawler = crawler or _make_crawler(settings.bse_crawler_type)
        self.metadata_repo = metadata_repo or BseMetadataRepository

        self.download_service = DownloadService()
        self.document_processor = DocumentProcessor()

    # ── Public entry points ───────────────────────────────────────────────

    def load_historical_data(self, limit: int | None = None) -> int:
        """Full historical crawl: settings.bse_historical_from_date → today."""
        to_date = datetime.now().strftime("%Y%m%d")
        logger.info(
            f"BSE HISTORICAL LOAD  from={settings.bse_historical_from_date}  to={to_date}"
        )
        return self._run(
            from_date=settings.bse_historical_from_date, to_date=to_date, limit=limit
        )

    def load_incremental_data(self, days: int = 7, limit: int | None = None) -> int:
        """
        Incremental crawl: fetches the last N days (default 7).

        A small overlap window (default 7 days) is intentional — it ensures
        late-arriving circulars from the previous run are picked up without
        re-processing them (the MERGE-based upsert handles that safely).
        """
        end_dt = datetime.now()
        start_dt = end_dt - timedelta(days=days)
        from_date = start_dt.strftime("%Y%m%d")
        to_date = end_dt.strftime("%Y%m%d")
        logger.info(
            f"BSE INCREMENTAL LOAD  last {days} days  from={from_date}  to={to_date}"
        )
        return self._run(from_date=from_date, to_date=to_date, limit=limit)

    # ── Internal pipeline ─────────────────────────────────────────────────

    def _run(self, from_date: str, to_date: str, limit: int | None = None) -> int:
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
            Path(settings.download_dir) / "bse", selected_count=len(records),
        )
        logger.info(f"BSE crawler returned {len(records)} canonical records")

        upsert_ok = upsert_err = 0
        for rec in records:
            try:
                self.metadata_repo.upsert(rec)
                upsert_ok += 1
            except Exception as exc:
                logger.error(
                    f"BSE metadata upsert failed for {rec.get('circular_id')!r}: {exc}"
                )
                upsert_err += 1

        logger.info(f"BSE metadata upsert — ok={upsert_ok}, errors={upsert_err}")

        # ── Phase 2: process pending metadata rows ────────────────────────
        count = self._process_pending(limit=limit)

        # ── Phase 3: update watermark ─────────────────────────────────────
        try:
            IngestionTrackerRepository.update_last_run_date(_SOURCE, datetime.now())
            logger.info("BSE tracker updated")
        except Exception as exc:
            logger.error(f"BSE tracker update failed: {exc}")

        logger.info(f"BSE total documents processed: {count}")
        return count

    def _process_pending(self, limit: int | None = None) -> int:
        """
        Load NEW/PENDING rows from BSE_CIRCULAR_METADATA and process each.

        Returns the number of successfully processed documents.
        """
        pending = self.metadata_repo.get_pending(limit=limit)
        logger.info(f"BSE pending metadata rows to process: {len(pending)}")

        success = skipped = errors = 0

        for meta in pending:
            circular_id = meta.get("circular_id") or ""
            document_url = meta.get("document_url") or ""
            file_type = (meta.get("file_type") or "pdf").lower()

            if not document_url:
                logger.warning(f"BSE: empty document_url for {circular_id!r}")
                self.metadata_repo.mark_skipped(circular_id)
                skipped += 1
                continue

            # Level-2 dedup: already in CIRCULAR_MASTER?
            if CircularRepository.exists(document_url):
                logger.info(
                    f"BSE: already in CIRCULAR_MASTER, skipping {document_url!r}"
                )
                self.metadata_repo.mark_skipped(circular_id)
                skipped += 1
                continue

            result = self._process_one(meta, circular_id, document_url)
            if result == "success":
                self.metadata_repo.mark_processed(circular_id)
                success += 1
            elif result == "skipped":
                self.metadata_repo.mark_skipped(circular_id)
                skipped += 1
            else:
                errors += 1
                # Leave STATUS as NEW so the next run retries

        logger.info(
            f"BSE _process_pending done — "
            f"success={success}, skipped={skipped}, errors={errors}"
        )
        return success

    def _process_one(self, meta: dict, circular_id: str, document_url: str) -> str:
        """
        Run the full download and process pipeline
        for a single BSE circular.

        Returns "success", "skipped", or "error".
        """
        try:
            file_path = self.download_service.download_document(
                source_name="bse", document_url=document_url
            )
            logger.info(f"BSE downloaded: {file_path}")

            self.document_processor.process_from_metadata(
                metadata=meta,
                file_path=file_path,
                source_name=_SOURCE,
                document_url=document_url,
            )

            return "success"
        except Exception as exc:
            logger.error(f"BSE pipeline error for {document_url!r}: {exc}")
            return "error"
