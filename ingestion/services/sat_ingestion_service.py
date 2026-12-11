"""
app/ingestion/services/sat_ingestion_service.py

Orchestrates the SAT orders crawl-and-ingest pipeline.

WHY THIS DIFFERS FROM NSEIngestionService / BSEIngestionService
───────────────────────────────────────────────────────────────
NSE and BSE use a two-phase pipeline:
    1. fetch_metadata()  → upsert canonical rows to *_CIRCULAR_METADATA DB table
    2. _process_pending() → load rows from DB → DownloadService → DocumentProcessor

This CANNOT work for SAT because satweb.sat.gov.in's "view order" URLs are
bound to the PHP session that generated them.  By the time phase 2 tries to
download the PDF using the stored URL, the session is dead → 403 Forbidden →
exception swallowed → STATUS stays 'NEW' → total documents processed = 0.

FIX: SatCrawler.fetch_with_bytes() crawls AND downloads each PDF within the
same requests.Session.  This service receives (metadata_dict, pdf_bytes) pairs,
saves the bytes straight to disk (no DownloadService call), then feeds the
saved file path into DocumentProcessor.process_from_metadata().

The document_url field in metadata is kept for audit/deduplication purposes
(stored in CIRCULAR_MASTER so CircularRepository.exists() can detect re-crawls)
but it is NEVER re-fetched after the session closes.

PROXY
─────
SatCrawler already routes all HTTP through settings.regtech_proxy_dict, so no
extra proxy wiring is needed here.
"""
import hashlib
import re
from datetime import datetime
from pathlib import Path

from ingestion.crawlers.sat_crawler import SatCrawler
from ingestion.services.crawl_history import save_crawl_history
from ingestion.services.document_processor import DocumentProcessor
from ingestion.services.download_service import DownloadService
from repositories.circular_repository import CircularRepository
from repositories.ingestion_tracker_repository import IngestionTrackerRepository
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

_SOURCE = "SAT"

# SAT gets its own Qdrant collection and ES index (same pattern as NSE / BSE).
# Add these to settings.py / env if you want them configurable:
#   QDRANT_COLLECTION_SAT=sat_orders
#   ELASTICSEARCH_INDEX_SAT=sat_orders
#_QDRANT_COLLECTION = getattr(settings, "qdrant_collection_sat", "sat_order")
#_ES_INDEX = getattr(settings, "elasticsearch_index_sat", "sat_order")

_QDRANT_COLLECTION = getattr(settings, "qdrant_collection_sat", "sat_orderrss")
_ES_INDEX = getattr(settings, "elasticsearch_index_sat", "sat_orders_13nov")


# Local directory where SAT PDFs are saved (mirrors downloads/nse, downloads/bse).
_DOWNLOAD_DIR = Path(settings.download_dir) / "sat"

# Characters not allowed in a filesystem filename.
_UNSAFE_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


class SatIngestionService:
    """
    Crawls SAT orders for a date range and ingests each one via DocumentProcessor.

    Pipeline (per order)
    ─────────────────────────────────────────────────────────────────────────────
    SatCrawler.fetch_with_bytes()   ← crawl + PDF download in ONE session
        ↓ (metadata_dict, pdf_bytes)
    _save_pdf()                     ← write bytes to downloads/sat/<filename>.pdf
        ↓ file_path
    CircularRepository.exists()     ← level-2 dedup by document_url
        ↓ (if not duplicate)
    DocumentProcessor.process_from_metadata()
        ↓
    CircularRepository saved, ES indexed, Qdrant indexed
    ─────────────────────────────────────────────────────────────────────────────
    """

    def __init__(self, crawler: SatCrawler = None) -> None:
        self._crawler = crawler or SatCrawler()
        self._processor = DocumentProcessor()

    # ── Public entry points ────────────────────────────────────────────────

    def load_historical_data(
        self,
        apl_type: str = "sebi",
        from_date: str = None,
        to_date: str = None,
        limit: int = None,
    ) -> int:
        """
        Full historical crawl for one apl_type.

        Parameters
        ----------
        apl_type  : "sebi", "irda", or "pfrda" (default "sebi")
        from_date : DD-MM-YYYY or YYYY-MM-DD (default: settings.sat_historical_from_date
                    if set, else "01-01-2010")
        to_date   : DD-MM-YYYY or YYYY-MM-DD (default: today)
        limit     : cap the number of orders processed in this run
        """
        from_date = from_date or getattr(
            settings, "sat_historical_from_date", "01-01-2010"
        )
        to_date = to_date or datetime.now().strftime("%d-%m-%Y")
        logger.info(
            "SAT HISTORICAL LOAD  apl_type=%s  from=%s  to=%s", apl_type, from_date, to_date
        )
        return self._run(apl_type, from_date, to_date, limit=limit)

    def load_incremental_data(self, apl_type: str = "sebi", limit: int = None) -> int:
        """
        Incremental crawl: from the last recorded SAT watermark to today.

        Uses the same INGESTION_TRACKER table as NSE/BSE (source key = "SAT").
        """
        last_run = IngestionTrackerRepository.get_last_run_date(_SOURCE)
        from_date = (
            last_run.strftime("%d-%m-%Y")
            if last_run
            else getattr(settings, "sat_historical_from_date", "01-01-2010")
        )
        to_date = datetime.now().strftime("%d-%m-%Y")
        logger.info(
            "SAT INCREMENTAL LOAD  apl_type=%s  from=%s  to=%s", apl_type, from_date, to_date
        )
        return self._run(apl_type, from_date, to_date, limit=limit)

    # ── Internal pipeline ──────────────────────────────────────────────────

    def _run(
        self,
        apl_type: str,
        from_date: str,
        to_date: str,
        limit: int = None,
    ) -> int:
        """
        1. Crawl + download PDFs in one session.
        2. Save each PDF to disk.
        3. Run DocumentProcessor on the saved file.
        4. Update watermark.
        """
        # ── Phase 1: crawl (metadata + PDF bytes in one shot) ─────────────
        fetch_with_bytes = getattr(self._crawler, "fetch_with_bytes", None)
        try:
            if fetch_with_bytes:
                pairs = fetch_with_bytes(apl_type, from_date, to_date)
            else:
                metadata_list = self._crawler.fetch_metadata(from_date, to_date)
        except Exception as exc:
            logger.error("SAT crawl failed for apl_type=%s: %s", apl_type, exc)
            return 0

        if fetch_with_bytes:
            save_crawl_history(
                _SOURCE, from_date, to_date, [meta for meta, _ in pairs], _DOWNLOAD_DIR,
                selected_count=len(pairs[:limit]) if limit else len(pairs),
                sub_source=apl_type,
                destination=lambda meta: _DOWNLOAD_DIR / _make_filename(meta),
            )
        else:
            save_crawl_history(
                _SOURCE, from_date, to_date, metadata_list, _DOWNLOAD_DIR,
                selected_count=None, sub_source=apl_type,
            )
            download_service = DownloadService()
            pairs = []
            for meta in metadata_list:
                try:
                    path = download_service.download_document(_SOURCE, meta.get("document_url"))
                    if path:
                        pairs.append((meta, Path(path)))
                except Exception as exc:
                    logger.warning("SAT: PDF download failed for %s: %s", meta.get("circular_id"), exc)

        if limit:
            pairs = pairs[:limit]

        logger.info("SAT crawler returned %d order(s) with PDFs", len(pairs))

        # ── Phase 2: save to disk + ingest each order ─────────────────────
        count = success = skipped = errors = 0

        for meta, pdf in pairs:
            circular_id  = meta.get("circular_id") or ""
            document_url = meta.get("document_url") or ""
            appeal_no = meta.get("appeal_no") or ""
            al_no = meta.get("al_no") or ""

            # Level-2 dedup: already in CIRCULAR_MASTER (previously ingested)?
            if document_url and CircularRepository.exists(document_url):
                logger.info(
                    "SAT: already in CIRCULAR_MASTER, skipping %r", document_url
                )
                skipped += 1
                continue

            # Save PDF bytes to disk
            file_path = pdf if isinstance(pdf, Path) else self._save_pdf(pdf, meta)
            if file_path is None:
                logger.error("SAT: could not save PDF for %r — skipping", circular_id)
                errors += 1
                continue

            # Run the full ingestion pipeline
            try:
                # Normalize appeal numbers for SAT documents
                # SAT uses appeal numbers instead of circular numbers
                if appeal_no or al_no:
                    from services.search.query_preprocessor import QueryPreprocessor
                    appeal_number = appeal_no or al_no
                    normalized_appeal_no = QueryPreprocessor.normalise_circular_no(appeal_number)
                    meta["circular_no"] = appeal_number  # Use appeal number as circular_no for compatibility
                    meta["circular_no_norm"] = normalized_appeal_no
                    meta["circular_no_exact"] = normalized_appeal_no.lower()
                    meta["appeal_no"] = appeal_number  # Preserve original appeal number

                self._processor.process_from_metadata(
                    metadata=meta,
                    file_path=str(file_path),
                    source_name=_SOURCE,
                    document_url=document_url,
                )
                success += 1
                count += 1

                if count % 10 == 0:
                    logger.info("SAT: processed %d orders so far", count)

            except Exception as exc:
                logger.error("SAT pipeline error for %r: %s", circular_id, exc)
                errors += 1

        logger.info(
            "SAT _run done: success=%d, skipped=%d, errors=%d",
            success, skipped, errors,
        )

        # ── Phase 3: update watermark ──────────────────────────────────────
        try:
            IngestionTrackerRepository.update_last_run_date(_SOURCE, datetime.now())
            logger.info("SAT tracker updated")
        except Exception as exc:
            logger.error("SAT tracker update failed: %s", exc)

        logger.info("SAT total documents processed: %d", count)
        return count

    # ── Helpers ───────────────────────────────────────────────────────────

    def _save_pdf(self, pdf_bytes: bytes, meta: dict) -> Path | None:
        """
        Write PDF bytes to downloads/sat/<filename>.pdf.

        Returns the Path of the saved file, or None on failure.
        """
        try:
            _DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

            filename = _make_filename(meta)
            file_path = _DOWNLOAD_DIR / filename

            # Avoid overwriting; append a short hash suffix if the name collides.
            if file_path.exists():
                digest = hashlib.md5(pdf_bytes).hexdigest()[:6]
                stem = file_path.stem
                file_path = _DOWNLOAD_DIR / f"{stem}_{digest}.pdf"

            file_path.write_bytes(pdf_bytes)
            logger.info(
                "SAT: saved %d bytes to %s", len(pdf_bytes), file_path
            )
            return file_path

        except Exception as exc:
            logger.error("SAT: failed to save PDF: %s", exc)
            return None


# ── Filename helper (module-level) ────────────────────────────────────────────

def _make_filename(meta: dict) -> str:
    """
    Derive a safe filesystem filename from SAT order metadata.

    Format: <appeal_no_or_al_no>_<order_date_YYYYMMDD>.pdf
    Falls back to "sat_order_<timestamp>.pdf" if both are blank.
    """
    base = (
        meta.get("appeal_no")
        or meta.get("al_no")
        or meta.get("circular_id")
        or "sat_order"
    )
    date_part = meta.get("issue_date") or datetime.utcnow().strftime("%Y%m%d")
    raw = f"{base}_{date_part}.pdf"
    safe = _UNSAFE_CHARS_RE.sub("_", raw)
    # Collapse multiple underscores and trim to a sane length
    safe = re.sub(r"_+", "_", safe).strip("_")
    return safe[:200] if len(safe) > 200 else safe
