"""
app/ingestion/crawlers/bse_crawler.py

BUG FIX: this file previously imported

    from config.settings import (
        BSE_BASE_URL, BSE_HOME_URL, CRAWL_PAGE_DELAY, REQUEST_TIMEOUT, USER_AGENT
    )

`config.settings` does not exist anywhere in the merged app — it only ever
existed inside the orphaned standalone `bse_circular_crawler/` project,
which was never actually wired into this codebase. Every BSE ingestion run
was raising ImportError before a single request went out. Fixed to use the
single unified `app.config.settings.settings` object, which now defines
`bse_base_url` / `bse_home_url` / `crawl_page_delay` (see settings.py).
"""
import time
import hashlib
import json
from datetime import datetime, timedelta

import requests

from config.settings import settings
from utils.logger import get_logger
from ingestion.crawlers.base_crawler import BaseCrawler

logger = get_logger(__name__)


class BSECrawler(BaseCrawler):
    """
    Fetches circulars from the BSE API (new endpoint: getDataAdvance_New).

    NEW API vs OLD API:
    ─────────────────────────────────────────────────────────
    OLD  → /CircularsNoticesAnnouncements/w  (DEAD — returns 404 HTML)
           Params : pageno, strCategoryID, type, strPrevDate, strToDate
           Date format : YYYYMMDD
           PDF field   : ATTACHMENTNAME (filename only; URL built manually)
           Date field  : NEWS_DT  (/Date(ms)/ MS-timestamp)
           Pagination  : yes (pageno=1,2,3…)

    NEW  → /getDataAdvance_New/w  (WORKING)
           Params : strTxtDate, strTxtTodate  (YYYY-MM-DD format)
                    + strTxtNoticeNo, strScripcode, strDep,
                      strSegment, subject, category, containgtext
           PDF field   : FileName  (FULL URL already — no construction needed)
           Date field  : Notice_Date  (ISO datetime string: YYYY-MM-DDTHH:MM:SS)
           Pagination  : NONE — all results returned for the date range
    ─────────────────────────────────────────────────────────

    NEW API field mapping:
        Notice_No    → notice_no   (e.g. "20260618-46")
        Subject      → title
        FileName     → document_url  (full PDF URL, ready to use)
        Notice_Date  → published_date  (parsed to YYYYMMDD)
        category_name→ category
        Dept_Name    → department
        merge_Attachments → used only for .pdf extension check

    Historical crawl strategy:
        The new API has no pagination, so for large date ranges we
        split into BATCH_DAYS-day windows and call once per window.
    """

    # Days per API call for historical crawl (avoid timeout on huge ranges)
    BATCH_DAYS = 30

    def __init__(self):
        self.session = requests.Session()

        self.headers = {
            "User-Agent":      settings.user_agent,
            "Referer":         f"{settings.bse_home_url}/",
            "Accept":          "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "Origin":          settings.bse_home_url,
            "Connection":      "keep-alive",
        }

        # Warm up session with homepage
        try:
            self.session.get(
                settings.bse_home_url,
                headers={**self.headers, "Accept": "text/html"},
                timeout=30,
            )
            logger.info("BSE session warmed up successfully")
        except Exception as ex:
            logger.warning(f"BSE session warm-up failed (continuing): {ex}")

    # ── Public API ────────────────────────────────────────

    def get_all_circulars(self, from_date, to_date):
        """
        Fetch all BSE circulars for a date range.

        Internally splits large ranges into BATCH_DAYS-day windows
        and calls the new API once per window.

        Parameters
        ----------
        from_date : str   YYYYMMDD   e.g. "20260101"
        to_date   : str   YYYYMMDD   e.g. "20260619"

        Returns
        -------
        list[dict]  Each dict is one raw BSE API record.
                    Fields match the new API response exactly.
        """
        all_circulars = []

        start_dt = datetime.strptime(from_date, "%Y%m%d")
        end_dt = datetime.strptime(to_date, "%Y%m%d")

        batch_start = start_dt
        batch_num = 1

        while batch_start <= end_dt:
            batch_end = min(batch_start + timedelta(days=self.BATCH_DAYS - 1), end_dt)

            api_from = batch_start.strftime("%Y-%m-%d")
            api_to = batch_end.strftime("%Y-%m-%d")

            logger.info(f"Fetching BSE batch {batch_num}: {api_from} -> {api_to}")

            try:
                records = self._fetch_date_range(api_from, api_to)
                if records:
                    all_circulars.extend(records)
                    logger.info(
                        f"Batch {batch_num} ({api_from}->{api_to}): {len(records)} records "
                        f"(total so far: {len(all_circulars)})"
                    )
                else:
                    logger.info(f"Batch {batch_num}: 0 records")

            except Exception as ex:
                logger.error(f"Batch {batch_num} ({api_from}->{api_to}) failed: {ex}")

            batch_start = batch_end + timedelta(days=1)
            batch_num += 1

            time.sleep(settings.crawl_page_delay)

        logger.info(f"Crawl complete. Total records fetched: {len(all_circulars)}")
        return all_circulars

    # ── Private helpers ───────────────────────────────────

    def _fetch_date_range(self, from_date_str, to_date_str):
        """
        Call the new BSE API for a single date window.

        Parameters
        ----------
        from_date_str : str   YYYY-MM-DD
        to_date_str   : str   YYYY-MM-DD

        Returns
        -------
        list[dict]   Raw records from 'Table' key in API response.
        """
        params = {
            "strTxtNoticeNo": "",
            "strTxtDate":     from_date_str,
            "strTxtTodate":   to_date_str,
            "strScripcode":   "",
            "strDep":         "",
            "strSegment":     "",
            "subject":        "",
            "category":       "",
            "containgtext":   "",
        }

        response = self.session.get(
            settings.bse_base_url,
            params=params,
            headers=self.headers,
            timeout=settings.request_timeout,
        )
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "")
        if "text/html" in content_type:
            raise ValueError(
                f"BSE API returned HTML instead of JSON for range "
                f"{from_date_str}->{to_date_str}. Check session/headers."
            )

        data = response.json()
        return data.get("Table", [])

    @staticmethod
    def parse_bse_date(notice_date):
        """
        Parse new BSE API date field to YYYYMMDD string.

        New API 'Notice_Date' format : "2026-06-18T00:00:00"
        Output                       : "20260618"

        Falls back gracefully to None if the value is empty or cannot be
        parsed.
        """
        if not notice_date:
            return None

        try:
            dt = datetime.fromisoformat(str(notice_date).split("T")[0])
            return dt.strftime("%Y%m%d")
        except Exception:
            return None

    def fetch_metadata(self, from_date: str, to_date: str) -> list[dict]:
        """
        Fetch circular metadata for the given date range.
        Implements BaseCrawler.fetch_metadata.
        """
        # BSE API format expects YYYYMMDD
        def norm_to_bse(d: str) -> str:
            d = d.replace("-", "")
            if len(d) == 8:
                return d
            return d
            
        from_bse = norm_to_bse(from_date)
        to_bse = norm_to_bse(to_date)
        
        raw_records = self.get_all_circulars(from_bse, to_bse)
        canonical = []
        for rec in raw_records:
            norm = self._normalise(rec)
            if norm:
                canonical.append(norm)
        return canonical

    def _normalise(self, rec: dict) -> dict | None:
        """
        Map a raw BSE API record to the canonical metadata shape.
        """
        from datetime import timezone
        
        notice_no = (rec.get("Notice_No") or "").strip()
        document_url = (rec.get("FileName") or "").strip()

        if not document_url:
            return None
            
        circular_id = notice_no or document_url
        title = (rec.get("Subject") or "").strip()
        department = (rec.get("Dept_Name") or "").strip()
        category = (rec.get("category_name") or "").strip()
        
        issue_date_raw = rec.get("Notice_Date")
        issue_date = self.parse_bse_date(issue_date_raw) or ""

        fetched_at = datetime.now(timezone.utc).isoformat()
        
        raw_str = f"{circular_id}|{document_url}|{title}|{issue_date}"
        metadata_hash = hashlib.sha256(raw_str.encode()).hexdigest()
        
        return {
            "source":            "BSE",
            "circular_id":       circular_id,
            "document_url":      document_url,
            "title":             title,
            "department":        department,
            "category":          category,
            "issue_date":        issue_date,          
            "file_type":         "pdf",               
            "fetched_at":        fetched_at,
            "remote_updated_at": None,                
            "metadata_hash":     metadata_hash,
            "raw_payload":       json.dumps(rec, ensure_ascii=False),
        }
