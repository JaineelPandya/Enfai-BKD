"""
app/ingestion/crawlers/regtech_sat_crawler.py

Fetches SAT case order metadata via the RegSignal API
(POST /api/enforcement_crawler/sat/orders/date-wise) instead of hitting satweb.sat.gov.in directly.

RegSignal SAT response envelope:
    {
        "source": "sat",
        "url": "https://satweb.sat.gov.in/orders",
        "filters_applied": {"apl_type": "sebi", "from_date": "...", "to_date": "..."},
        "count": N,
        "records": [
            {
                "sl_no": "1",
                "al_no": "0034/2025",
                "appeal_no": "SEBI - 0051/2825",
                "parties": "Capital Ways Investment Adviser vs SEBI",
                "appellant": "Capital Ways Investment Adviser",
                "respondent": "SEBI",
                "court": "Court - 1",
                "order_date": "06-01-2026",
                "view_order_url": "https://satweb.sat.gov.in/view-order/.../44059"
            },
            ...
        ]
    }

Date format accepted by this crawler: DD-MM-YYYY or YYYY-MM-DD
"""

import hashlib
import json
from datetime import datetime, timedelta, timezone

import requests

from ingestion.crawlers.base_crawler import BaseCrawler
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

_SAT_PATH = "/api/enforcement_crawler/sat/orders/date-wise"

def _build_session() -> requests.Session:
    """Create a requests.Session pre-configured with proxy settings."""
    session = requests.Session()
    session.headers.update({"User-Agent": settings.user_agent})

    # For RegTech API, we need to use the proxy to access reg.nseindia.com
    # The proxy is required for corporate network access
    proxies = settings.regtech_proxy_dict
    if proxies:
        session.proxies.update(proxies)
        logger.info(f"RegTechSATCrawler: using proxy {proxies}")
    else:
        logger.info("RegTechSATCrawler: no proxy configured, using direct connection")

    return session

def _canonical_hash(*parts: str) -> str:
    """Deterministic sha256 hash of the given string parts (joined by '|')."""
    raw = "|".join(p or "" for p in parts)
    return hashlib.sha256(raw.encode()).hexdigest()

def _norm_date(date_str: str) -> str:
    """
    Normalise a date string to YYYYMMDD.

    Accepts DD-MM-YYYY, DD/MM/YYYY, YYYY-MM-DD, YYYYMMDD.
    Returns the input unchanged if it cannot be parsed.
    """
    if not date_str:
        return ""
    for fmt in ("%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d", "%Y%m%d"):
        try:
            parsed_date = datetime.strptime(date_str.strip(), fmt)
            # Validate that the date is valid (e.g., not Feb 29 in non-leap years)
            if parsed_date.day == 29 and parsed_date.month == 2:
                # Check if it's a leap year
                year = parsed_date.year
                if year % 4 != 0 or (year % 100 == 0 and year % 400 != 0):
                    logger.warning(f"RegTechSATCrawler: invalid date '{date_str}' - February 29 in non-leap year")
                    continue
            return parsed_date.strftime("%Y%m%d")
        except ValueError:
            continue
    logger.warning(f"RegTechSATCrawler: could not parse date '{date_str}'")
    return date_str

def _validate_date_range(from_date: str, to_date: str) -> bool:
    """
    Validate that the date range is valid.

    Returns True if valid, False otherwise.
    """
    try:
        from_dt = datetime.strptime(from_date, "%d-%m-%Y")
        to_dt = datetime.strptime(to_date, "%d-%m-%Y")

        # Check if from_date > to_date
        if from_dt > to_dt:
            logger.error(f"RegTechSATCrawler: invalid date range - from_date ({from_date}) > to_date ({to_date})")
            return False

        # Check if dates are valid (e.g., not Feb 29 in non-leap years)
        for date_str, date_name in [(from_date, "from_date"), (to_date, "to_date")]:
            dt = datetime.strptime(date_str, "%d-%m-%Y")
            if dt.day == 29 and dt.month == 2:
                year = dt.year
                if year % 4 != 0 or (year % 100 == 0 and year % 400 != 0):
                    logger.error(f"RegTechSATCrawler: invalid {date_name} '{date_str}' - February 29 in non-leap year")
                    return False

        return True
    except ValueError as e:
        logger.error(f"RegTechSATCrawler: invalid date format - {e}")
        return False

class RegTechSATCrawler(BaseCrawler):
    """
    SAT case order metadata crawler backed by the RegSignal proxy API.

    Usage
    -----
    crawler = RegTechSATCrawler(apl_type="sebi")
    records = crawler.fetch_metadata("01-01-2026", "31-01-2026")

    For a large historical range, use fetch_metadata_range() instead.
    """

    APL_TYPE_MAP = {
        "sebi": "1",
        "irda": "2",
        "pfrda": "3",
    }

    def __init__(self, apl_type: str = "sebi"):
        """
        Parameters
        ----------
        apl_type : str
            Appeal type: "sebi", "irda", or "pfrda" (default: "sebi")
        """
        self._session = _build_session()
        self._base_url = settings.regtech_api_base_url.rstrip("/")
        self._token = settings.regtech_api_token
        self._timeout = settings.regtech_api_timeout
        self._apl_type = apl_type.lower()
        if self._apl_type not in self.APL_TYPE_MAP:
            raise ValueError(f"apl_type must be one of {list(self.APL_TYPE_MAP.keys())}")

    # ── BaseCrawler interface ─────────────────────────────────────────────

    def fetch_metadata(self, from_date: str, to_date: str) -> list:
        """
        Fetch SAT case orders for *from_date* → *to_date* from RegSignal.

        Parameters
        ----------
        from_date / to_date : str
            DD-MM-YYYY, YYYY-MM-DD, or YYYYMMDD.

        Returns
        -------
        list[dict]  Canonical metadata records.
        """
        # Validate date range before making API call
        if not _validate_date_range(from_date, to_date):
            return []

        url = f"{self._base_url}{_SAT_PATH}"
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        payload = {
            "from_date": from_date,
            "to_date": to_date,
            "apl_type": self._apl_type
        }

        logger.info(
            f"RegTechSATCrawler: POST {url}  "
            f"range={from_date}->{to_date}  apl_type={self._apl_type}"
        )
        try:
            response = self._session.post(
                url, json=payload, headers=headers, timeout=self._timeout
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.error(f"RegTechSATCrawler: request failed — {exc}")
            return []

        try:
            data = response.json()
        except ValueError as exc:
            logger.error(f"RegTechSATCrawler: JSON decode error — {exc}")
            return []

        raw_records = data.get("records", [])
        logger.info(f"RegTechSATCrawler: received {len(raw_records)} raw records")

        canonical = []
        for rec in raw_records:
            result = self._normalise(rec)
            if result is not None:
                canonical.append(result)

        logger.info(
            f"RegTechSATCrawler: {len(canonical)} usable records "
            f"(filtered from {len(raw_records)} raw)"
        )
        return canonical

    def fetch_with_bytes(self, apl_type: str, from_date: str, to_date: str) -> list:
        """
        Fetch SAT case orders and download PDFs immediately within the same session.

        This method mimics the direct crawler's approach to avoid session-bound URL issues.

        Parameters
        ----------
        apl_type : str
            Appeal type: "sebi", "irda", or "pfrda"
        from_date / to_date : str
            DD-MM-YYYY, YYYY-MM-DD, or YYYYMMDD.

        Returns
        -------
        list[tuple]  List of (metadata_dict, pdf_bytes) pairs.
        """
        # Validate date range before making API call
        if not _validate_date_range(from_date, to_date):
            return []

        url = f"{self._base_url}{_SAT_PATH}"
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        payload = {
            "from_date": from_date,
            "to_date": to_date,
            "apl_type": self._apl_type
        }

        logger.info(
            f"RegTechSATCrawler: POST {url}  "
            f"range={from_date}->{to_date}  apl_type={self._apl_type}"
        )
        try:
            response = self._session.post(
                url, json=payload, headers=headers, timeout=self._timeout
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.error(f"RegTechSATCrawler: request failed — {exc}")
            return []

        try:
            data = response.json()
        except ValueError as exc:
            logger.error(f"RegTechSATCrawler: JSON decode error — {exc}")
            return []

        raw_records = data.get("records", [])
        logger.info(f"RegTechSATCrawler: received {len(raw_records)} raw records")

        results = []
        for rec in raw_records:
            # Normalize the record first
            meta = self._normalise(rec)
            if meta is None:
                continue

            # Download PDF immediately within the same session
            view_order_url = meta.get("document_url")
            if view_order_url:
                try:
                    resp = self._session.get(
                        view_order_url,
                        headers={"User-Agent": settings.user_agent},
                        timeout=self._timeout,
                    )
                    resp.raise_for_status()

                    # Check if response is a PDF
                    if resp.content.startswith(b"%PDF"):
                        results.append((meta, resp.content))
                        logger.info(f"RegTechSATCrawler: successfully downloaded PDF for {meta.get('circular_id')}")
                    else:
                        logger.warning(
                            f"RegTechSATCrawler: URL for {meta.get('circular_id')} returned HTML instead of PDF. "
                            f"This indicates the URL is session-bound and has expired. "
                            f"Consider using the direct crawler which handles session management properly."
                        )
                except Exception as exc:
                    logger.warning(
                        f"RegTechSATCrawler: PDF download failed for {meta.get('circular_id')} - {exc}"
                    )
                    continue

        if len(results) == 0 and len(raw_records) > 0:
            logger.warning(
                "RegTechSATCrawler: All URLs from RegTech API appear to be session-bound and expired. "
                "The RegTech API provides URLs from a session that has already closed, causing 403 errors. "
                "For reliable SAT order ingestion, use the direct crawler which establishes its own session "
                "and downloads PDFs before the session expires."
            )

        logger.info(
            f"RegTechSATCrawler: {len(results)} order(s) with PDFs downloaded "
            f"(from {len(raw_records)} raw records)"
        )
        return results

    def fetch_metadata_range(self, start_date: str, end_date: str, chunk_days: int = 30) -> list:
        """
        Fetch a large date range by splitting it into chunk_days-sized
        windows and calling fetch_metadata() per window, merging results.

        Use this for historical backfill instead of one giant call.

        Parameters
        ----------
        start_date / end_date : str
            "DD-MM-YYYY"
        chunk_days : int
            Window size in days. Default 30 (~monthly).

        Returns
        -------
        list[dict]  Canonical metadata records merged across all chunks.
        """
        start = datetime.strptime(start_date, "%d-%m-%Y").date()
        end = datetime.strptime(end_date, "%d-%m-%Y").date()

        all_records: list = []
        current = start
        while current <= end:
            chunk_end = min(current + timedelta(days=chunk_days - 1), end)
            f = current.strftime("%d-%m-%Y")
            t = chunk_end.strftime("%d-%m-%Y")

            for attempt in range(1, 4):
                try:
                    records = self.fetch_metadata(f, t)
                    all_records.extend(records)
                    logger.info(
                        f"RegTechSATCrawler: chunk {f}->{t}: {len(records)} records "
                        f"(attempt {attempt})"
                    )
                    break
                except Exception as exc:
                    logger.error(
                        f"RegTechSATCrawler: chunk {f}->{t} failed "
                        f"(attempt {attempt}/3) — {exc}"
                    )
                    if attempt == 3:
                        logger.error(f"RegTechSATCrawler: chunk {f}->{t} giving up after 3 attempts")

            current = chunk_end + timedelta(days=1)

        return all_records

    # ── Private helpers ───────────────────────────────────────────────────

    def _normalise(self, rec: dict) -> dict | None:
        """
        Map a RegSignal SAT record to the canonical metadata shape.

        Returns None only when view_order_url is empty.
        """
        document_url = (rec.get("view_order_url") or "").strip()
        if not document_url:
            logger.warning(f"SAT: record has no view_order_url — {rec.get('appeal_no')!r}")
            return None

        circular_id = (rec.get("appeal_no") or document_url).strip()
        title = f"SAT Order - {rec.get('appeal_no', '')}".strip()
        department = (rec.get("court") or "").strip()
        category = "Case Orders"
        issue_date_raw = (rec.get("order_date") or "").strip()
        issue_date = _norm_date(issue_date_raw)

        # SAT-specific fields
        appeal_number = (rec.get("appeal_no") or "").strip()
        parties = (rec.get("parties") or "").strip()
        appellant = (rec.get("appellant") or "").strip()
        respondent = (rec.get("respondent") or "").strip()
        court = (rec.get("court") or "").strip()
        case_id = (rec.get("sl_no") or "").strip()

        fetched_at = datetime.now(timezone.utc).isoformat()
        metadata_hash = _canonical_hash(circular_id, document_url, title, issue_date)

        return {
            "source":            "SAT",
            "circular_id":       circular_id,
            "document_url":      document_url,
            "title":             title,
            "department":        department,
            "category":          category,
            "issue_date":        issue_date,
            "file_type":         "pdf",  # SAT orders are always PDFs
            "fetched_at":        fetched_at,
            "remote_updated_at": None,
            "metadata_hash":     metadata_hash,
            "raw_payload":       json.dumps(rec, ensure_ascii=False),
            # SAT-specific fields
            "appeal_number":     appeal_number,
            "parties":           parties,
            "appellant":         appellant,
            "respondent":        respondent,
            "court":             court,
            "case_id":           case_id,
        }