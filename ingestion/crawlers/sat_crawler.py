"""
app/ingestion/crawlers/sat_crawler.py

Crawls Securities Appellate Tribunal (SAT) orders from satweb.sat.gov.in.

WHY THIS CRAWLER IS DIFFERENT FROM NSE / BSE
─────────────────────────────────────────────
NSE and BSE crawlers use a two-phase pipeline:
    Phase 1: fetch_metadata()  → returns canonical dicts with download_url
    Phase 2: DownloadService   → fetches each PDF by its stored download_url later

This CANNOT work for SAT.  satweb.sat.gov.in binds each order's "view order"
link to the PHPSESSID cookie session that generated it.  The exact same URL
returns HTTP 403 / "Invalid request" as soon as the session that produced it
is closed — which happens the moment the HTTP connection completes.

ROOT CAUSE OF THE 403 FORBIDDEN + "total documents processed = 0" BUGS:
  If you store the view_order_url and try to download it later (even seconds
  later, even with the same cookies replayed), the SAT server rejects it with
  403.  The ingestion pipeline then catches the exception, logs an error, and
  leaves STATUS = 'NEW' — so count never increments and you see 0 processed.

SOLUTION: This crawler downloads each order's PDF immediately, within the same
requests.Session that produced the URL, and returns the PDF bytes together
with the metadata.  SatIngestionService saves those bytes to disk and feeds
the saved file path into DocumentProcessor, bypassing DownloadService entirely.

PROXY SUPPORT
─────────────
All HTTP calls go through the proxy configured via REGTECH_API_PROXY* env vars
(same proxy as RegTech NSE / BSE crawlers) — required because production
servers cannot reach external sites directly.
"""
import logging
import random
import re
import time
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

import requests
from bs4 import BeautifulSoup
from dateutil.relativedelta import relativedelta

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

# ── SAT site constants ────────────────────────────────────────────────────────

_SAT_BASE_URL = "https://satweb.sat.gov.in"
_SAT_ORDERS_URL = f"{_SAT_BASE_URL}/orders"
_SAT_DATE_ENDPOINT = f"{_SAT_BASE_URL}/get-orders-by-date"

#: Maps user-facing apl_type strings to the site's internal numeric codes.
APL_TYPE_MAP: Dict[str, str] = {"sebi": "1", "irda": "2", "pfrda": "3"}

_TOKEN_RE = re.compile(r"""id=["']security_token["']\s+value=["']([^"']+)["']""")
_VS_SPLIT_RE = re.compile(r"\s+vs\s+", re.I)
_PDF_MAGIC_BYTES = b"%PDF"

#: Politeness delay between requests (jittered 1x–2x).
_REQUEST_DELAY_SECONDS: float = float(
    getattr(settings, "sat_crawl_request_delay_seconds", 0.8)
)
_CHUNK_MONTHS: int = int(getattr(settings, "sat_crawl_chunk_months", 3))
_MAX_CHUNKS: int = int(getattr(settings, "sat_crawl_max_chunks", 40))
_TIMEOUT: int = int(getattr(settings, "sat_crawl_timeout_seconds", 30))

_COMMON_HEADERS = {
    "User-Agent": settings.user_agent,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}


# ── Main crawler class ────────────────────────────────────────────────────────

class SatCrawler:
    """
    Crawls satweb.sat.gov.in's "Date Wise" order search and downloads each
    PDF within the SAME requests.Session that produced the search result.

    Returns (canonical_metadata_dict, pdf_bytes) pairs — NOT bare metadata
    dicts like NSE/BSE crawlers — because the PDF URL is session-bound and
    must be fetched before the session closes.

    Usage
    -----
    crawler = SatCrawler()
    results = crawler.fetch_with_bytes("sebi", "01-01-2026", "31-03-2026")
    for meta, pdf_bytes in results:
        # save pdf_bytes to disk, then call DocumentProcessor.process_from_metadata()
        ...
    """

    def __init__(self) -> None:
        self._chunk_months = _CHUNK_MONTHS
        self._max_chunks = _MAX_CHUNKS
        self._delay = _REQUEST_DELAY_SECONDS
        self._timeout = _TIMEOUT

    def fetch_with_bytes(
        self,
        apl_type: str,
        from_date: str,
        to_date: str,
    ) -> List[Tuple[dict, bytes]]:
        """
        Crawl all SAT orders in [from_date, to_date] and download their PDFs.

        Returns a list of (canonical_metadata_dict, pdf_bytes) pairs.
        Orders whose PDF download fails are skipped (logged, not raised).

        Parameters
        ----------
        apl_type  : "sebi", "irda", or "pfrda"
        from_date : DD-MM-YYYY or YYYY-MM-DD
        to_date   : DD-MM-YYYY or YYYY-MM-DD

        Raises
        ------
        ValueError   If apl_type is invalid or date range is invalid.
        RuntimeError If the SAT session cannot be established.
        """
        apl_code = self._resolve_apl_code(apl_type)
        start, end = self._parse_range(from_date, to_date)
        chunks = self._date_chunks(start, end)

        if len(chunks) > self._max_chunks:
            raise ValueError(
                f"Date range too large — {len(chunks)} chunks of "
                f"{self._chunk_months} months (max {self._max_chunks}). "
                "Narrow the date range."
            )

        # One session for the entire crawl — critical for session-bound URLs
        session = self._build_session()
        token = self._establish_session(session)

        logger.info(
            "SAT crawl starting: apl_type=%s  %s -> %s  (%d chunk(s))",
            apl_type, from_date, to_date, len(chunks),
        )

        results: List[Tuple[dict, bytes]] = []

        for idx, (chunk_start, chunk_end) in enumerate(chunks):
            try:
                rows, token = self._fetch_date_chunk(
                    session, apl_code, chunk_start, chunk_end, token
                )
            except Exception as exc:
                logger.error(
                    "SAT chunk %s -> %s failed: %s", chunk_start, chunk_end, exc
                )
                continue

            logger.info(
                "SAT chunk %s -> %s: %d order(s) found",
                chunk_start, chunk_end, len(rows),
            )

            for row in rows:
                view_url = row.get("view_order_url", "")
                pdf_bytes = self._download_pdf(session, view_url)
                if pdf_bytes is None:
                    logger.warning(
                        "SAT: skipping order %s — PDF download failed (session-bound URL expired?)",
                        row.get("appeal_no") or row.get("al_no"),
                    )
                    continue

                meta = self._to_canonical(row, apl_type)
                results.append((meta, pdf_bytes))
                self._sleep()

            if idx < len(chunks) - 1:
                self._sleep()

        logger.info(
            "SAT crawl complete: apl_type=%s  %s -> %s  -> %d order(s) with PDFs downloaded",
            apl_type, from_date, to_date, len(results),
        )
        return results

    # ── Session & HTTP ────────────────────────────────────────────────────

    def _build_session(self) -> requests.Session:
        """Build a requests.Session routed through the configured proxy."""
        session = requests.Session()
        session.headers.update(_COMMON_HEADERS)
        proxies = settings.regtech_proxy_dict
        if proxies:
            session.proxies.update(proxies)
            logger.info("SatCrawler: using proxy %s", proxies)
        return session

    def _establish_session(self, session: requests.Session) -> str:
        """
        GET the SAT orders page to seed the PHPSESSID cookie and extract
        the hidden security_token input value.

        Raises RuntimeError if the page cannot be reached or the token
        is not found (site structure changed).
        """
        try:
            resp = session.get(_SAT_ORDERS_URL, timeout=self._timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"SatCrawler: cannot reach {_SAT_ORDERS_URL}: {exc}"
            ) from exc

        match = _TOKEN_RE.search(resp.text)
        if not match:
            raise RuntimeError(
                "SatCrawler: security_token not found on the SAT orders page. "
                "The page structure may have changed."
            )
        token = match.group(1)
        logger.debug("SatCrawler: session established (token prefix=%s)", token[:8])
        return token

    def _fetch_date_chunk(
        self,
        session: requests.Session,
        apl_code: str,
        start_str: str,
        end_str: str,
        token: str,
    ) -> Tuple[List[dict], str]:
        """POST one date-range chunk to the SAT API and return (rows, next_token)."""
        resp = session.post(
            _SAT_DATE_ENDPOINT,
            data={
                "apl_type": apl_code,
                "startDate": start_str,
                "endDate": end_str,
                "security_token": token,
            },
            headers={
                **_COMMON_HEADERS,
                "Referer": _SAT_ORDERS_URL,
                "Origin": _SAT_BASE_URL,
                "X-Requested-With": "XMLHttpRequest",
            },
            timeout=self._timeout * 2,
        )
        resp.raise_for_status()
        payload = resp.json()
        rows = self._parse_table(payload.get("content", ""))
        next_token = payload.get("token") or token
        return rows, next_token

    def _download_pdf(
        self, session: requests.Session, view_order_url: str
    ) -> Optional[bytes]:
        """
        Download a single order's PDF WITHIN the live session.

        *** CRITICAL: view_order_url is session-bound — NEVER store and replay. ***

        Returns PDF bytes, or None if the URL is blank, the request fails,
        or the response is not a PDF (HTML error page returned instead).
        """
        if not view_order_url:
            return None
        try:
            resp = session.get(
                view_order_url,
                headers={**_COMMON_HEADERS, "Referer": _SAT_ORDERS_URL},
                timeout=self._timeout,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.error(
                "SatCrawler: PDF download error for %s: %s", view_order_url, exc
            )
            return None

        if not resp.content.startswith(_PDF_MAGIC_BYTES):
            logger.warning(
                "SatCrawler: response from %s is not a PDF — "
                "likely an HTML error page (session expired). Skipping.",
                view_order_url,
            )
            return None

        return resp.content

    # ── Parsing ───────────────────────────────────────────────────────────

    @staticmethod
    def _parse_table(html: str) -> List[dict]:
        """
        Parse the date-wise result HTML fragment into row dicts.

        Columns: S.No. | AL No. | Appeal No | Appellant vs Respondent |
                 Court | Order Date | View Order (anchor)
        """
        if not html or not html.strip():
            return []

        soup = BeautifulSoup(html, "html.parser")
        rows: List[dict] = []

        for tr in soup.find_all("tr"):
            cells = tr.find_all("td")
            if len(cells) < 7:
                continue

            parties = cells[3].get_text(" ", strip=True)
            parts = _VS_SPLIT_RE.split(parties, maxsplit=1)
            appellant = parts[0].strip() if parts else parties
            respondent = parts[1].strip() if len(parts) == 2 else ""

            anchor = cells[6].find("a")
            view_order_url = anchor.get("href", "").strip() if anchor else ""

            rows.append({
                "sl_no":          cells[0].get_text(strip=True),
                "al_no":          cells[1].get_text(strip=True),
                "appeal_no":      cells[2].get_text(strip=True),
                "appellant":      appellant,
                "respondent":     respondent,
                "court":          cells[4].get_text(strip=True),
                "order_date":     cells[5].get_text(strip=True),
                "view_order_url": view_order_url,
            })

        return rows

    @staticmethod
    def _to_canonical(row: dict, apl_type: str) -> dict:
        """
        Convert a raw scraped row into the canonical metadata shape used by
        DocumentProcessor.process_from_metadata().
        """
        appeal_no = row.get("appeal_no") or ""
        al_no = row.get("al_no") or ""
        circular_id = appeal_no or al_no or row.get("view_order_url") or "sat_unknown"

        appellant = row.get("appellant") or ""
        respondent = row.get("respondent") or ""
        title = (
            f"{appellant} vs {respondent}" if appellant and respondent
            else appellant or respondent or circular_id
        )

        order_date_raw = row.get("order_date") or ""
        issue_date = _norm_date(order_date_raw)

        return {
            "source":            "SAT",
            "circular_id":       circular_id,
            # NOTE: stored for audit/logging only — DO NOT re-fetch; session is dead
            "document_url":      row.get("view_order_url") or "",
            "title":             title,
            "department":        apl_type.upper(),   # SEBI | IRDA | PFRDA
            "category":          "Order",
            "issue_date":        issue_date,          # YYYYMMDD
            "file_type":         "pdf",
            "fetched_at":        datetime.utcnow().isoformat(),
            "remote_updated_at": None,
            # SAT-specific extras (available to DocumentProcessor if needed)
            "appeal_no":         appeal_no,
            "al_no":             al_no,
            "sl_no":             row.get("sl_no") or "",
            "appellant":         appellant,
            "respondent":        respondent,
            "court":             row.get("court") or "",
            "order_date":        order_date_raw,
            "apl_type":          apl_type,
        }

    # ── Date utilities ────────────────────────────────────────────────────

    @staticmethod
    def _resolve_apl_code(apl_type: str) -> str:
        code = APL_TYPE_MAP.get((apl_type or "").strip().lower())
        if code is None:
            raise ValueError(
                f"Unknown apl_type '{apl_type}'. Valid: {sorted(APL_TYPE_MAP)}"
            )
        return code

    @staticmethod
    def _parse_range(from_date: str, to_date: str) -> Tuple[date, date]:
        start = SatCrawler._parse_date(from_date)
        end = SatCrawler._parse_date(to_date)
        if start > end:
            raise ValueError("from_date must not be after to_date")
        return start, end

    @staticmethod
    def _parse_date(value: str) -> date:
        for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y", "%Y%m%d"):
            try:
                return datetime.strptime(value.strip(), fmt).date()
            except ValueError:
                continue
        raise ValueError(
            f"Unsupported date format '{value}'. Use DD-MM-YYYY or YYYY-MM-DD."
        )

    def _date_chunks(self, start: date, end: date) -> List[Tuple[str, str]]:
        """Split [start, end] into chunk_months-wide windows (DD-MM-YYYY strings)."""
        chunks: List[Tuple[str, str]] = []
        cur = start
        while cur <= end:
            chunk_end = min(
                cur + relativedelta(months=self._chunk_months) - timedelta(days=1),
                end,
            )
            chunks.append((cur.strftime("%d-%m-%Y"), chunk_end.strftime("%d-%m-%Y")))
            cur = chunk_end + timedelta(days=1)
        return chunks

    def _sleep(self) -> None:
        """Polite jittered delay between requests."""
        time.sleep(random.uniform(self._delay, self._delay * 2))


# ── Standalone date normaliser ────────────────────────────────────────────────

def _norm_date(date_str: str) -> str:
    """Normalise a scraped date string to YYYYMMDD; return '' on failure."""
    if not date_str:
        return ""
    for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y", "%Y%m%d"):
        try:
            return datetime.strptime(date_str.strip(), fmt).strftime("%Y%m%d")
        except ValueError:
            continue
    logger.warning("SatCrawler: could not parse date '%s'", date_str)
    return date_str
