"""
app/ingestion/crawlers/regtech_nse_crawler.py

Fetches NSE circular metadata via the RegSignal API
(POST /api/regsignal/nse/circulars) instead of hitting nseindia.com
directly.

RegSignal response envelope:
    {
        "source": "nse",
        "url": "...",
        "filters_applied": {...},
        "count": N,
        "records": [
            {
                "circNo":         "NSE/...",
                "sub":            "Subject / title",
                "circFilelink":   "https://.../circular.pdf",
                "fileExt":        "pdf",
                "circDepartment": "...",
                "circCategory":   "...",
                "cirDate":        "DD-MM-YYYY",
                ...
            },
            ...
        ]
    }

The crawler normalises each record into the canonical metadata shape defined
in BaseCrawler and computes a deterministic METADATA_HASH for deduplication.

Proxy support
─────────────
If any REGTECH_API_PROXY* env vars are set (see settings.regtech_proxy_dict),
the requests.Session is configured to route through that proxy.  The
download layer (DownloadService / FileDownloader) is NOT affected — only the
RegSignal API calls go through the proxy.

Date format accepted by this crawler: DD-MM-YYYY or YYYY-MM-DD
(both are passed as-is to RegSignal, which handles the normalisation).

Akamai cookie handling
───────────────────────
_build_session() used to attach a static Cookie header sourced from
settings.regtech_api_cookie (a value pasted once into .env). Akamai
bot-manager cookies (_abck, bm_sv, bm_sz, ak_bmsc) expire within minutes
and are session-bound, so a hardcoded cookie goes stale almost immediately.
Once stale, Akamai doesn't return a clean error — it hangs the connection,
which surfaces as a request timeout. Instead, _build_session() now performs
a warmup GET against the RegSignal base host so the session's own cookie
jar picks up a live set of cookies before any POST is made.
"""
import hashlib
import json
from datetime import datetime, timedelta, timezone

import requests

from ingestion.crawlers.base_crawler import BaseCrawler
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

_NSE_PATH = "/api/enforcement_crawler/nse/circulars"


def _build_session() -> requests.Session:
    """Create a requests.Session pre-configured with proxy settings and live Akamai cookies."""
    session = requests.Session()
    session.headers.update({"User-Agent": settings.user_agent})

    proxies = settings.regtech_proxy_dict
    if proxies:
        session.proxies.update(proxies)
        logger.info(f"RegTechNSECrawler: using proxy {proxies}")

    # WARMUP: hit the base host first to acquire fresh Akamai cookies.
    # Do NOT set a static Cookie header here — Akamai cookies expire in
    # minutes, so anything hardcoded from settings.regtech_api_cookie
    # would go stale almost immediately and cause hangs/timeouts.
    try:
        session.get(settings.regtech_api_base_url, timeout=15,verify=False)
    except requests.RequestException as exc:
        logger.warning(f"RegTechNSECrawler: warmup request failed — {exc}")

    return session


def _canonical_hash(*parts: str) -> str:
    """Deterministic sha256 hash of the given string parts (joined by '|')."""
    raw = "|".join(p or "" for p in parts)
    return hashlib.sha256(raw.encode()).hexdigest()


def _norm_date(date_str: str) -> str:
    """
    Normalise a date string to YYYYMMDD.

    Accepts DD-MM-YYYY, YYYY-MM-DD, YYYYMMDD.  Returns the input unchanged
    if it cannot be parsed (rather than crashing the whole batch).
    """
    if not date_str:
        return ""
    for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%Y%m%d"):
        try:
            return datetime.strptime(date_str.strip(), fmt).strftime("%Y%m%d")
        except ValueError:
            continue
    logger.warning(f"RegTechNSECrawler: could not parse date '{date_str}'")
    return date_str


class RegTechNSECrawler(BaseCrawler):
    """
    NSE circular metadata crawler backed by the RegSignal proxy API.

    Usage
    -----
    crawler = RegTechNSECrawler()
    records = crawler.fetch_metadata("01-06-2026", "30-06-2026")
    # records is a list of canonical metadata dicts ready for NseMetadataRepository.upsert()

    For a large historical range (e.g. settings.nse_historical_from_date
    through today), use fetch_metadata_range() instead — it chunks the
    range into smaller windows so a single failure doesn't cost the whole
    backfill and requests are less likely to time out or trip Akamai.
    """

    def __init__(self):
        self._session = _build_session()
        self._base_url = settings.regtech_api_base_url.rstrip("/")
        self._token = settings.regtech_api_token
        self._timeout = settings.regtech_api_timeout

    # ── BaseCrawler interface ─────────────────────────────────────────────

    def fetch_metadata(self, from_date: str, to_date: str) -> list:
        """
        Fetch NSE circulars for *from_date* → *to_date* from RegSignal.

        Parameters
        ----------
        from_date / to_date : str
            DD-MM-YYYY, YYYY-MM-DD, or YYYYMMDD.

        Returns
        -------
        list[dict]  Canonical metadata records.

        Raises
        ------
        requests.RequestException
            If the request fails or the server returns a non-success status.
        ValueError
            If the response is not a JSON object containing a records list.
        """
        url = f"{self._base_url}{_NSE_PATH}"
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        payload = {"from_date": from_date, "to_date": to_date}

        logger.info(f"RegTechNSECrawler: POST {url}  range={from_date}->{to_date}")
        try:
            response = self._session.post(
                url, json=payload, headers=headers, timeout=self._timeout,verify=False
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.error(f"RegTechNSECrawler: request failed — {exc}")
            raise

        try:
            data = response.json()
        except ValueError as exc:
            logger.error(f"RegTechNSECrawler: JSON decode error — {exc}")
            raise

        raw_records = data.get("records") if isinstance(data, dict) else None
        if not isinstance(raw_records, list):
            raise ValueError("RegTechNSECrawler: response is missing a records list")
        logger.info(f"RegTechNSECrawler: received {len(raw_records)} raw records")

        canonical = []
        for rec in raw_records:
            result = self._normalise(rec)
            if result is not None:
                canonical.append(result)

        logger.info(
            f"RegTechNSECrawler: {len(canonical)} usable records "
            f"(filtered from {len(raw_records)} raw)"
        )
        return canonical

    def fetch_metadata_range(self, start_date: str, end_date: str, chunk_days: int = 30) -> list:
        """
        Fetch a large date range by splitting it into chunk_days-sized
        windows and calling fetch_metadata() per window, merging results.

        Use this for historical backfill (e.g. settings.nse_historical_from_date
        -> today) instead of one giant call — smaller windows are less
        likely to time out or trip Akamai mid-request, and a failed window
        only costs that window, not the whole range.

        Parameters
        ----------
        start_date / end_date : str
            "DD-MM-YYYY"
        chunk_days : int
            Window size in days. Default 30 (~monthly). Lower this if the
            API times out even on a month of data.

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
                        f"RegTechNSECrawler: chunk {f}->{t}: {len(records)} records "
                        f"(attempt {attempt})"
                    )
                    break
                except Exception as exc:
                    logger.error(
                        f"RegTechNSECrawler: chunk {f}->{t} failed "
                        f"(attempt {attempt}/3) — {exc}"
                    )
                    if attempt == 3:
                        logger.error(f"RegTechNSECrawler: chunk {f}->{t} giving up after 3 attempts")

            current = chunk_end + timedelta(days=1)

        return all_records

    # ── Private helpers ───────────────────────────────────────────────────

    def _normalise(self, rec: dict) -> dict | None:
        """
        Map a RegSignal-normalised NSE record to the canonical metadata shape.

        RegSignal's NSE service already normalises the raw NSE API response to:
            {
                "source":      "nse",
                "circular_id": str,   # fileDept+circNumber, stripped & uppercased
                "department":  str,   # circDepartment
                "title":       str,   # sub
                "issue_date":  str,   # ISO date (YYYY-MM-DD) parsed from cirDate
                "download_url": str,  # circFilelink or archive fallback URL
            }
        File type is inferred from download_url extension because RegSignal does
        not expose fileExt in its normalised output (it filtered to pdf/zip already).
        Returns None only when download_url is empty.
        """
        document_url = (rec.get("download_url") or "").strip()
        if not document_url:
            logger.warning(f"NSE: record has no download_url -- {rec.get('circular_id')!r}")
            return None

        circular_id = (rec.get("circular_id") or document_url).strip()
        title_raw   = (rec.get("title")       or "").strip()
        # Truncate to 1000 chars to match Oracle column definition
        title       = title_raw[:1000] if len(title_raw) > 1000 else title_raw
        department  = (rec.get("department")  or "").strip()
        category    = (rec.get("category")    or "").strip()   # not in RegSignal NSE output

        # issue_date from RegSignal is already ISO (YYYY-MM-DD); convert to YYYYMMDD
        issue_date_raw = (rec.get("issue_date") or "").strip()
        issue_date = _norm_date(issue_date_raw)

        # Infer file_type from URL extension (RegSignal kept only pdf/zip)
        url_lower = document_url.lower()
        if url_lower.endswith(".zip"):
            file_type = "zip"
        else:
            file_type = "pdf"

        fetched_at    = datetime.now(timezone.utc).isoformat()
        metadata_hash = _canonical_hash(circular_id, document_url, title, issue_date)

        return {
            "source":            "NSE",
            "circular_id":       circular_id,
            "document_url":      document_url,
            "title":             title,
            "department":        department,
            "category":          category,
            "issue_date":        issue_date,
            "file_type":         file_type,
            "fetched_at":        fetched_at,
            "remote_updated_at": None,
            "metadata_hash":     metadata_hash,
            "raw_payload":       json.dumps(rec, ensure_ascii=False),
        }
 
