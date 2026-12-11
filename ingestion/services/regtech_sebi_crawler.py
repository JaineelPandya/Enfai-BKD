"""
app/ingestion/crawlers/regtech_sebi_crawler.py

Fetches SEBI circular metadata via the RegSignal API
(POST /api/regsignal/sebi/circulars) instead of hitting sebi.gov.in
directly.

Proxy support
─────────────
If any REGTECH_API_PROXY* env vars are set (see settings.regtech_proxy_dict),
the requests.Session is configured to route through that proxy.
"""
import hashlib
import json
from datetime import datetime, timezone

import requests

from ingestion.crawlers.base_crawler import BaseCrawler
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

# New RegSignal API endpoints for SEBI
_SEBI_CIRCULARS_PATH = "/enforcement-crawl/sebi/circular"
_SEBI_MASTER_PATH = "/enforcement-crawl/sebi/master-circular"
_SEBI_HEALTH_PATH = "/enforcement-crawl/sebi/health"
_SEBI_INFO_PATH = "/enforcement-crawl/sebi/info"


def _build_session() -> requests.Session:
    """Create a requests.Session pre-configured with proxy and auth headers."""
    session = requests.Session()
    proxies = settings.regtech_proxy_dict
    if proxies:
        session.proxies.update(proxies)
        logger.info(f"RegTechSebiCrawler: using proxy {proxies}")
    return session


def _canonical_hash(*parts: str) -> str:
    """Deterministic sha256 hash of the given string parts (joined by '|')."""
    raw = "|".join(p or "" for p in parts)
    return hashlib.sha256(raw.encode()).hexdigest()


def _norm_date(date_str: str) -> str:
    """
    Normalise a date string to YYYYMMDD.
    """
    if not date_str:
        return ""
    for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%Y%m%d"):
        try:
            return datetime.strptime(date_str.strip(), fmt).strftime("%Y%m%d")
        except ValueError:
            continue
    logger.warning(f"RegTechSebiCrawler: could not parse date '{date_str}'")
    return date_str


class RegTechSebiCrawler(BaseCrawler):
    """
    SEBI metadata crawler backed by the RegSignal proxy API.
    """

    def __init__(self, sub_source: str = "master"):
        self._sub_source = sub_source
        self._session = _build_session()
        self._base_url = settings.regtech_api_base_url.rstrip("/")
        self._token = settings.regtech_api_token
        self._timeout = settings.regtech_api_timeout

    # ── BaseCrawler interface ─────────────────────────────────────────────

    def fetch_metadata(self, from_date: str, to_date: str) -> list:
        """
        Fetch SEBI circulars for *from_date* → *to_date* from RegSignal.
        Uses the new enforcement_crawl endpoints.
        """
        # Select the appropriate endpoint based on sub_source
        if self._sub_source == "master":
            path = _SEBI_MASTER_PATH
        else:
            path = _SEBI_CIRCULARS_PATH

        url = f"{self._base_url}{path}"
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        payload = {
            "from_date": from_date,
            "to_date": to_date,
        }

        logger.info(f"RegTechSebiCrawler[{self._sub_source}]: POST {url}  range={from_date}->{to_date}")
        try:
            response = self._session.post(
                url, json=payload, headers=headers, timeout=self._timeout
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.error(f"RegTechSebiCrawler[{self._sub_source}]: request failed — {exc}")
            return []

        try:
            data = response.json()
        except ValueError as exc:
            logger.error(f"RegTechSebiCrawler[{self._sub_source}]: JSON decode error — {exc}")
            return []

        raw_records = data.get("records", [])
        logger.info(f"RegTechSebiCrawler[{self._sub_source}]: received {len(raw_records)} raw records")

        canonical = []
        for rec in raw_records:
            result = self._normalise(rec)
            if result is not None:
                canonical.append(result)

        logger.info(
            f"RegTechSebiCrawler[{self._sub_source}]: {len(canonical)} usable records "
            f"(filtered from {len(raw_records)} raw)"
        )
        return canonical

    # ── Private helpers ───────────────────────────────────────────────────

    def _normalise(self, rec: dict) -> dict | None:
        """
        Map a RegSignal-normalised SEBI record to the canonical metadata shape.
        """
        document_url = (rec.get("download_url") or rec.get("pdf_url") or rec.get("document_url") or "").strip()
        if not document_url:
            logger.warning(f"SEBI: record has no download_url -- {rec.get('circular_id')!r}")
            return None

        circular_id = (rec.get("circular_id") or rec.get("notice_number") or document_url).strip()
        title       = (rec.get("title")       or rec.get("subject") or "").strip()
        department  = (rec.get("department")  or "").strip()
        category    = (rec.get("category")    or self._sub_source.capitalize()).strip()

        issue_date_raw = (rec.get("issue_date") or rec.get("date") or "").strip()
        issue_date = _norm_date(issue_date_raw)

        url_lower = document_url.lower()
        if url_lower.endswith(".zip"):
            file_type = "zip"
        elif url_lower.endswith(".pdf"):
            file_type = "pdf"
        else:
            file_type = "html"

        fetched_at    = datetime.now(timezone.utc).isoformat()
        metadata_hash = _canonical_hash(circular_id, document_url, title, issue_date)

        return {
            "source":            "SEBI",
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
