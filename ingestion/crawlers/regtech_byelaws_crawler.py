"""
app/ingestion/crawlers/regtech_byelaws_crawler.py

Fetches NSE Byelaws metadata via the RegSignal API
(POST /api/regsignal/byelaws/circulars).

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

_BYELAWS_PATH = "/api/enforcement_crawler/nse/byelaws"


def _build_session() -> requests.Session:
    """Create a requests.Session pre-configured with proxy and auth headers."""
    session = requests.Session()
    session.headers.update({"User-Agent": settings.user_agent})

    proxies = settings.regtech_proxy_dict
    if proxies:
        session.proxies.update(proxies)
        logger.info(f"RegTechByelawsCrawler: using proxy {proxies}")

    # WARMUP: hit the base host first to acquire fresh cookies if needed
    try:
        session.get(settings.regtech_api_base_url, timeout=15, verify=False)
    except requests.RequestException as exc:
        logger.warning(f"RegTechByelawsCrawler: warmup request failed — {exc}")

    return session


class RegTechByelawsCrawler(BaseCrawler):
    """
    Byelaws metadata crawler backed by the RegSignal proxy API.
    """

    def __init__(self):
        self._session = _build_session()
        self._base_url = settings.regtech_api_base_url.rstrip("/")
        self._token = settings.regtech_api_token
        self._timeout = settings.regtech_api_timeout

    # ── BaseCrawler interface ─────────────────────────────────────────────

    def fetch_metadata(self, from_date: str, to_date: str) -> list:
        """
        Fetch Byelaws from RegSignal. Byelaws may not use dates, but they are passed.
        """
        url = f"{self._base_url}{_BYELAWS_PATH}"
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        payload = {
            "from_date": from_date,
            "to_date": to_date
        }

        logger.info(f"RegTechByelawsCrawler: POST {url}")
        try:
            response = self._session.post(
                url, json=payload, headers=headers, timeout=self._timeout, verify=False
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.error(f"RegTechByelawsCrawler: request failed — {exc}")
            return []

        try:
            data = response.json()
        except ValueError as exc:
            logger.error(f"RegTechByelawsCrawler: JSON decode error — {exc}")
            return []

        raw_records = data.get("records", [])
        logger.info(f"RegTechByelawsCrawler: received {len(raw_records)} raw records")

        canonical = []
        for rec in raw_records:
            result = self._normalise(rec)
            if result is not None:
                canonical.append(result)

        logger.info(
            f"RegTechByelawsCrawler: {len(canonical)} usable records "
            f"(filtered from {len(raw_records)} raw)"
        )
        return canonical

    # ── Private helpers ───────────────────────────────────────────────────

    def _normalise(self, rec: dict) -> dict | None:
        """
        Map a RegSignal-normalised Byelaws record to the canonical metadata shape.
        """
        document_url = (rec.get("download_url") or rec.get("document_url") or "").strip()
        if not document_url:
            logger.warning(f"BYELAWS: record has no document_url -- {rec.get('circular_id') or rec.get('title')!r}")
            return None

        title       = (rec.get("title")       or "").strip()
        department  = (rec.get("department")  or rec.get("entity") or "").strip()
        category    = (rec.get("category")    or "").strip()
        
        # generate circular_id if it's missing just like original byelaws_crawler
        raw_circular_id = (rec.get("circular_id") or "").strip()
        if raw_circular_id:
            circular_id = raw_circular_id
        else:
            circular_id = hashlib.sha256(
                f"{department}|{category}|{title}|{document_url}".encode()
            ).hexdigest()[:16]

        url_lower = document_url.lower()
        if url_lower.endswith(".zip"):
            file_type = "zip"
        elif url_lower.endswith(".pdf"):
            file_type = "pdf"
        else:
            file_type = (rec.get("file_type") or "pdf").lower()

        fetched_at    = datetime.now(timezone.utc).isoformat()
        metadata_hash = hashlib.sha256(
            f"{circular_id}|{document_url}|{title}|".encode()
        ).hexdigest()

        return {
            "source":            "BYELAWS",
            "circular_id":       circular_id,
            "document_url":      document_url,
            "title":             title,
            "department":        department,
            "category":          category,
            "issue_date":        "",
            "file_type":         file_type,
            "fetched_at":        fetched_at,
            "remote_updated_at": None,
            "metadata_hash":     metadata_hash,
            "raw_payload":       json.dumps(rec, ensure_ascii=False),
        }

if __name__ == "__main__":
    import os
    import sys
    # Add project root to python path so imports work when run directly
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    
    crawler = RegTechByelawsCrawler()
    print("Testing RegTechByelawsCrawler...")
    # Dates are required by the function signature, even if Byelaws ignores them
    results = crawler.fetch_metadata("01-01-2020", "31-12-2026")
    
    print(f"\nTotal records fetched: {len(results)}")
    if results:
        print("\nFirst record preview:")
        print(json.dumps(results[0], indent=2))
