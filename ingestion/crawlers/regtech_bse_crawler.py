"""
app/ingestion/crawlers/regtech_bse_crawler.py

Fetches BSE circular metadata via the RegSignal API
(POST /api/regsignal/bse/circular) instead of hitting bseindia.com directly.

RegSignal BSE response envelope:
    {
        "source": "bse",
        "url": "...",
        "filters_applied": {...},
        "count": N,
        "records": [
            {
                "notice_number": "20260313-59",
                "subject":       "Suspension of Trading in ...",
                "segment":       "Debt",
                "category":      "Corporate Actions",
                "department":    "Listing Operations",
                "pdf_url":       "https://www.bseindia.com/.../20260313-59.pdf",
                "date":          "2026-03-13",
                "type":          "BSE Circular"
            },
            ...
        ]
    }

RegSignal BSE request requires: start_date, end_date, segment, category,
department (all required — empty string = any).  We iterate over a useful
set of (segment, category, department) combinations to get broad coverage,
or pass empty strings to get all circulars when the API supports it.

Proxy support
─────────────
Identical to RegTechNSECrawler — see settings.regtech_proxy_dict.

Date format accepted by this crawler: DD-MM-YYYY or YYYY-MM-DD.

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

_BSE_PATH = "/api/enforcement_crawler/bse/circular"


def _build_session() -> requests.Session:
    """Create a requests.Session pre-configured with proxy settings and live Akamai cookies."""
    session = requests.Session()
    session.headers.update({"User-Agent": settings.user_agent})

    proxies = settings.regtech_proxy_dict
    if proxies:
        session.proxies.update(proxies)
        logger.info(f"RegTechBSECrawler: using proxy {proxies}")

    # WARMUP: hit the base host first to acquire fresh Akamai cookies.
    # Do NOT set a static Cookie header here — Akamai cookies expire in
    # minutes, so anything hardcoded from settings.regtech_api_cookie
    # would go stale almost immediately and cause hangs/timeouts.
    try:
        session.get(settings.regtech_api_base_url, timeout=15)
    except requests.RequestException as exc:
        logger.warning(f"RegTechBSECrawler: warmup request failed — {exc}")

    return session


def _canonical_hash(*parts: str) -> str:
    """Deterministic sha256 of the given string parts (joined by '|')."""
    raw = "|".join(p or "" for p in parts)
    return hashlib.sha256(raw.encode()).hexdigest()


def _norm_date(date_str: str) -> str:
    """
    Normalise a date string to YYYYMMDD.

    Accepts YYYY-MM-DD, DD-MM-YYYY, YYYYMMDD.
    Returns the input unchanged if it cannot be parsed.
    """
    if not date_str:
        return ""
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%Y%m%d"):
        try:
            return datetime.strptime(date_str.strip(), fmt).strftime("%Y%m%d")
        except ValueError:
            continue
    logger.warning(f"RegTechBSECrawler: could not parse date '{date_str}'")
    return date_str


def _to_regsignal_date(date_str: str) -> str:
    """
    Convert YYYYMMDD or DD-MM-YYYY → DD-MM-YYYY (the format RegSignal BSE prefers).
    """
    if not date_str:
        return ""
    for fmt in ("%Y%m%d", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(date_str.strip(), fmt).strftime("%d-%m-%Y")
        except ValueError:
            continue
    return date_str


class RegTechBSECrawler(BaseCrawler):
    """
    BSE circular metadata crawler backed by the RegSignal proxy API.

    The RegSignal BSE endpoint requires ``segment``, ``category``, and
    ``department`` parameters alongside the date range.  Passing empty strings
    for all three returns all available circulars (the service treats empty as
    "no filter"), which is the default behaviour of this crawler.  You can
    narrow the request by supplying a non-empty *filter_combos* list in the
    constructor if desired.

    Usage
    -----
    crawler = RegTechBSECrawler()
    records = crawler.fetch_metadata("01-03-2026", "31-03-2026")

    For a large historical range (e.g. settings.bse_historical_from_date
    through today), use fetch_metadata_range() instead — it chunks the
    range into smaller windows so a single failure doesn't cost the whole
    backfill and requests are less likely to time out or trip Akamai.
    """

    def __init__(self, filter_combos: list | None = None):
        """
        Parameters
        ----------
        filter_combos : list[dict] | None
            Optional list of {"segment": ..., "category": ..., "department": ...}
            dicts.  Each combo triggers a separate API call; results are merged
            and de-duplicated by ``notice_number``.  When None (default), a
            single call with all-empty filters is made (broadest coverage).
        """
        self._session = _build_session()
        self._base_url = settings.regtech_api_base_url.rstrip("/")
        self._token = settings.regtech_api_token
        self._timeout = settings.regtech_api_timeout
        # Default: single broadest-possible call
        self._filter_combos: list = filter_combos or [
            {"segment": "", "category": "", "department": ""}
        ]

    # ── BaseCrawler interface ─────────────────────────────────────────────

    def fetch_metadata(self, from_date: str, to_date: str) -> list:
        """
        Fetch BSE circulars for *from_date* → *to_date* from RegSignal.

        Parameters
        ----------
        from_date / to_date : str
            DD-MM-YYYY, YYYY-MM-DD, or YYYYMMDD.

        Returns
        -------
        list[dict]  Canonical metadata records, de-duplicated by circular_id.
        """
        api_from = _to_regsignal_date(from_date)
        api_to = _to_regsignal_date(to_date)

        seen_ids: set = set()
        canonical: list = []

        for combo in self._filter_combos:
            records = self._fetch_one(api_from, api_to, combo)
            for rec in records:
                result = self._normalise(rec)
                if result is None:
                    continue
                cid = result["circular_id"]
                if cid in seen_ids:
                    logger.debug(f"BSE: dedup skip {cid!r}")
                    continue
                seen_ids.add(cid)
                canonical.append(result)

        logger.info(
            f"RegTechBSECrawler: {len(canonical)} unique records "
            f"for {api_from}->{api_to}"
        )
        return canonical

    def fetch_metadata_range(self, start_date: str, end_date: str, chunk_days: int = 30) -> list:
        """
        Fetch a large date range by splitting it into chunk_days-sized
        windows and calling fetch_metadata() per window, merging results.

        Use this for historical backfill (e.g. settings.bse_historical_from_date
        -> today) instead of one giant call — smaller windows are less
        likely to time out or trip Akamai mid-request, and a failed window
        only costs that window, not the whole range. Dedup is handled per
        chunk by fetch_metadata(); if the same circular_id ever appears in
        two different chunks it will simply be upserted twice by the
        repository rather than duplicated in-memory here.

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
                        f"RegTechBSECrawler: chunk {f}->{t}: {len(records)} records "
                        f"(attempt {attempt})"
                    )
                    break
                except Exception as exc:
                    logger.error(
                        f"RegTechBSECrawler: chunk {f}->{t} failed "
                        f"(attempt {attempt}/3) — {exc}"
                    )
                    if attempt == 3:
                        logger.error(f"RegTechBSECrawler: chunk {f}->{t} giving up after 3 attempts")

            current = chunk_end + timedelta(days=1)

        return all_records

    # ── Private helpers ───────────────────────────────────────────────────

    def _fetch_one(self, api_from: str, api_to: str, combo: dict) -> list:
        """Single RegSignal API call for one filter combination."""
        url = f"{self._base_url}{_BSE_PATH}"
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        payload = {
            "start_date": api_from,
            "end_date":   api_to,
        }
        if combo.get("segment"): payload["segment"] = combo["segment"]
        if combo.get("category"): payload["category"] = combo["category"]
        if combo.get("department"): payload["department"] = combo["department"]

        logger.info(
            f"RegTechBSECrawler: POST {url}  "
            f"range={api_from}->{api_to}  combo={combo}"
        )
        try:
            response = self._session.post(
                url, json=payload, headers=headers, timeout=self._timeout
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.error(f"RegTechBSECrawler: request failed — {exc}")
            if hasattr(exc, "response") and exc.response is not None:
                logger.error(f"Response body: {exc.response.text[:1000]}")
            return []

        try:
            data = response.json()
        except ValueError as exc:
            logger.error(f"RegTechBSECrawler: JSON decode error — {exc}")
            return []

        raw = data.get("records", [])
        logger.info(
            f"RegTechBSECrawler: {len(raw)} raw records  combo={combo}"
        )
        return raw

    def _normalise(self, rec: dict) -> dict | None:
        """
        Map a raw RegSignal BSE record to the canonical metadata shape.

        Returns None for records that have no downloadable PDF URL.
        """
        circular_id = (rec.get("notice_number") or "").strip()
        document_url = (rec.get("download_url") or rec.get("pdf_url") or "").strip()

        if not document_url:
            logger.warning(
                f"BSE: record has no download_url/pdf_url! Keys available: {list(rec.keys())}"
            )
            return None

        if not circular_id:
            # Fall back to URL fragment as stable identifier
            circular_id = document_url

        title = (rec.get("subject") or "").strip()
        department = (rec.get("department") or "").strip()
        category = (rec.get("category") or "").strip()
        issue_date_raw = (rec.get("date") or "").strip()
        issue_date = _norm_date(issue_date_raw)

        fetched_at = datetime.now(timezone.utc).isoformat()
        metadata_hash = _canonical_hash(circular_id, document_url, title, issue_date)

        return {
            "source":            "BSE",
            "circular_id":       circular_id,
            "document_url":      document_url,
            "title":             title,
            "department":        department,
            "category":          category,
            "issue_date":        issue_date,          # YYYYMMDD
            "file_type":         "pdf",               # RegSignal BSE always returns PDF URLs
            "fetched_at":        fetched_at,
            "remote_updated_at": None,                # BSE API does not expose this
            "metadata_hash":     metadata_hash,
            "raw_payload":       json.dumps(rec, ensure_ascii=False),
        }
 