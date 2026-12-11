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
import re
import time
from datetime import datetime, timezone, timedelta

import requests

from ingestion.crawlers.base_crawler import BaseCrawler
import config.settings as settings_module
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

# New RegSignal API endpoints for SEBI
# Updated to match the working API endpoints
_SEBI_CIRCULARS_PATH = "/api/enforcement_crawler/sebi/circular"
_SEBI_MASTER_PATH = "/api/enforcement_crawler/sebi/master-circular"
_SEBI_HEALTH_PATH = "/api/enforcement_crawler/sebi/health"
_SEBI_INFO_PATH = "/api/enforcement_crawler/sebi/info"

def _build_session() -> requests.Session:
    """Create a requests.Session pre-configured with proxy and auth headers."""
    session = requests.Session()
    proxies = settings.regtech_proxy_dict
    if proxies:
        # Store proxies for selective application per request
        session.proxies.update(proxies)
        logger.info(f"RegTechSebiCrawler: using proxy {proxies}")
    elif proxy_url := getattr(settings_module, "CORPORATE_PROXY_URL", ""):
        session.proxies.update(dict.fromkeys(("http", "https"), proxy_url))
        logger.info("RegTechSebiCrawler: using default corporate proxy")

    # Add cookies and User-Agent to match curl command
    # These headers are critical for authentication
    session.headers.update({
        "User-Agent": "curl/7.61.1",
        "Cookie": "_abck=13C3F5C1A467199AF9C83F13690C0735~-1~YAAQJmfRF2Lk8OmgAQAAxmnrChBikUQBc+GyRSAjiF45jJ14sQyYEtP0rwD/VJgT5P5dqR4rNR7+QFEqlOAyQAXp4l/YfMPCSklYGFOE1pdTc/o9Jl2Xr7updvnLO7kvV7gEWjwepAUQ0A1LOzwnQTfEksAKMns+U+AOt5aEFprkxKlvbuUZm2rNlFSBpMIGMvOcctGkckC4o2ATnbwgSTEs52FDUxScSepSP67TAZ8H7UXALwdMEhirIlDtCZnMQYa0498VBFqfDoE/QY6d/ZvfWW6/x0DE0DsZphCQLFz+d6lQjf2FKmX15T5p/3oGBbnK5w4U7uhejnmbFH0FMWhmkyTIPohOqAh5+ov8IBTK+XoAy8jLibYUnXDLVt0UaNkkFKMnqZRfA6D3urw0jskPDy0bnl7SK0Z81VYuUp1hjk42xovfsv09Q+N7uAiY71BL3/pLZ3HFGyq8pBsknG5eDyYY~-1~-1~-1~-1~-1; ak_bmsc=44567B3AB4259A1FED4243405F7EDAA9~000000000000000000000000000000~YAAQJmfRF2Pk8OmgAQAAxmnrCgFjfmWjNalo7bDP/FAxDIxaEJPYsbxUkj2TeXVQmBkA5zJBPyuRy/XdPCdCrzLQKhSio9aTB1mgrGAT3spTb1FFu7GVosva3A0YiGqzZbRv2uw2RowbdJbapPcP7BRxgrBEK5QIiEn3VgO0RAHVrDjzUCx9CX851FKw84pe+LFzuwZegRwtFRW5jj6wLrIHpvAVV3m2fIRBI+LSbNRUyyd7jtL+q0D2jWdY+drfVtu8LvOV9TiL4tbSOAfuer/aF/xicR52onFMb+uRcdQ3WTkILrLR6NHdoYtI2JHu17SNh1+GkYyjr9V6HG+2hrAdmco3imWN4+auqBLH+g==; bm_sv=DE1EE7AFFEA8897215B2DD636FC28CF1~YAAQJmfRF0b28OmgAQAA5sXrCgEeGrc5uh/yoCscIaMeAV1v7pWRTiKiiBazdnX/77c7AlLf3iYd9Ntc0iMM+cDbDyCEhbU+d6iX/jJymTozeHF6/OreCSAW2p1/glHmKrhpRwA3T1kivAbJuqftdH1qzaH2TdeMEf3tvzZ9Q2ogJmAKsHEPg/+UPo2xcFk8zU+ic5sIWzeoVdFx7XGtChq5birCIUJJV6Lx4cG7nH2C8DNYRf7W5gDgQcq2tXLXKWU=~1; bm_sz=2E93DD1FEDF753572727355563E3771B~YAAQJmfRF2Tk8OmgAQAAxmnrCgG6uB/jDJn098kos3gGV+XOXVVvtTHXtei9UIvY3wayYvs1FzrgnAM5XldxpWZBq/KO3JDT4zQztGGHuivu6rkFkJ41nG7tLwkESM29vWXnLIx9gOSt1gMe+NsmhnlT8652RDOJmtQ7ReEeUnVrb6f2DYX1zqMCf9oAQ/pWR3iXLoI8PsCERaIoyS4CCjqy6DA2o9/j+4oXnPdtyLAhqCWvVF6OS/hWYQpxGCIBsj9C1T7COjTfPE3ovwz1kBtyDaCG4Ie463E95b5F9EQBxEmTxxmRGBvQ8e5r3tXLCSAfunH2BWRoOj1iVcNivGvVuTybc9kAhl9zz0Rp~3290418~4470066"
    })

    return session


def _canonical_hash(*parts: str) -> str:
    """Deterministic sha256 hash of the given string parts (joined by '|')."""
    raw = "|".join(p or "" for p in parts)
    return hashlib.sha256(raw.encode()).hexdigest()


def _norm_date(date_str: str) -> str:
    """
    Normalise a date string to YYYYMMDD.

    Accepts DD-MM-YYYY, YYYY-MM-DD, YYYYMMDD, and "Mon DD, YYYY" format.
    Returns the input unchanged if it cannot be parsed (rather than crashing the whole batch).
    """
    if not date_str:
        return ""

    date_str = date_str.strip()

    # Try common formats
    for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%Y%m%d"):
        try:
            return datetime.strptime(date_str, fmt).strftime("%Y%m%d")
        except ValueError:
            continue

    # Try "Mon DD, YYYY" format (e.g., "Dec 28, 2023")
    try:
        # Parse with flexible month name (3 letters)
        parsed = datetime.strptime(date_str, "%b %d, %Y")
        return parsed.strftime("%Y%m%d")
    except ValueError:
        pass

    logger.warning(f"RegTechSebiCrawler: could not parse date '{date_str}'")
    return date_str


def sebi_circular_no(record: dict) -> str:
    """Read the official number from a crawl record or an Oracle staging row."""
    raw = record.get("raw_payload")
    payload = raw if isinstance(raw, dict) else record
    number = str(record.get("circular_no") or payload.get("circular_no") or "").strip()
    if number:
        return number

    # The direct crawler and some older feeds use the official number as the ID.
    for value in (record.get("circular_id"), payload.get("notice_number")):
        identifier = str(value or "").strip()
        if re.fullmatch(r"(?:SEBI/)?HO/[A-Z0-9()./\-]+", identifier, re.IGNORECASE):
            return identifier
    return ""


class RegTechSebiCrawler(BaseCrawler):
    """
    SEBI metadata crawler backed by the RegSignal proxy API.
    """

    def __init__(self, sub_source: str = "master", *, raise_on_error: bool = False):
        self._sub_source = sub_source
        self._session = _build_session()
        self._base_url = settings.regtech_api_base_url.rstrip("/")
        self._token = settings.regtech_api_token
        self._timeout = settings.regtech_api_timeout
        self._raise_on_error = raise_on_error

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
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "User-Agent": "curl/7.61.1"
        }

        # Build payload with date parameters
        payload = {
            "from_date": from_date,
            "to_date": to_date,
        }

        logger.info(f"RegTechSebiCrawler[{self._sub_source}]: POST {url}  range={from_date}->{to_date}")

        # Retry logic for API calls
        response = None
        last_exception = None
        
        for attempt in range(1, 4):  # Retry up to 3 times
            try:
                # Build request kwargs, conditionally adding proxies and SSL verification
                request_kwargs = {
                    "url": url,
                    "headers": headers,
                    "json": payload,
                    "timeout": 120,  # Increased timeout for API calls (2 minutes)
                    "verify": False  # Disable SSL verification to match curl
                }

                # Apply proxy settings
                if self._session.proxies and not settings.should_bypass_proxy(url):
                    request_kwargs["proxies"] = self._session.proxies
                else:
                    request_kwargs["proxies"] = None

                # Use a fresh session for this request to avoid any session-related issues
                session = requests.Session()
                session.proxies = request_kwargs.get("proxies", None)
                response = session.post(**request_kwargs)
                response.raise_for_status()
                last_exception = None
                break  # Success, exit retry loop
            except requests.RequestException as exc:
                last_exception = exc
                if attempt < 3:
                    logger.warning(f"RegTechSebiCrawler[{self._sub_source}]: Attempt {attempt} failed, retrying... Error: {exc}")
                    import time
                    # Increased delay: 60s between attempts to avoid rate limiting
                    time.sleep(60)
                continue

        if last_exception:
            logger.error(f"RegTechSebiCrawler[{self._sub_source}]: All {3} attempts failed — {last_exception}")
            if self._raise_on_error:
                raise last_exception
            return []

        # Fallback: Try direct connection if proxy failed and we're not already using direct connection
        if (self._session.proxies and not settings.should_bypass_proxy(url) and
            "ProxyError" in str(last_exception) or "RemoteDisconnected" in str(last_exception)):
            logger.info(f"RegTechSebiCrawler[{self._sub_source}]: Proxy failed, attempting direct connection...")
            fallback_exception = None
            for attempt in range(1, 4):  # Retry up to 3 times for fallback too
                try:
                    request_kwargs["proxies"] = None
                    request_kwargs["timeout"] = 120  # Increased timeout for fallback (2 minutes)
                    response = self._session.post(**request_kwargs)
                    response.raise_for_status()
                    logger.warning(f"RegTechSebiCrawler[{self._sub_source}]: Successfully used direct connection as fallback")
                    break  # Success, exit retry loop
                except requests.RequestException as fallback_exc:
                    fallback_exception = fallback_exc
                    if attempt < 3:
                        logger.warning(f"RegTechSebiCrawler[{self._sub_source}]: Fallback attempt {attempt} failed, retrying... Error: {fallback_exc}")
                        import time
                        time.sleep(60)  # 60s delay between fallback attempts
                    continue

            if fallback_exception:
                logger.error(f"RegTechSebiCrawler[{self._sub_source}]: Direct connection also failed after {3} attempts — {fallback_exception}")
                return []

        if response is None:
            logger.error(f"RegTechSebiCrawler[{self._sub_source}]: No response received after all attempts")
            if self._raise_on_error:
                raise RuntimeError("SEBI crawler did not receive a response")
            return []

        try:
            data = response.json()
        except ValueError as exc:
            logger.error(f"RegTechSebiCrawler[{self._sub_source}]: JSON decode error — {exc}")
            if self._raise_on_error:
                raise
            return []

        raw_records = data.get("records") if isinstance(data, dict) else None
        if not isinstance(raw_records, list):
            logger.error("RegTechSebiCrawler[%s]: response is missing a records list", self._sub_source)
            if self._raise_on_error:
                raise ValueError("SEBI crawler response is missing a records list")
            return []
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
        if self._raise_on_error and len(canonical) != len(raw_records):
            raise ValueError(f"SEBI crawler rejected {len(raw_records) - len(canonical)} records")
        return canonical

    def fetch_metadata_range(self, start_date: str, end_date: str, chunk_days: int = 30) -> list:
        """
        Fetch a large date range by splitting it into chunk_days-sized
        windows and calling fetch_metadata() per window, merging results.

        Use this for historical backfill instead of one giant call — smaller
        windows are less likely to time out or trip the API mid-request.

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
        from datetime import datetime as dt, timedelta

        start = dt.strptime(start_date, "%d-%m-%Y").date()
        end = dt.strptime(end_date, "%d-%m-%Y").date()

        all_records: list = []
        current = start
        while current <= end:
            chunk_end = min(current + timedelta(days=chunk_days - 1), end)
            f = current.strftime("%d-%m-%Y")
            t = chunk_end.strftime("%d-%m-%Y")

            records = self.fetch_metadata(f, t)
            all_records.extend(records)
            logger.info(
                f"RegTechSebiCrawler[{self._sub_source}]: chunk {f}->{t}: {len(records)} records"
            )

            current = chunk_end + timedelta(days=1)

        logger.info(
            f"RegTechSebiCrawler[{self._sub_source}]: total {len(all_records)} records "
            f"for range {start_date}->{end_date}"
        )
        return all_records

    # ── Private helpers ───────────────────────────────────────────────────

    def _normalise(self, rec: dict) -> dict | None:
        """Map a RegSignal-normalised SEBI record to the canonical metadata shape."""

        document_url = (
            rec.get("download_url")
            or rec.get("pdf_url")
            or rec.get("document_url")
            or rec.get("html_url")
            or ""
        ).strip()

        if not document_url:
            logger.warning(
                f"SEBI: record has no download_url -- "
                f"{rec.get('circular_id')!r}"
            )
            return None

        circular_id = str(
            rec.get("circular_id")
            or rec.get("notice_number")
            or document_url
        ).strip()

        circular_no = sebi_circular_no(rec)

        title = (
            rec.get("title")
            or rec.get("subject")
            or circular_no
            or ""
        ).strip()

        department = (
            rec.get("department")
            or rec.get("abbreviation")
            or ""
        ).strip()
        category = (
            rec.get("category")
            or self._sub_source.capitalize()
            or ""
        ).strip()
        issue_date_raw = (
            rec.get("issue_date")
            or rec.get("date")
            or ""
        ).strip()
        issue_date = _norm_date(issue_date_raw)
        url_lower = document_url.lower().split("?")[0]

        if url_lower.endswith(".zip"):
            file_type = "zip"
        elif url_lower.endswith(".pdf"):
            file_type = "pdf"
        else:
            file_type = "html"

        fetched_at    = datetime.now(timezone.utc).isoformat()

        metadata_hash = _canonical_hash(
            circular_id,
            circular_no,
            document_url,
            title,
            issue_date
        )

        return {
            "source":            "SEBI",
            "circular_id":       circular_id,
            "circular_no":       circular_no,
            "document_url":      document_url,
            "html_url":          rec.get("html_url") or "",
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
