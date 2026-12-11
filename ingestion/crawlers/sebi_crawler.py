"""
app/ingestion/crawlers/sebi_crawler.py

Direct crawler for SEBI Master Circulars (ssid=6) and regular Circulars
(ssid=7), ported from the standalone `merge/app/sebi` project. One
parametrized class handles both sub-sources (they differ only in the
`ssid`/label sent to SEBI's listing endpoint) — mirrors NSECrawler's
"direct" style: iterate departments, paginate each department's listing,
then fetch + parse each detail page (SEBI circular numbers live inside the
linked PDF, not the HTML, so the PDF's first few pages are scanned for the
"HO/..." pattern).

Rate-limited by design (one HTTP round-trip per department per page, plus
one detail-page fetch + one PDF fetch per circular) — a full crawl across
all 11 departments can take several minutes; use `limit` in the ingestion
service to bound how many circulars actually get processed per run.
"""
import io
import re
from datetime import date, datetime
from html import unescape
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

import pdfplumber
import requests
from bs4 import BeautifulSoup

from config.regulations_settings import SEBI_BASE_URL, SEBI_LISTING_URL
from ingestion.crawlers.base_crawler import BaseCrawler
from utils.logger import get_logger

logger = get_logger(__name__)

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/137.0 Safari/537.36"
)

# dept_id -> department name; -1 is the "SEBI" catch-all pass.
_SEBI_DEPARTMENTS = {
    75: "AIF & Foreign Portfolio Investors Department",
    1: "Corporation Finance Department",
    3: "Department of Economic and Policy Analysis",
    64: "Department of Debt and Hybrid Securities",
    6: "Enforcement Department",
    35: "Information Technology Department",
    9: "Investment Management Department",
    14: "Market Intermediaries Regulation and Supervision Department",
    15: "Market Regulation Department",
    19: "Office of Investor Assistance and Education",
    -1: "SEBI",
}

# (ssid, sText, ssText, category_label) per sub-source
_SUB_SOURCE_CONFIG = {
    "master": {"ssid": "6", "ssText": "Master Circulars", "category": "Master Circulars"},
    "circulars": {"ssid": "7", "ssText": "Circulars", "category": "Circulars"},
}


class SebiCrawler(BaseCrawler):
    """Crawls SEBI's listing page for one sub-source ("master" or "circulars")."""

    def __init__(self, sub_source: str = "master", *, raise_on_error: bool = False):
        if sub_source not in _SUB_SOURCE_CONFIG:
            raise ValueError(f"sub_source must be 'master' or 'circulars', got {sub_source!r}")
        self._sub_source = sub_source
        self._raise_on_error = raise_on_error
        self._cfg = _SUB_SOURCE_CONFIG[sub_source]
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": _USER_AGENT})

    def fetch_metadata(self, from_date: str, to_date: str) -> list[dict]:
        """Fetch SEBI circulars for *from_date* -> *to_date* (DD-MM-YYYY,
        matching NSE's direct-crawler date convention)."""
        try:
            from_d = datetime.strptime(from_date, "%d-%m-%Y").date()
            to_d = datetime.strptime(to_date, "%d-%m-%Y").date()
        except ValueError:
            logger.error(f"SebiCrawler: could not parse date range {from_date!r}..{to_date!r}")
            if self._raise_on_error:
                raise
            return []

        logger.info(f"SebiCrawler[{self._sub_source}]: crawl start from={from_d} to={to_d}")

        all_rows: list[tuple] = []
        for dept_id, dept_name in _SEBI_DEPARTMENTS.items():
            try:
                dept_rows = self._fetch_all_listing_rows(from_d, to_d, dept_id, dept_name)
                all_rows.extend(dept_rows)
                logger.info(f"SebiCrawler[{self._sub_source}]: {dept_name} -> {len(dept_rows)} rows")
            except Exception as exc:
                logger.error(f"SebiCrawler[{self._sub_source}]: listing error dept_id={dept_id}: {exc}")
                if self._raise_on_error:
                    raise

        in_range = [row for row in all_rows if from_d <= row[0] <= to_d]
        logger.info(f"SebiCrawler[{self._sub_source}]: {len(in_range)} row(s) in range")

        canonical: list[dict] = []
        seen_urls: set[str] = set()
        for issue_date, title, detail_url, dept_name in in_range:
            if detail_url in seen_urls:
                continue
            seen_urls.add(detail_url)

            try:
                detail_html = self._fetch_detail_page(detail_url)
                record = self._parse_detail_page(detail_url, issue_date, title, detail_html, dept_name)
                if record:
                    canonical.append(record)
            except Exception as exc:
                logger.error(f"SebiCrawler[{self._sub_source}]: detail error {detail_url}: {exc}")
                if self._raise_on_error:
                    raise

        logger.info(f"SebiCrawler[{self._sub_source}]: {len(canonical)} canonical record(s)")
        return canonical

    # ── Listing pages ────────────────────────────────────────────────────────

    def _fetch_all_listing_rows(
        self, from_date: date, to_date: date, dept_id: int, dept_name: str
    ) -> list[tuple]:
        page_index = 1
        rows: list[tuple] = []
        seen_sigs: set[str] = set()

        while True:
            html = self._fetch_listing_page(from_date, to_date, page_index, dept_id)
            sig = self._page_signature(html)
            if not sig or sig in seen_sigs:
                break
            seen_sigs.add(sig)

            page_rows = self._parse_listing_rows(html)
            if not page_rows:
                break
            rows.extend([(*r, dept_name) for r in page_rows])

            if not self._has_next_page(html):
                break
            page_index += 1

        return rows

    def _build_listing_payload(self, from_date: date, to_date: date, page_index: int, dept_id: int) -> dict:
        payload = {
            "search": "",
            "fromDate": from_date.strftime("%d-%m-%Y"),
            "toDate": to_date.strftime("%d-%m-%Y"),
            "fromYear": "",
            "toYear": "",
            "deptId": str(dept_id),
            "sid": "1",
            "ssid": self._cfg["ssid"],
            "smid": "0",
            "ssidhidden": self._cfg["ssid"],
            "intmid": "-1",
            "sText": "Legal",
            "ssText": self._cfg["ssText"],
            "smText": "",
            "doDirect": "-1",
            "next": "s" if page_index == 1 else "n",
            "nextValue": "1" if page_index == 1 else str(page_index - 1),
        }
        return payload

    def _fetch_listing_page(self, from_date: date, to_date: date, page_index: int, dept_id: int) -> str:
        payload = urlencode(self._build_listing_payload(from_date, to_date, page_index, dept_id))
        headers = {
            "User-Agent": _USER_AGENT,
            "Referer": "https://www.sebi.gov.in/",
            "Content-Type": "application/x-www-form-urlencoded",
        }
        last_error = None
        for attempt in range(1, 4):
            try:
                resp = self._session.post(
                    SEBI_LISTING_URL, data=payload, headers=headers, timeout=300, verify=False
                )
                resp.raise_for_status()
                return resp.text
            except Exception as exc:
                last_error = exc
                if attempt >= 3:
                    break
        raise last_error

    def _parse_listing_rows(self, html: str) -> list[tuple]:
        soup = BeautifulSoup(html, "lxml")
        rows = []
        for tr in soup.find_all("tr"):
            tds = tr.find_all("td")
            if len(tds) < 2:
                continue
            a_tag = tds[1].find("a")
            if not a_tag or not a_tag.get("href"):
                continue
            raw_date = tds[0].get_text(strip=True)
            raw_title = a_tag.get("title") or a_tag.get_text(strip=True)
            href = a_tag["href"].strip()
            try:
                parsed_date = datetime.strptime(raw_date, "%b %d, %Y").date()
                rows.append((parsed_date, unescape(raw_title.strip()), urljoin(SEBI_BASE_URL, href)))
            except ValueError:
                continue
        return rows

    @staticmethod
    def _has_next_page(html: str) -> bool:
        return "title='Next'" in html or 'title="Next"' in html

    def _page_signature(self, html: str) -> str:
        rows = self._parse_listing_rows(html)
        if not rows:
            return ""
        return f"{rows[0][0]}|{rows[0][2]}|{rows[-1][0]}|{rows[-1][2]}|{len(rows)}"

    # ── Detail pages ─────────────────────────────────────────────────────────

    def _fetch_detail_page(self, detail_url: str) -> str:
        last_error = None
        for attempt in range(1, 4):
            try:
                resp = self._session.get(
                    detail_url, headers={"User-Agent": _USER_AGENT}, timeout=300, verify=False
                )
                resp.raise_for_status()
                return resp.text
            except Exception as exc:
                last_error = exc
                if attempt >= 3:
                    break
        raise last_error

    def _parse_detail_page(
        self, detail_url: str, issue_date: date, title: str, html: str, dept_name: str
    ) -> dict | None:
        soup = BeautifulSoup(html, "lxml")
        pdf_url = self._extract_pdf_url(detail_url, html)

        document_number = None
        if pdf_url:
            try:
                resp = requests.get(pdf_url, headers={"User-Agent": _USER_AGENT}, timeout=60, verify=False)
                resp.raise_for_status()
                with pdfplumber.open(io.BytesIO(resp.content)) as pdf:
                    pdf_text = "\n".join(p.extract_text() or "" for p in pdf.pages[:5])
                m = re.search(r"((?:SEBI/)?HO/[A-Za-z0-9()./\-]+)", pdf_text, re.IGNORECASE)
                if m:
                    document_number = re.sub(r"\s+", " ", m.group(1).strip())
            except Exception as exc:
                logger.warning(f"SebiCrawler[{self._sub_source}]: PDF fetch/parse failed for {detail_url}: {exc}")

        circular_no = document_number or ""
        if not document_number:
            slug = urlparse(detail_url).path.rstrip("/").rsplit("/", 1)[-1] or "circular"
            document_number = f"SEBI_{self._sub_source.upper()}::{slug[:64].upper()}"

        document_url = pdf_url or detail_url
        file_type = "pdf" if pdf_url else "html"
        if not pdf_url:
            # No PDF found — fall back to indexing the detail page's own text
            # instead of dropping the circular; content extraction downstream
            # (ExtractionService) only supports pdf/docx/xls/html, so mark it
            # html and let HtmlExtractor handle it.
            file_type = "html"

        metadata_hash = f"{document_number}|{document_url}|{title}|{issue_date.strftime('%Y%m%d')}"
        import hashlib
        metadata_hash = hashlib.sha256(metadata_hash.encode()).hexdigest()

        return {
            "source": "SEBI",
            "circular_id": document_number,
            "circular_no": circular_no,
            "document_url": document_url,
            "html_url": detail_url,
            "title": title,
            "department": dept_name,
            "category": self._cfg["category"],
            "issue_date": issue_date.strftime("%Y%m%d"),
            "file_type": file_type,
            "fetched_at": datetime.now().isoformat(),
            "remote_updated_at": None,
            "metadata_hash": metadata_hash,
            "raw_payload": None,
        }

    @staticmethod
    def _extract_pdf_url(detail_url: str, html: str) -> str | None:
        soup = BeautifulSoup(html, "lxml")

        iframe = soup.find("iframe")
        if iframe and iframe.get("src"):
            iframe_src = urljoin(detail_url, iframe["src"].strip())
            parsed = urlparse(iframe_src)
            if parsed.path.lower().endswith(".pdf"):
                return iframe_src
            file_param = parse_qs(parsed.query).get("file", [None])[0]
            if file_param:
                file_param = file_param.strip()
                return file_param if file_param.startswith(("http://", "https://")) else urljoin(
                    SEBI_BASE_URL, file_param
                )

        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if href.lower().endswith(".pdf"):
                return urljoin(detail_url, href)

        m = re.search(r'<iframe[^>]+src=["\']([^"\']+)["\']', html, re.IGNORECASE | re.DOTALL)
        if m:
            iframe_src = urljoin(detail_url, m.group(1).strip())
            parsed = urlparse(iframe_src)
            if parsed.path.lower().endswith(".pdf"):
                return iframe_src
            file_param = parse_qs(parsed.query).get("file", [None])[0]
            if file_param:
                file_param = file_param.strip()
                return file_param if file_param.startswith(("http://", "https://")) else urljoin(
                    SEBI_BASE_URL, file_param
                )

        return None
