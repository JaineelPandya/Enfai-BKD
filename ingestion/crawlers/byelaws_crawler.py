"""
app/ingestion/crawlers/byelaws_crawler.py

Direct crawler for NSE byelaws/regulations, ported from the standalone
`merge/app/ingestion` project. NSE's regulations page is a static listing
(a Drupal "tabs" component: entity tab -> category <h6> -> <a> links to
PDF/ZIP documents), not a date-range API — from_date/to_date are accepted
for BaseCrawler interface compatibility but unused; every crawl returns the
full current listing, and downstream dedup (CircularRepository.exists())
plus the metadata-hash upsert in ByelawsMetadataRepository correctly avoid
re-processing unchanged documents.
"""
import hashlib
import json
import re
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from config.regulations_settings import NSE_BYELAWS_HOMEPAGE_URL, NSE_BYELAWS_REGULATIONS_URL
from ingestion.crawlers.base_crawler import BaseCrawler
from utils.logger import get_logger

logger = get_logger(__name__)

_SUPPORTED_EXTENSIONS = (".pdf", ".zip")
_DEFAULT_CATEGORY = "General"
_TRAILING_EXTENSION_HINT_RE = re.compile(r"\s*\(\.\w+\)\s*$")
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
)


class ByelawsCrawler(BaseCrawler):
    """Crawls NSE's byelaws/regulations listing page (NSE, NSE Clearing,
    NSE International Exchange Ltd, NSE International Clearing Ltd)."""

    def __init__(self):
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": _USER_AGENT})

    def fetch_metadata(self, from_date: str, to_date: str) -> list[dict]:
        """Fetch NSE byelaws/regulations. ``from_date``/``to_date`` are
        accepted for interface compatibility but unused."""
        try:
            # NSE serves its bot-protection cookies from the homepage first.
            self._session.get(NSE_BYELAWS_HOMEPAGE_URL, timeout=20)
            response = self._session.get(NSE_BYELAWS_REGULATIONS_URL, timeout=20)
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.error(f"ByelawsCrawler: request failed — {exc}")
            return []

        soup = BeautifulSoup(response.text, "lxml")
        links = self._extract_links(soup, NSE_BYELAWS_REGULATIONS_URL)
        logger.info(f"ByelawsCrawler: extracted {len(links)} regulation link(s)")

        return [self._to_canonical(link) for link in links]

    # ── Page parsing ─────────────────────────────────────────────────────────

    def _extract_links(self, soup: BeautifulSoup, source_url: str) -> list[dict]:
        tab_links = soup.find_all(
            "a", attrs={"data-bs-toggle": "tab", "id": re.compile(r"^staticComponent-")}
        )
        panes = []
        for tab_link in tab_links:
            entity = tab_link["id"].removeprefix("staticComponent-").strip()
            href = tab_link.get("href", "")
            if not href.startswith("#"):
                continue
            pane = soup.find(id=href.lstrip("#"))
            if pane is not None:
                panes.append((entity, pane))
        if not panes:
            panes = [("NSE", soup)]

        links: list[dict] = []
        for entity, pane in panes:
            current_category = _DEFAULT_CATEGORY
            for element in pane.find_all(["h6", "a"]):
                if element.name == "h6":
                    text = element.get_text(strip=True)
                    if text:
                        current_category = text
                    continue

                href = element.get("href", "").strip()
                if not href or href.lower().startswith("javascript:"):
                    continue

                absolute_url = urljoin(source_url, href)
                extension = self._extension_of(absolute_url)
                if extension not in _SUPPORTED_EXTENSIONS:
                    continue

                raw_title = element.get_text(strip=True)
                title = _TRAILING_EXTENSION_HINT_RE.sub("", raw_title).strip() or raw_title

                links.append({
                    "entity": entity,
                    "category": current_category,
                    "title": title,
                    "document_url": absolute_url,
                    "file_type": extension.lstrip("."),
                })
        return links

    @staticmethod
    def _extension_of(url: str) -> str:
        path = urlparse(url).path
        if "." not in path:
            return ""
        return "." + path.rsplit(".", 1)[-1].lower()

    @staticmethod
    def _to_canonical(link: dict) -> dict:
        circular_id = hashlib.sha256(
            f"{link['entity']}|{link['category']}|{link['title']}|{link['document_url']}".encode()
        ).hexdigest()[:16]
        metadata_hash = hashlib.sha256(
            f"{circular_id}|{link['document_url']}|{link['title']}|".encode()
        ).hexdigest()
        return {
            "source": "BYELAWS",
            "circular_id": circular_id,
            "document_url": link["document_url"],
            "title": link["title"],
            "department": link["entity"],
            "category": link["category"],
            "issue_date": "",  # not available from this source
            "file_type": link["file_type"],
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "remote_updated_at": None,
            "metadata_hash": metadata_hash,
            "raw_payload": json.dumps(link, ensure_ascii=False),
        }
