from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse
import time

import requests
from requests.exceptions import RequestException, Timeout, ConnectionError

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

# BUG FIX: previously only sent User-Agent on file downloads. BSE's and
# NSE's own JSON listing APIs are documented (see regtech_sample's
# app/services/{bse,nse}/service.py) to reject requests that don't carry a
# matching Referer/Origin -- their static file hosts (bseindia.com/downloads,
# nsearchives.nseindia.com) enforce the same hotlink protection, which is
# why previously-fine-looking PDF URLs could still come back 403 with only
# a User-Agent set. Referer/Origin are now attached per-request based on the
# target host, mirroring what the scraping API already does for the JSON
# endpoints.
_DOMAIN_HEADERS = {
    "www.bseindia.com": {
        "Referer": "https://www.bseindia.com/markets/marketinfo/noticescirculars",
        "Origin": "https://www.bseindia.com",
    },
    "bseindia.com": {
        "Referer": "https://www.bseindia.com/markets/marketinfo/noticescirculars",
        "Origin": "https://www.bseindia.com",
    },
    "nsearchives.nseindia.com": {
        "Referer": "https://www.nseindia.com/",
        "Origin": "https://www.nseindia.com",
    },
    "www.nseindia.com": {
        "Referer": "https://www.nseindia.com/",
        "Origin": "https://www.nseindia.com",
    },
}


class FileDownloader:

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": settings.user_agent})
        proxies = settings.regtech_proxy_dict
        if proxies:
            self.session.proxies.update(proxies)
            logger.info(f"File Downloader: Using proxy settings {proxies}")

    def _get_timeout_for_host(self, host):
        """
        Return appropriate timeout based on host.
        NSE archives often have slower responses, so we use longer timeouts.
        """
        if "nsearchives.nseindia.com" in host:
            # Use a very large timeout for NSE archives to handle slow connections
            return 3600  # 1 hour timeout for NSE archives
        return settings.request_timeout

    def _retry_with_backoff(self, url, headers, timeout, max_retries=5, initial_delay=2):
        """
        Retry the download with exponential backoff for transient failures.
        Returns the response object on success.
        """
        last_exception = None

        for attempt in range(max_retries):
            try:
                # Configure SSL verification based on settings
                verify_setting = settings.regtech_proxy_ca_certs if settings.regtech_proxy_ca_certs else settings.regtech_proxy_verify_ssl
                response = self.session.get(
                    url, headers=headers, timeout=timeout, verify=verify_setting
                )
                response.raise_for_status()
                return response
            except (Timeout, ConnectionError) as exc:
                last_exception = exc
                delay = initial_delay * (2 ** attempt)  # Exponential backoff
                logger.warning(
                    f"Attempt {attempt + 1} failed for {url!r}: {exc}. "
                    f"Retrying in {delay} seconds..."
                )
                time.sleep(delay)
            except RequestException as exc:
                # For other request exceptions, don't retry
                last_exception = exc
                break

        # If we exhausted all retries, raise the last exception
        if last_exception:
            raise last_exception

    @staticmethod
    def destination(url, target_folder, *, file_type=None):
        name = Path(urlparse(url).path).name
        if file_type:
            suffix = f".{file_type}"
            stem = Path(name).stem if Path(name).suffix.lower() == suffix else name
            digest = sha256(url.encode()).hexdigest()[:16]
            name = f"{stem[:150] or 'document'}_{digest}{suffix}"
        return Path(target_folder) / (name if name not in ("", ".", "..") else "document.txt")

    def download(self, url, target_folder, *, file_type=None):
        Path(target_folder).mkdir(parents=True, exist_ok=True)

        host = urlparse(url).netloc.lower()
        extra_headers = _DOMAIN_HEADERS.get(host, {})

        try:
            timeout = self._get_timeout_for_host(host)
            logger.info(f"Downloading {url!r} with timeout={timeout}s, retries=5")
            response = self._retry_with_backoff(url, extra_headers, timeout)
            response.raise_for_status()
        except requests.HTTPError as exc:
            # Surface enough of the response to tell "blocked by the site"
            # (403/401, usually a header problem) apart from "this URL is
            # just bad/placeholder data from the upstream source" (404, or a
            # 200-with-HTML page instead of a real PDF/zip). Re-raised so
            # existing callers' try/except-per-record logic still treats
            # this as a normal per-record failure, not a crash.
            status = exc.response.status_code if exc.response is not None else "unknown"
            logger.error(
                f"Download failed ({status}) for url={url!r} host={host!r}: {exc}"
            )
            raise
        except (Timeout, ConnectionError) as exc:
            logger.error(
                f"Connection timeout/failed for url={url!r} host={host!r}: {exc}"
            )
            raise

        content_type = response.headers.get("Content-Type", "")
        if file_type != "html" and "text/html" in content_type.lower():
            # The request "succeeded" (200) but the URL doesn't actually
            # point at a document -- almost always means the URL itself is
            # bad (redirected to an error/login page, or garbage upstream
            # data like a malformed FileName). Fail loudly here instead of
            # silently writing an HTML error page to disk as if it were a
            # PDF.
            raise ValueError(
                f"Expected a document but got HTML for url={url!r} "
                f"(likely a bad/placeholder URL from the upstream source)"
            )

        if file_type == "pdf" and b"%PDF-" not in response.content[:1024]:
            raise ValueError(f"Invalid PDF response for {url!r}")
        if file_type and not response.content.strip():
            raise ValueError(f"Empty download for {url!r}")

        file_path = self.destination(url, target_folder, file_type=file_type)
        with NamedTemporaryFile(dir=file_path.parent, delete=False) as file:
            temp_path = Path(file.name)
            try:
                file.write(response.content)
                file.close()
                temp_path.replace(file_path)
            finally:
                temp_path.unlink(missing_ok=True)

        logger.info(f"Downloaded {file_path} ({file_path.stat().st_size} bytes)")

        return str(file_path)
