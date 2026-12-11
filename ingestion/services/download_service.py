from pathlib import Path

from ingestion.downloaders.file_downloaders import FileDownloader
from config.settings import settings


class DownloadService:

    def __init__(self, download_dir=None):
        self.downloader = FileDownloader()
        self.download_dir = Path(settings.download_dir if download_dir is None else download_dir)

    def download_document(self, source_name, document_url, *, file_type=None):
        folder = self.download_dir / source_name.lower()
        return self.downloader.download(document_url, str(folder), file_type=file_type)
