from pathlib import Path

from ingestion.extractors.pdf_extractor import PdfExtractor
from ingestion.extractors.docx_extractor import DocxExtractor
from ingestion.extractors.excel_extractor import ExcelExtractor
from ingestion.extractors.html_extractor import HtmlExtractor
from utils.logger import get_logger

logger = get_logger(__name__)


class ExtractionService:

    def extract(self, file_path):
        extension = Path(file_path).suffix.lower()
        logger.info(f"Extracting File : {file_path}")

        if extension == ".pdf":
            return PdfExtractor.extract(file_path)
        if extension == ".docx":
            return DocxExtractor.extract(file_path)
        if extension in [".xls", ".xlsx"]:
            return ExcelExtractor.extract(file_path)
        if extension in [".html", ".htm"]:
            return HtmlExtractor.extract(file_path)

        logger.warning(f"Unsupported File Type : {file_path}")
        return ""
