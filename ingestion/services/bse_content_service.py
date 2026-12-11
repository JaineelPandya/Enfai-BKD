from pathlib import Path

from ingestion.extractors.pdf_extractor import PdfExtractor


class BSEContentService:
    """Batch content extractor for a folder of already-downloaded BSE PDFs
    (bulk re-processing without re-fetching from the BSE API)."""

    def extract_folder_content(self, folder):
        content = []
        for pdf_file in Path(folder).rglob("*.pdf"):
            try:
                content.append(PdfExtractor.extract(str(pdf_file)))
            except Exception:
                pass
        return "\n".join(content)
