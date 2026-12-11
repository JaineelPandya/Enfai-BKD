from docx import Document


class DocxExtractor:

    @staticmethod
    def extract(file_path):
        doc = Document(file_path)
        paragraphs = [para.text for para in doc.paragraphs]
        return "\n".join(paragraphs)
