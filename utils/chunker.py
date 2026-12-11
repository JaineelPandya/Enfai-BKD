import uuid


class Chunker:
    """Simple paragraph-aware overlapping chunker used by the NSE/BSE
    circular ingestion pipeline (DocumentProcessor)."""

    def __init__(self, chunk_size=800, overlap=150):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_document(self, text, metadata):
        """
        Splits extracted text into overlapping chunks.

        Parameters
        ----------
        text : str
        metadata : dict

        Returns
        -------
        List[dict]
        """
        if not text:
            return []

        text = text.replace("\r", "\n")

        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]

        chunks = []
        current_chunk = ""
        chunk_number = 1

        for para in paragraphs:
            if len(current_chunk) + len(para) < self.chunk_size:
                current_chunk += "\n" + para
            else:
                chunks.append(self.__build_chunk(current_chunk.strip(), metadata, chunk_number))
                chunk_number += 1
                overlap_text = current_chunk[-self.overlap:]
                current_chunk = overlap_text + "\n" + para

        if current_chunk.strip():
            chunks.append(self.__build_chunk(current_chunk.strip(), metadata, chunk_number))

        return chunks

    def __build_chunk(self, text, metadata, chunk_number):
        return {
            "chunk_id": str(uuid.uuid4()),
            "chunk_number": chunk_number,
            "title": metadata.get("title", ""),
            "department": metadata.get("department", ""),
            "category": metadata.get("category", ""),
            "circular_no": metadata.get("circular_no", ""),
            "published_date": metadata.get("published_date", ""),
            "document_url": metadata.get("document_url", ""),
            "file_name": metadata.get("file_name", ""),
            "file_type": metadata.get("file_type", ""),
            "source_name": metadata.get("source_name", "NSE"),
            "document_summary": metadata.get("document_summary", ""),
            "content": text,
        }
