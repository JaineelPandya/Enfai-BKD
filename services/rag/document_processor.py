"""
Document Processor for RAG Q&A system.
Processes documents into chunks and generates embeddings.

NOTE: This service is designed for your existing high-volume ingestion pipeline.
Documents are already ingested from Oracle (~85L rows) into Qdrant/Elasticsearch.
This processor is used for user-uploaded documents only (optional feature).
"""
import os
import hashlib
from typing import List, Dict, Any, Optional
from utils.logger import get_logger
from services.infra.embedding_service import EmbeddingService
from services.infra.qdrant_service import QdrantService
from config.settings import settings

logger = get_logger(__name__)


class DocumentProcessor:
    """
    Processes documents into chunks and indexes them in Qdrant.
    
    Use Cases:
    1. User-uploaded documents (optional - for ad-hoc queries)
    2. Integration with existing ingestion pipeline (primary use)
    """
    
    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.qdrant_service = QdrantService(
            collection_name=settings.qdrant_collection,
            vector_size=settings.embedding_dimension
        )
    
    def compute_file_hash(self, file_path: str) -> Optional[str]:
        """Compute SHA256 hash of a file for deduplication."""
        try:
            sha256_hash = hashlib.sha256()
            with open(file_path, "rb") as f:
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
            return sha256_hash.hexdigest()
        except Exception as e:
            logger.error(f"Error computing file hash: {e}")
            return None
    
    def chunk_text(self, text: str, chunk_size: int = 512, chunk_overlap: int = 100) -> List[str]:
        """
        Split text into chunks with overlap.
        
        Args:
            text: Text to chunk
            chunk_size: Maximum chunk size in characters
            chunk_overlap: Overlap between chunks
            
        Returns:
            List of text chunks
        """
        if not text:
            return []
        
        chunks = []
        words = text.split()
        current_chunk = []
        current_length = 0
        
        for word in words:
            word_length = len(word) + 1  # +1 for space
            
            if current_length + word_length > chunk_size and current_chunk:
                chunk_text = " ".join(current_chunk)
                chunks.append(chunk_text)
                
                overlap_words = []
                overlap_length = 0
                for w in reversed(current_chunk):
                    w_length = len(w) + 1
                    if overlap_length + w_length <= chunk_overlap:
                        overlap_words.insert(0, w)
                        overlap_length += w_length
                    else:
                        break
                current_chunk = overlap_words
                current_length = overlap_length
            
            current_chunk.append(word)
            current_length += word_length
        
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            chunks.append(chunk_text)
        
        return chunks
    
    def process_document(
        self,
        file_path: str,
        doc_id: int,
        meeting_id: int = 1,
        update: bool = False,
        original_filename: Optional[str] = None
    ) -> bool:
        """
        Process and index a user-uploaded document.
        
        NOTE: For your existing high-volume ingestion pipeline, documents are
        already indexed from Oracle. This method is for optional user uploads.
        
        Args:
            file_path: Path to document file
            doc_id: Document ID for Qdrant
            meeting_id: Meeting ID (for metadata)
            update: Whether to update existing document
            original_filename: Original filename before temp save
            
        Returns:
            True if successful
        """
        try:
            content = self._read_document(file_path)
            if not content:
                logger.error(f"Failed to read document: {file_path}")
                return False
            
            chunks = self.chunk_text(content)
            logger.info(f"Document split into {len(chunks)} chunks")
            
            embeddings = self.embedding_service.model.encode(
                chunks,
                convert_to_numpy=True,
                normalize_embeddings=True
            ).tolist()
            
            metadatas = []
            for i, chunk in enumerate(chunks):
                metadata = {
                    "chunk_index": i,
                    "page_number": None,
                    "meeting_id": meeting_id,
                    "doc_id": doc_id
                }
                metadatas.append(metadata)
            
            document_name = original_filename or os.path.basename(file_path)
            
            success = self.qdrant_service.insert_documents(
                document_id=doc_id,
                document_name=document_name,
                chunks=chunks,
                embeddings=embeddings,
                metadatas=metadatas
            )
            
            if success:
                logger.info(f"Document {doc_id} indexed successfully")
            
            return success
            
        except Exception as e:
            logger.error(f"Error processing document: {e}", exc_info=True)
            return False
    
    def _read_document(self, file_path: str) -> Optional[str]:
        """
        Read document content based on file type.
        
        Args:
            file_path: Path to document
            
        Returns:
            Document text content
        """
        try:
            ext = os.path.splitext(file_path)[1].lower()
            
            if ext == '.txt':
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
            
            elif ext == '.pdf':
                import PyPDF2
                text = ""
                with open(file_path, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    for page in reader.pages:
                        text += page.extract_text() or ""
                return text
            
            elif ext in ['.doc', '.docx']:
                from docx import Document
                doc = Document(file_path)
                return "\n".join([para.text for para in doc.paragraphs])
            
            else:
                logger.warning(f"Unsupported file type: {ext}")
                return None
                
        except Exception as e:
            logger.error(f"Error reading document: {e}")
            return None


# Singleton instance
_document_processor: Optional[DocumentProcessor] = None


def get_document_processor() -> DocumentProcessor:
    """Get singleton document processor instance."""
    global _document_processor
    if _document_processor is None:
        _document_processor = DocumentProcessor()
    return _document_processor


def process_document(
    file_path: str,
    doc_id: int,
    meeting_id: int = 1,
    update: bool = False,
    original_filename: Optional[str] = None
) -> bool:
    """Convenience function to process a document."""
    return get_document_processor().process_document(
        file_path=file_path,
        doc_id=doc_id,
        meeting_id=meeting_id,
        update=update,
        original_filename=original_filename
    )