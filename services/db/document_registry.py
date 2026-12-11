"""
Document Registry for RAG Q&A system.
Tracks document metadata and enables deduplication.

NOTE: This service is designed for your existing high-volume ingestion pipeline.
Documents are already indexed from Oracle (~85L rows) into Qdrant/Elasticsearch.
This registry is used for user-uploaded documents only (optional feature).
"""
import os
import hashlib
import sqlite3
from typing import Dict, Any, Optional, List
from pathlib import Path
from utils.logger import get_logger
from config.settings import settings

logger = get_logger(__name__)


class DocumentRegistry:
    """
    Registry for tracking document metadata and enabling deduplication.
    
    Uses SQLite for lightweight document tracking without external dependencies.
    """
    
    _instance: Optional["DocumentRegistry"] = None
    _db_path: Path = Path(settings.log_dir) / "document_registry.db"
    
    def __init__(self):
        """Initialize document registry database."""
        self.conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()
    
    @classmethod
    def get_instance(cls) -> "DocumentRegistry":
        """Get singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def _create_tables(self):
        """Create registry tables if they don't exist."""
        cursor = self.conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                doc_id INTEGER PRIMARY KEY,
                filename TEXT NOT NULL,
                file_hash TEXT,
                chunk_count INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_file_hash ON documents(file_hash)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_filename ON documents(filename)
        """)
        self.conn.commit()
    
    def compute_file_hash(self, file_path: str) -> Optional[str]:
        """Compute SHA256 hash of a file."""
        try:
            sha256_hash = hashlib.sha256()
            with open(file_path, "rb") as f:
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
            return sha256_hash.hexdigest()
        except Exception as e:
            logger.error(f"Error computing file hash: {e}")
            return None
    
    def generate_doc_id(self) -> int:
        """Generate a new document ID."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT COALESCE(MAX(doc_id), 0) + 1 FROM documents")
        return cursor.fetchone()[0]
    
    def register_document(
        self,
        doc_id: int,
        filename: str,
        file_hash: Optional[str] = None,
        chunk_count: int = 0
    ) -> bool:
        """Register a document in the registry."""
        try:
            cursor = self.conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO documents (doc_id, filename, file_hash, chunk_count, updated_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            """, (doc_id, filename, file_hash, chunk_count))
            self.conn.commit()
            logger.info(f"Document registered: doc_id={doc_id}, filename={filename}")
            return True
        except Exception as e:
            logger.error(f"Error registering document: {e}")
            return False
    
    def find_by_file_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        """Find document by file hash."""
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT * FROM documents WHERE file_hash = ?",
            (file_hash,)
        )
        row = cursor.fetchone()
        if row:
            return dict(row)
        return None
    
    def find_by_filename(self, filename: str) -> Optional[Dict[str, Any]]:
        """Find document by filename."""
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT * FROM documents WHERE filename = ?",
            (filename,)
        )
        row = cursor.fetchone()
        if row:
            return dict(row)
        return None
    
    def get_document(self, doc_id: int) -> Optional[Dict[str, Any]]:
        """Get document by ID."""
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT * FROM documents WHERE doc_id = ?",
            (doc_id,)
        )
        row = cursor.fetchone()
        if row:
            return dict(row)
        return None
    
    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Get all registered documents."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM documents ORDER BY created_at DESC")
        return [dict(row) for row in cursor.fetchall()]
    
    def delete_document(self, doc_id: int) -> bool:
        """Delete document from registry."""
        try:
            cursor = self.conn.cursor()
            cursor.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            self.conn.commit()
            logger.info(f"Document deleted: doc_id={doc_id}")
            return True
        except Exception as e:
            logger.error(f"Error deleting document: {e}")
            return False
    
    def update_chunk_count(self, doc_id: int, chunk_count: int) -> bool:
        """Update chunk count for a document."""
        try:
            cursor = self.conn.cursor()
            cursor.execute("""
                UPDATE documents SET chunk_count = ?, updated_at = CURRENT_TIMESTAMP
                WHERE doc_id = ?
            """, (chunk_count, doc_id))
            self.conn.commit()
            return True
        except Exception as e:
            logger.error(f"Error updating chunk count: {e}")
            return False


# Convenience functions
def get_document_registry() -> DocumentRegistry:
    """Get singleton document registry instance."""
    return DocumentRegistry.get_instance()