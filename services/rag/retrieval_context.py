"""
Retrieval Context for RAG Q&A system.
Defines the scope and mode for document retrieval.
"""
from typing import List, Dict, Any, Optional
from enum import Enum
from utils.logger import get_logger

logger = get_logger(__name__)


class RetrievalMode(Enum):
    """Modes for retrieval scoping."""
    GLOBAL = "global"           # Search all documents
    UPLOAD_SESSION = "upload_session"  # Search specific uploaded document
    DOC_IDS = "doc_ids"         # Search specific document IDs


class RetrievalContext:
    """
    Defines the scope and mode for document retrieval.
    
    Args:
        mode: Retrieval mode (GLOBAL, UPLOAD_SESSION, DOC_IDS)
        active_doc_ids: Document IDs to search (for non-GLOBAL modes)
        top_k: Number of results to retrieve
        filters: Additional filters to apply
    """
    
    def __init__(
        self,
        mode: RetrievalMode,
        active_doc_ids: Optional[List[str]] = None,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ):
        self.mode = mode
        self.active_doc_ids = active_doc_ids
        self.top_k = top_k
        self.filters = filters or {}
    
    def get_filters(self) -> Dict[str, Any]:
        """Get filters for Qdrant search."""
        filters = dict(self.filters)
        
        if self.mode == RetrievalMode.GLOBAL:
            return filters
        
        if self.active_doc_ids:
            filters["document_id"] = self.active_doc_ids
        
        return filters
    
    @classmethod
    def from_global(cls, top_k: int = 10, filters: Optional[Dict[str, Any]] = None) -> "RetrievalContext":
        """Create a global search context."""
        return cls(
            mode=RetrievalMode.GLOBAL,
            top_k=top_k,
            filters=filters or {}
        )
    
    @classmethod
    def from_upload(cls, doc_id: str, top_k: int = 10, filters: Optional[Dict[str, Any]] = None) -> "RetrievalContext":
        """Create an upload session context for a single document."""
        return cls(
            mode=RetrievalMode.UPLOAD_SESSION,
            active_doc_ids=[doc_id],
            top_k=top_k,
            filters=filters or {}
        )
    
    @classmethod
    def from_doc_ids(
        cls,
        doc_ids: List[str],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> "RetrievalContext":
        """Create a context for searching specific document IDs."""
        return cls(
            mode=RetrievalMode.DOC_IDS,
            active_doc_ids=doc_ids,
            top_k=top_k,
            filters=filters or {}
        )
    
    def __repr__(self) -> str:
        return (
            f"RetrievalContext(mode={self.mode.value}, "
            f"doc_ids={self.active_doc_ids}, "
            f"top_k={self.top_k})"
        )