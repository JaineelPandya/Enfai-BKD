"""
Qdrant Client Service

Manages vector database operations for RAG Q&A system.
Supports generic metadata filtering including document_id scoping.
"""

import os
import subprocess
import time
import platform
import uuid
import hashlib
import logging
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.exceptions import UnexpectedResponse
from utils.logging import setup_logging

logger = setup_logging("qdrant_service")

# Configuration - from environment with defaults
QDRANT_EXE_PATH = os.getenv("QDRANT_EXE_PATH", "./qdrant/qdrant.exe" if platform.system() == "Windows" else "./qdrant/qdrant")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "nse_documents")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))


def ensure_qdrant_running():
    """Start Qdrant if not already running."""
    try:
        test_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=60.0)
        test_client.get_collections()
        logger.info("Qdrant is already running.")
    except Exception as e:
        logger.info(f"Qdrant not reachable ({e}). Attempting to start it from {QDRANT_EXE_PATH}...")

        exe_abs_path = os.path.abspath(QDRANT_EXE_PATH)
        qdrant_dir = os.path.dirname(exe_abs_path)

        # ── Pre-flight checks so failures are diagnosable instead of a bare
        #    "not executable" / WinError from subprocess.Popen ──────────────
        if not os.path.isfile(exe_abs_path):
            raise RuntimeError(
                f"Qdrant binary not found at '{exe_abs_path}'.\n"
                f"QDRANT_EXE_PATH is set to '{QDRANT_EXE_PATH}' (from .env or its default).\n"
                "Fix by doing ONE of the following:\n"
                "  1) Download the Qdrant binary for your OS from "
                "https://github.com/qdrant/qdrant/releases and place it at that path, "
                "then set QDRANT_EXE_PATH in your .env to the correct absolute path "
                "(the current .env.example still has a stale path from another machine — "
                "update it to match your own folder), OR\n"
                "  2) Run Qdrant via Docker instead: "
                "`docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant` and set "
                "QDRANT_AUTO_START=false in .env so this code doesn't try to spawn a local binary."
            )

        if platform.system() != "Windows" and not os.access(exe_abs_path, os.X_OK):
            # Binary exists but lacks the execute bit — the classic
            # "not executable" error, common after git clone / unzip / file transfer.
            try:
                os.chmod(exe_abs_path, 0o755)
                logger.info(f"Qdrant binary at {exe_abs_path} was not executable; ran chmod +x on it.")
            except Exception as perm_err:
                raise RuntimeError(
                    f"Qdrant binary at '{exe_abs_path}' is not executable and could not be "
                    f"made executable automatically ({perm_err}).\n"
                    f"Run this manually: chmod +x \"{exe_abs_path}\""
                ) from perm_err

        creation_flags = subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0
        try:
            subprocess.Popen([exe_abs_path], cwd=qdrant_dir, creationflags=creation_flags)
        except (FileNotFoundError, PermissionError, OSError) as start_err:
            logger.error(f"Failed to start Qdrant: {start_err}")
            raise RuntimeError(
                f"Failed to launch Qdrant binary at '{exe_abs_path}': {start_err}. "
                "If this is a Linux/Mac binary, confirm it matches your OS/arch — a Windows "
                ".exe or wrong-arch binary will fail with an 'exec format' / 'not executable' error."
            ) from start_err
        for i in range(20):
            time.sleep(2)
            try:
                test_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=60.0)
                test_client.get_collections()
                logger.info("? Qdrant started successfully.")
                return
            except Exception:
                logger.info("Waiting for Qdrant to become available...")
        raise RuntimeError("Unable to start Qdrant; please start it manually.")


class QdrantClientService:
    """
    Qdrant vector database client for document storage and retrieval.
    """
    
    _instance: Optional["QdrantClientService"] = None
    
    def __init__(self):
        """Initialize Qdrant client."""
        try:
            # Ensure Qdrant is running before connecting
            ensure_qdrant_running()
            
            self.client = QdrantClient(
                host=QDRANT_HOST,
                port=QDRANT_PORT,
                timeout=120.0
            )
            self.collection_name = QDRANT_COLLECTION
            logger.info(f"? Connected to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}")
            
            # Ensure collection exists
            self._ensure_collection()
        except Exception as e:
            logger.error(f"? Failed to connect to Qdrant: {e}")
            raise
    
    @classmethod
    def get_instance(cls) -> "QdrantClientService":
        """Get singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def _ensure_collection(self):
        """Create collection if it doesn't exist."""
        try:
            collections = self.client.get_collections()
            collection_names = [c.name for c in collections.collections]
            
            if self.collection_name not in collection_names:
                logger.info(f"Creating collection '{self.collection_name}'")
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=EMBEDDING_DIM,
                        distance=models.Distance.COSINE
                    )
                )
                self._create_payload_indices()
                logger.info(f"? Collection '{self.collection_name}' created")
            else:
                logger.info(f"Collection '{self.collection_name}' exists")
        except Exception as e:
            logger.error(f"Error ensuring collection: {e}")
    
    def _create_payload_indices(self):
        """Create indices for searchable metadata fields."""
        indices = [
            ("document_id", models.PayloadSchemaType.KEYWORD),
            ("document_name", models.PayloadSchemaType.KEYWORD),
            ("chunk_index", models.PayloadSchemaType.INTEGER),
            ("page_number", models.PayloadSchemaType.INTEGER),
            ("doc_id", models.PayloadSchemaType.INTEGER),  # Legacy support
        ]
        
        for field_name, schema in indices:
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=schema
                )
                logger.debug(f"Created index for '{field_name}'")
            except UnexpectedResponse:
                logger.debug(f"Index '{field_name}' already exists")
            except Exception as e:
                logger.warning(f"Failed to create index '{field_name}': {e}")
    
    def insert_documents(
        self,
        document_id,  # Can be str or int, will be converted to int
        document_name: str,
        chunks: List[str],
        embeddings: List[List[float]],
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> bool:
        """
        Insert document chunks with embeddings into Qdrant.
        
        Args:
            document_id: Unique document identifier (str or int, stored as int)
            document_name: Human-readable document name
            chunks: List of text chunks
            embeddings: List of embedding vectors
            metadatas: Optional list of metadata dicts for each chunk
            
        Returns:
            True if successful
        """
        try:
            # Ensure document_id is stored as int for consistent filtering
            try:
                doc_id_int = int(document_id)
            except (ValueError, TypeError):
                doc_id_int = document_id  # Keep as-is if can't convert
            
            if len(chunks) != len(embeddings):
                logger.error(f"Chunk count ({len(chunks)}) != embedding count ({len(embeddings)})")
                return False
            
            points = []
            for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
                payload = {
                    "document_id": doc_id_int,  # Store as int
                    "document_name": document_name,
                    "chunk_index": i,
                    "text": chunk,
                    "page_number": None,
                }
                
                # Add optional metadata
                if metadatas and i < len(metadatas):
                    payload.update(metadatas[i])
                
                # Generate deterministic UUID from document_id + chunk_index
                seed = f"{document_id}_chunk_{i}"
                point_id = str(uuid.UUID(hashlib.md5(seed.encode()).hexdigest()))
                
                points.append(
                    models.PointStruct(
                        id=point_id,
                        vector=emb,
                        payload=payload
                    )
                )
            
            # Batch insert
            batch_size = 256
            for i in range(0, len(points), batch_size):
                batch = points[i:i + batch_size]
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=batch
                )
                logger.info(f"Inserted points {i} to {i + len(batch) - 1}")
            
            logger.info(f"? Stored {len(points)} chunks for document '{document_name}'")
            return True
            
        except Exception as e:
            logger.error(f"Error inserting documents: {e}", exc_info=True)
            return False
    
    def search(
        self,
        query_vector: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents using vector similarity.
        
        Args:
            query_vector: Query embedding vector
            top_k: Number of results to return
            filters: Optional metadata filters (e.g., {"document_id": "doc123"})
                    Supports single value or list for MatchAny
            
        Returns:
            List of search results with scores and metadata
        """
        try:
            # Build Qdrant filter
            query_filter = None
            doc_id_should_conditions = []  # For OR matching on mixed types
            
            if filters:
                logger.info(f"?? Applying Qdrant filters: {filters}")
                must_conditions = []
                
                for key, value in filters.items():
                    # Handle document_id specially - may be stored as int OR string (mixed)
                    # Use should (OR) filter with separate conditions for each type
                    if key == "document_id":
                        if isinstance(value, list):
                            # Multiple values - create separate conditions for each
                            for v in value:
                                # String version
                                doc_id_should_conditions.append(
                                    models.FieldCondition(
                                        key=key,
                                        match=models.MatchValue(value=str(v))
                                    )
                                )
                                # Int version
                                try:
                                    doc_id_should_conditions.append(
                                        models.FieldCondition(
                                            key=key,
                                            match=models.MatchValue(value=int(v))
                                        )
                                    )
                                except (ValueError, TypeError):
                                    pass
                            logger.info(f"  ? Filtering by {key} using OR for {value} (both types)")
                        else:
                            # Single value - add both string and int conditions
                            doc_id_should_conditions.append(
                                models.FieldCondition(
                                    key=key,
                                    match=models.MatchValue(value=str(value))
                                )
                            )
                            try:
                                doc_id_should_conditions.append(
                                    models.FieldCondition(
                                        key=key,
                                        match=models.MatchValue(value=int(value))
                                    )
                                )
                            except (ValueError, TypeError):
                                pass
                            logger.info(f"  ? Filtering by {key} = {value} (both int and string)")
                    elif isinstance(value, list):
                        # Multiple values - use MatchAny
                        logger.info(f"  ? Filtering by {key} IN {value}")
                        must_conditions.append(
                            models.FieldCondition(
                                key=key,
                                match=models.MatchAny(any=value)
                            )
                        )
                    else:
                        # Single value - use MatchValue
                        logger.info(f"  ? Filtering by {key} = {value}")
                        must_conditions.append(
                            models.FieldCondition(
                                key=key,
                                match=models.MatchValue(value=value)
                            )
                        )
                
                # Build final filter with should (OR) for document_id and must for others
                if doc_id_should_conditions or must_conditions:
                    filter_parts = {}
                    if must_conditions:
                        filter_parts["must"] = must_conditions
                    if doc_id_should_conditions:
                        filter_parts["should"] = doc_id_should_conditions
                    query_filter = models.Filter(**filter_parts)
            else:
                logger.info("?? Qdrant search: No filters (GLOBAL mode)")
            
            # Execute search using query_points (newer Qdrant API)
            search_results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
                with_payload=True,
                query_filter=query_filter
            ).points
            
            # Format results
            formatted_results = []
            for r in search_results:
                payload = r.payload or {}
                formatted_results.append({
                    "id": str(r.id),
                    "score": r.score,
                    "document_id": payload.get("document_id", ""),
                    "document_name": payload.get("document_name", ""),
                    "chunk_index": payload.get("chunk_index", -1),
                    "text": payload.get("text", ""),
                    "page_number": payload.get("page_number"),
                    "payload": payload
                })
            
            # Normalize scores to 0-1
            if formatted_results:
                scores = [r["score"] for r in formatted_results]
                min_score, max_score = min(scores), max(scores)
                
                for r in formatted_results:
                    if max_score == min_score:
                        r["normalized_score"] = 1.0
                    else:
                        r["normalized_score"] = (r["score"] - min_score) / (max_score - min_score)
            
            logger.info(f"? Retrieved {len(formatted_results)} chunks (top_k={top_k})")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error searching documents: {e}", exc_info=True)
            return []
    
    def delete_document(self, document_id: str) -> bool:
        """Delete all chunks for a given document."""
        try:
            # Convert to int if possible (stored as int in Qdrant)
            try:
                match_value = int(document_id)
            except (ValueError, TypeError):
                match_value = document_id
            
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id",
                                match=models.MatchValue(value=match_value)
                            )
                        ]
                    )
                )
            )
            logger.info(f"? Deleted document '{document_id}'")
            return True
        except Exception as e:
            logger.error(f"Error deleting document: {e}")
            return False
    
    def count_documents(self) -> int:
        """Count total number of points in collection."""
        try:
            coll_info = self.client.get_collection(self.collection_name)
            return coll_info.points_count
        except Exception as e:
            logger.error(f"Error counting documents: {e}")
            return 0
    
    def document_exists(self, document_id: str) -> bool:
        """Check if document exists in collection."""
        try:
            # Build should (OR) conditions for both int and string versions
            should_conditions = [
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=str(document_id))
                )
            ]
            try:
                should_conditions.append(
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=int(document_id))
                    )
                )
            except (ValueError, TypeError):
                pass
            
            result = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(should=should_conditions),
                limit=1,
                with_payload=False
            )
            exists = len(result[0]) > 0
            logger.info(f"Document exists check for '{document_id}': {exists}")
            return exists
        except Exception as e:
            logger.error(f"Error checking document existence: {e}")
            return False
    
    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Get list of all unique documents in collection."""
        try:
            # Scroll through all points to get unique document IDs
            documents = {}
            offset = None
            
            while True:
                result = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=100,
                    offset=offset,
                    with_payload=["document_id", "document_name"]
                )
                
                points, next_offset = result
                
                for point in points:
                    doc_id = point.payload.get("document_id")
                    if doc_id and doc_id not in documents:
                        documents[doc_id] = {
                            "id": doc_id,
                            "filename": point.payload.get("document_name", "Unknown")
                        }
                
                if next_offset is None:
                    break
                offset = next_offset
            
            return list(documents.values())
        except Exception as e:
            logger.error(f"Error getting documents: {e}")
            return []
    
    def get_chunks_by_doc_id(self, document_id, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get all text chunks for a specific document ID.
        
        Args:
            document_id: Document ID to fetch chunks for (str or int)
            limit: Maximum number of chunks to return
            
        Returns:
            List of chunk dictionaries with 'text' and metadata
        """
        try:
            doc_id_int = int(document_id) if isinstance(document_id, str) else document_id
            doc_id_str = str(document_id)
            
            logger.info(f"Fetching chunks for document: {doc_id_str}")
            
            # Build filter for document_id (both int and string versions)
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            
            filter_conditions = Filter(
                should=[
                    FieldCondition(key="document_id", match=MatchValue(value=doc_id_int)),
                    FieldCondition(key="document_id", match=MatchValue(value=doc_id_str))
                ]
            )
            
            # Scroll through all matching points
            chunks = []
            offset = None
            
            while len(chunks) < limit:
                result = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=min(100, limit - len(chunks)),
                    offset=offset,
                    scroll_filter=filter_conditions,
                    with_payload=True,
                    with_vectors=False
                )
                
                points, next_offset = result
                
                for point in points:
                    chunks.append({
                        "text": point.payload.get("text", ""),
                        "document_name": point.payload.get("document_name", ""),
                        "chunk_index": point.payload.get("chunk_index", 0),
                        "page_number": point.payload.get("page_number")
                    })
                
                if next_offset is None or len(points) == 0:
                    break
                offset = next_offset
            
            # Sort by chunk index
            chunks.sort(key=lambda x: x.get("chunk_index", 0))
            
            logger.info(f"Retrieved {len(chunks)} chunks for document {doc_id_str}")
            return chunks
            
        except Exception as e:
            logger.error(f"Error fetching chunks for document {document_id}: {e}")
            return []
    
    # ========================================
    # Session-Based Temporary Collection Methods
    # ========================================
    
    def create_temp_collection(self, session_id: str) -> bool:
        """
        Create a temporary collection for a user session.
        
        Args:
            session_id: Unique session identifier
            
        Returns:
            True if created successfully, False otherwise
        """
        collection_name = f"temp_session_{session_id}"
        
        try:
            collections = self.client.get_collections()
            collection_names = [c.name for c in collections.collections]
            
            if collection_name not in collection_names:
                logger.info(f"Creating temp collection '{collection_name}'")
                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=models.VectorParams(
                        size=EMBEDDING_DIM,
                        distance=models.Distance.COSINE
                    )
                )
                logger.info(f"✓ Temp collection '{collection_name}' created")
                return True
            else:
                logger.debug(f"Temp collection '{collection_name}' already exists")
                return True
        except Exception as e:
            logger.error(f"Error creating temp collection {collection_name}: {e}")
            return False
    
    def delete_temp_collection(self, session_id: str) -> bool:
        """
        Delete a temporary session collection.
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if deleted successfully, False otherwise
        """
        collection_name = f"temp_session_{session_id}"
        
        try:
            collections = self.client.get_collections()
            collection_names = [c.name for c in collections.collections]
            
            if collection_name in collection_names:
                self.client.delete_collection(collection_name=collection_name)
                logger.info(f"✓ Deleted temp collection '{collection_name}'")
                return True
            else:
                logger.debug(f"Temp collection '{collection_name}' does not exist")
                return True
        except Exception as e:
            logger.error(f"Error deleting temp collection {collection_name}: {e}")
            return False
    
    def collection_exists(self, collection_name: str) -> bool:
        """
        Check if a collection exists.
        
        Args:
            collection_name: Name of collection to check
            
        Returns:
            True if collection exists, False otherwise
        """
        try:
            collections = self.client.get_collections()
            collection_names = [c.name for c in collections.collections]
            exists = collection_name in collection_names
            logger.debug(f"Collection '{collection_name}' exists: {exists}")
            return exists
        except Exception as e:
            logger.error(f"Error checking collection existence: {e}")
            return False
    
    def insert_temp_document(
        self,
        session_id: str,
        document_id: str,
        document_name: str,
        chunks: List[str],
        embeddings: List[List[float]],
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> bool:
        """
        Insert document chunks into a temporary session collection.
        
        Args:
            session_id: Session identifier
            document_id: Unique temp document identifier
            document_name: Human-readable document name
            chunks: List of text chunks
            embeddings: List of embedding vectors
            metadatas: Optional metadata for each chunk
            
        Returns:
            True if inserted successfully, False otherwise
        """
        collection_name = f"temp_session_{session_id}"
        
        try:
            # Ensure temp collection exists
            if not self.create_temp_collection(session_id):
                return False
            
            points = []
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                # Build metadata
                payload = {
                    "text": chunk,
                    "document_id": document_id,
                    "document_name": document_name,
                    "chunk_index": i,
                    "is_temp": True  # Mark as temporary
                }
                
                # Add custom metadata if provided
                if metadatas and i < len(metadatas):
                    payload.update(metadatas[i])
                
                # Generate unique point ID
                point_id = str(uuid.uuid4())
                
                points.append(
                    models.PointStruct(
                        id=point_id,
                        vector=embedding,
                        payload=payload
                    )
                )
            
            # Insert all chunks
            self.client.upsert(
                collection_name=collection_name,
                points=points
            )
            
            logger.info(f"✓ Inserted temp document '{document_id}' ({len(chunks)} chunks) into {collection_name}")
            return True
            
        except Exception as e:
            logger.error(f"Error inserting temp document: {e}")
            return False
    
    def search_with_temp(
        self,
        query_vector: List[float],
        session_id: Optional[str] = None,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search across both permanent and temporary session collections.
        
        Args:
            query_vector: Query embedding vector
            session_id: Optional session ID to include temp docs
            top_k: Number of results to return
            filters: Optional metadata filters (applied to permanent collection only)
            
        Returns:
            Combined and re-ranked search results
        """
        all_results = []
        
        try:
            # Search permanent collection
            permanent_results = self.search(
                query_vector=query_vector,
                top_k=top_k,
                filters=filters
            )
            all_results.extend(permanent_results)
            
            # Search temp collection if session_id provided
            if session_id:
                collection_name = f"temp_session_{session_id}"
                
                # Check if temp collection exists
                try:
                    collections = self.client.get_collections()
                    collection_names = [c.name for c in collections.collections]
                    
                    if collection_name in collection_names:
                        # Search temp collection
                        temp_results = self.client.search(
                            collection_name=collection_name,
                            query_vector=query_vector,
                            limit=top_k
                        )
                        
                        # Convert to same format as permanent results
                        for result in temp_results:
                            all_results.append({
                                "id": result.id,
                                "score": result.score,
                                "text": result.payload.get("text", ""),
                                "metadata": {
                                    "document_id": result.payload.get("document_id"),
                                    "document_name": result.payload.get("document_name"),
                                    "chunk_index": result.payload.get("chunk_index"),
                                    "is_temp": True
                                }
                            })
                        
                        logger.debug(f"Found {len(temp_results)} results in temp collection")
                except Exception as temp_error:
                    logger.debug(f"No temp collection results: {temp_error}")
            
            # Sort all results by score (descending)
            all_results.sort(key=lambda x: x.get("score", 0), reverse=True)
            
            # Return top_k results
            return all_results[:top_k]
            
        except Exception as e:
            logger.error(f"Error in search_with_temp: {e}")
            return []
    
    def cleanup_all_temp_collections(self) -> int:
        """
        Delete all temporary session collections.
        Used on startup to clean up orphaned collections.
        
        Returns:
            Number of collections deleted
        """
        deleted_count = 0
        
        try:
            collections = self.client.get_collections()
            
            for collection in collections.collections:
                if collection.name.startswith("temp_session_"):
                    try:
                        self.client.delete_collection(collection_name=collection.name)
                        logger.info(f"Cleaned up temp collection: {collection.name}")
                        deleted_count += 1
                    except Exception as e:
                        logger.warning(f"Failed to delete {collection.name}: {e}")
            
            if deleted_count > 0:
                logger.info(f"✓ Cleaned up {deleted_count} temp collections")
            
        except Exception as e:
            logger.error(f"Error cleaning up temp collections: {e}")
        
        return deleted_count



# Convenience functions for backward compatibility
def get_qdrant_client() -> QdrantClient:
    """Get raw Qdrant client."""
    return QdrantClientService.get_instance().client


def ensure_collection_exists():
    """Ensure collection exists."""
    QdrantClientService.get_instance()


def search_similar_chunks(
    query_embedding: List[float],
    top_k: int = 10,
    filters: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    """Search for similar chunks with optional filtering."""
    return QdrantClientService.get_instance().search(query_embedding, top_k, filters)


def count_documents() -> int:
    """Count documents in collection."""
    return QdrantClientService.get_instance().count_documents()


def document_exists(document_id: str) -> bool:
    """Check if document exists."""
    return QdrantClientService.get_instance().document_exists(document_id)


def get_all_indexed_documents() -> List[Dict[str, Any]]:
    """Get all indexed documents."""
    return QdrantClientService.get_instance().get_all_documents()
