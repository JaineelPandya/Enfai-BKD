"""
app/services/search/realtime_indexing_service.py
Real-time indexing service for immediate searchability of new circulars.

Features:
1. Near-real-time document indexing
2. Batch processing with configurable delays
3. Index health monitoring
4. Fallback to batch processing
5. Index synchronization
"""

import logging
import time
import threading
from datetime import datetime
from typing import Dict, List, Optional, Any
from queue import Queue
import json

from config.settings import settings
from utils.logger import get_logger
from services.infra.elasticsearch_service import ElasticsearchService
from services.infra.qdrant_service import QdrantService
from services.infra.embedding_service import EmbeddingService

logger = get_logger(__name__)


class RealtimeIndexingService:
    """Service for real-time document indexing with near-zero latency."""
    
    def __init__(self):
        # Indexing queue
        self._index_queue: Queue = Queue(maxsize=1000)
        
        # Processing threads
        self._processing_thread: Optional[threading.Thread] = None
        self._is_running = False
        
        # Services
        self._elastic = ElasticsearchService()
        self._qdrant = QdrantService()
        self._embedding = EmbeddingService()
        
        # Configuration
        self._batch_size = int(settings.realtime_batch_size) if hasattr(settings, 'realtime_batch_size') else 10
        self._batch_delay = float(settings.realtime_batch_delay) if hasattr(settings, 'realtime_batch_delay') else 2.0
        self._max_retries = 3
        self._retry_delay = 1.0
        
        # Statistics
        self._stats = {
            "documents_indexed": 0,
            "documents_failed": 0,
            "queue_size": 0,
            "last_index_time": None,
            "avg_index_time": 0.0,
        }
        
        # Start processing thread
        self.start()
    
    def start(self):
        """Start the real-time indexing service."""
        if self._is_running:
            logger.info("[RealtimeIndexing] Service already running")
            return
        
        self._is_running = True
        self._processing_thread = threading.Thread(target=self._process_queue, daemon=True)
        self._processing_thread.start()
        
        logger.info("[RealtimeIndexing] Service started")
    
    def stop(self):
        """Stop the real-time indexing service."""
        self._is_running = False
        
        if self._processing_thread:
            self._processing_thread.join(timeout=5.0)
        
        logger.info("[RealtimeIndexing] Service stopped")
    
    def index_document(self, document: Dict, source_name: str = "NSE") -> bool:
        """Index a document in real-time."""
        if not self._is_running:
            logger.warning("[RealtimeIndexing] Service not running, indexing synchronously")
            return self._index_synchronously(document, source_name)
        
        # Add to queue
        try:
            self._index_queue.put({
                "document": document,
                "source_name": source_name,
                "timestamp": datetime.now().isoformat(),
            }, block=False)
            
            self._stats["queue_size"] = self._index_queue.qsize()
            logger.info(f"[RealtimeIndexing] Document queued for indexing: {document.get('title', 'N/A')}")
            return True
            
        except Exception as e:
            logger.error(f"[RealtimeIndexing] Failed to queue document: {e}")
            # Fallback to synchronous indexing
            return self._index_synchronously(document, source_name)
    
    def _process_queue(self):
        """Process the indexing queue in batches."""
        while self._is_running:
            try:
                # Wait for documents or timeout
                batch = []
                start_time = time.time()
                
                while time.time() - start_time < self._batch_delay:
                    try:
                        item = self._index_queue.get(timeout=0.1)
                        batch.append(item)
                    except:
                        if batch:
                            break
                        continue
                
                if batch:
                    self._process_batch(batch)
                
            except Exception as e:
                logger.error(f"[RealtimeIndexing] Error processing queue: {e}")
                time.sleep(1.0)
    
    def _process_batch(self, batch: List[Dict]):
        """Process a batch of documents."""
        if not batch:
            return
        
        logger.info(f"[RealtimeIndexing] Processing batch of {len(batch)} documents")
        
        for item in batch:
            try:
                document = item["document"]
                source_name = item["source_name"]
                
                success = self._index_document_with_retry(document, source_name)
                
                if success:
                    self._stats["documents_indexed"] += 1
                    self._stats["last_index_time"] = datetime.now().isoformat()
                else:
                    self._stats["documents_failed"] += 1
                    
            except Exception as e:
                logger.error(f"[RealtimeIndexing] Error processing document: {e}")
                self._stats["documents_failed"] += 1
        
        # Update average index time
        if self._stats["documents_indexed"] > 0:
            self._stats["avg_index_time"] = (
                self._stats.get("total_index_time", 0) / self._stats["documents_indexed"]
            )
    
    def _index_document_with_retry(self, document: Dict, source_name: str, 
                                   max_retries: int = None) -> bool:
        """Index a document with retry logic."""
        retries = max_retries or self._max_retries
        
        for attempt in range(retries):
            try:
                start_time = time.time()
                
                # Index to Elasticsearch
                es_id = self._elastic.index_document(document)
                
                # Index to Qdrant
                content = document.get("content", "")
                if content:
                    vector = self._embedding.generate_embedding(content)
                    if vector:
                        qdrant_id = abs(hash(document.get("document_url", "") + str(time.time())))
                        self._qdrant.insert_document(
                            doc_id=qdrant_id,
                            vector=vector,
                            payload=document
                        )
                
                # Update stats
                index_time = time.time() - start_time
                self._stats["total_index_time"] = self._stats.get("total_index_time", 0) + index_time
                
                logger.info(f"[RealtimeIndexing] Document indexed successfully: {document.get('title', 'N/A')}")
                return True
                
            except Exception as e:
                logger.warning(f"[RealtimeIndexing] Index attempt {attempt + 1}/{retries} failed: {e}")
                if attempt < retries - 1:
                    time.sleep(self._retry_delay * (attempt + 1))  # Exponential backoff
        
        logger.error(f"[RealtimeIndexing] Failed to index document after {retries} attempts")
        return False
    
    def _index_synchronously(self, document: Dict, source_name: str) -> bool:
        """Index a document synchronously (fallback method)."""
        try:
            start_time = time.time()
            
            # Index to Elasticsearch
            es_id = self._elastic.index_document(document)
            
            # Index to Qdrant
            content = document.get("content", "")
            if content:
                vector = self._embedding.generate_embedding(content)
                if vector:
                    qdrant_id = abs(hash(document.get("document_url", "") + str(time.time())))
                    self._qdrant.insert_document(
                        doc_id=qdrant_id,
                        vector=vector,
                        payload=document
                    )
            
            index_time = time.time() - start_time
            
            self._stats["documents_indexed"] += 1
            self._stats["total_index_time"] = self._stats.get("total_index_time", 0) + index_time
            self._stats["last_index_time"] = datetime.now().isoformat()
            
            logger.info(f"[RealtimeIndexing] Document indexed synchronously: {document.get('title', 'N/A')}")
            return True
            
        except Exception as e:
            logger.error(f"[RealtimeIndexing] Synchronous indexing failed: {e}")
            self._stats["documents_failed"] += 1
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get service statistics."""
        stats = self._stats.copy()
        stats["queue_size"] = self._index_queue.qsize()
        stats["is_running"] = self._is_running
        return stats
    
    def get_health(self) -> Dict[str, Any]:
        """Get service health status."""
        try:
            # Check Elasticsearch connection
            es_health = self._elastic.es.ping()
            
            # Check Qdrant connection
            qdrant_health = True
            try:
                self._qdrant.client.get_collections()
            except:
                qdrant_health = False
            
            return {
                "status": "healthy" if es_health and qdrant_health else "degraded",
                "elasticsearch": "connected" if es_health else "disconnected",
                "qdrant": "connected" if qdrant_health else "disconnected",
                "queue_size": self._index_queue.qsize(),
                "documents_indexed": self._stats["documents_indexed"],
                "documents_failed": self._stats["documents_failed"],
            }
            
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
            }
    
    def wait_for_indexing(self, timeout: float = 30.0) -> bool:
        """Wait for all documents in queue to be indexed."""
        start_time = time.time()
        
        while self._index_queue.qsize() > 0:
            if time.time() - start_time > timeout:
                logger.warning("[RealtimeIndexing] Timeout waiting for queue to empty")
                return False
            time.sleep(0.1)
        
        return True
    
    def clear_queue(self) -> int:
        """Clear all documents from the queue."""
        count = 0
        while not self._index_queue.empty():
            try:
                self._index_queue.get_nowait()
                count += 1
            except:
                break
        
        logger.info(f"[RealtimeIndexing] Cleared {count} documents from queue")
        return count


# Global instance
_realtime_indexing_service: Optional[RealtimeIndexingService] = None


def get_realtime_indexing_service() -> RealtimeIndexingService:
    """Get or create the global realtime indexing service."""
    global _realtime_indexing_service
    
    if _realtime_indexing_service is None:
        _realtime_indexing_service = RealtimeIndexingService()
    
    return _realtime_indexing_service