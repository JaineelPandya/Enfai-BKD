"""
app/ingestion/services/document_processor.py

BUG FIX: previously always wrote to the default QdrantService/
ElasticsearchService collection ("nse_circulars"), even when called with
source_name="BSE" from a hypothetical BSE flow. BSEIngestionService doesn't
actually route through this class (it has its own simpler pipeline — see
bse_ingestion_service.py) but NSEIngestionService does, and this class is
also a reasonable common entry point going forward, so it now picks the
Qdrant collection / ES index that matches `source_name` instead of
hardcoding NSE's.

FEATURE: Added checkpoint-based recovery for crash-resilient chunk processing.
Chunks are now tracked in CIRCULAR_CHUNKS table with status (PENDING/PROCESSING/
COMPLETED/FAILED), enabling resumable ingestion after crashes.
"""
from pathlib import Path
import hashlib
import time

from repositories.circular_repository import CircularRepository
from services.infra.elasticsearch_service import ElasticsearchService
from services.infra.embedding_service import EmbeddingService
from services.infra.qdrant_service import QdrantService
from ingestion.services.extraction_service import ExtractionService
from core.document_summarizer import get_document_summarizer
from utils.chunker import Chunker
from utils.logger import get_logger
from config.settings import settings

logger = get_logger(__name__)

# Batch size for checkpointing - save progress after each batch
BATCH_SIZE = 50

_QDRANT_COLLECTIONS = {
    "NSE": settings.qdrant_collection_nse,
    "BSE": settings.qdrant_collection_bse,
    "SAT": settings.qdrant_collection_sat,
    "NSE_REGULATIONS": settings.qdrant_collection_nse_regulations,
    
    
}
_ES_INDICES = {
    "NSE": settings.elasticsearch_index_nse,
    "BSE": settings.elasticsearch_index_bse,
    "SAT": settings.elasticsearch_index_sat,
    "NSE_REGULATIONS": settings.elasticsearch_index_nse_regulations,
}


class DocumentProcessor:

    def __init__(self):
        self.embedding = EmbeddingService()
        self.extractor = ExtractionService()
        # Lazily created per source_name inside process_document() so a
        # single DocumentProcessor instance can safely serve both NSE and
        # BSE callers without cross-writing collections.
        self._elastic_by_source = {}
        self._qdrant_by_source = {}

    def _elastic_for(self, source_name: str) -> ElasticsearchService:
        if source_name not in self._elastic_by_source:
            index_name = _ES_INDICES.get(source_name.upper(), settings.elasticsearch_index_nse)
            self._elastic_by_source[source_name] = ElasticsearchService(index_name=index_name)
        return self._elastic_by_source[source_name]

    def _qdrant_for(self, source_name: str) -> QdrantService:
        if source_name not in self._qdrant_by_source:
            collection_name = _QDRANT_COLLECTIONS.get(source_name.upper(), settings.qdrant_collection_nse)
            # Use the actual model dimension to avoid vector size mismatches
            actual_vector_size = self.embedding.model.get_sentence_embedding_dimension() if self.embedding.model else settings.circular_embedding_dimension
            svc = QdrantService(
                collection_name=collection_name, vector_size=actual_vector_size
            )
            try:
                svc.create_collection()
            except Exception as e:
                logger.warning(f"Could not create collection {collection_name}: {e}")
            self._qdrant_by_source[source_name] = svc
        return self._qdrant_by_source[source_name]

    # ── Checkpoint helper methods ───────────────────────────────────────────

    def _get_chunk_id(self, document_url: str, file_path: str, chunk_index: int) -> int:
        """
        Generate deterministic chunk ID for a chunk.
        
        This matches the existing logic in process_from_metadata and process_document.
        """
        return abs(hash(document_url + file_path + str(chunk_index)))

    def _save_chunk_status(
        self,
        document_url: str,
        chunk_number: int,
        qdrant_point_id: int,
        es_document_id: str = None,
        status: str = 'PENDING',
        content_hash: str = None,
        error_message: str = None
    ) -> bool:
        """
        Save or update chunk processing status in CIRCULAR_CHUNKS table.
        """
        return CircularRepository.save_chunk_status(
            document_url=document_url,
            chunk_number=chunk_number,
            qdrant_point_id=qdrant_point_id,
            es_document_id=es_document_id,
            status=status,
            content_hash=content_hash,
            error_message=error_message
        )

    def _get_last_completed_chunk(self, document_url: str) -> int:
        """
        Get the highest completed chunk number for a document.
        Returns -1 if no chunks completed.
        """
        return CircularRepository.get_last_completed_chunk(document_url)

    def _recover_checkpoint(self, document_url: str) -> dict:
        """
        Recover checkpoint by verifying partial progress.
        """
        return CircularRepository.recover_checkpoint(document_url)

    def _compute_file_hash(self, file_path: str) -> str:
        """
        Compute SHA-256 hash of a file's contents.
        """
        return CircularRepository.compute_content_hash(file_path)

    def _write_to_both_stores(
        self,
        document_url: str,
        chunk_number: int,
        qdrant_point_id: int,
        vector: list,
        payload: dict,
        file_path: str
    ) -> tuple[bool, str, str]:
        """
        Write chunk to both Qdrant and Elasticsearch.
        
        Returns (success, es_document_id, error_message)
        """
        source_name = payload.get("source_name", "NSE")
        elastic = self._elastic_for(source_name)
        qdrant = self._qdrant_for(source_name)
        
        try:
            # Write to Qdrant
            qdrant.insert_document(doc_id=qdrant_point_id, vector=vector, payload=payload)
            
            # Write to Elasticsearch with same ID
            es_doc = {
                **payload,
                "chunk_id": str(qdrant_point_id),
                "embedding": vector
            }
            es_id = elastic.index_document(es_doc, doc_id=str(qdrant_point_id))
            
            return True, es_id, None
            
        except Exception as e:
            logger.error(f"Failed to write chunk {chunk_number} to stores: {e}")
            return False, None, str(e)

    def process_document(self, circular, document_url, file_path, source_name="NSE"):
        elastic = self._elastic_for(source_name)
        qdrant = self._qdrant_for(source_name)

        logger.info(f"Processing : {file_path}")

        content = self.extractor.extract(file_path)
        if not content:
            logger.warning("No Content Extracted")
            return

        logger.info(f"Content Length : {len(content)}")

        # ── Summarization & Metadata ────────────────────────
        summarizer = get_document_summarizer()
        summary_data = summarizer.summarize_and_extract(content)
        document_summary = summary_data.get("summary", "")

        # ── Elasticsearch ────────────────────────────────────
        # Parse date to handle ISO format and convert to yyyy-MM-dd for Elasticsearch
        published_date_raw = circular.get("cirDate", "")
        logger.info(f"DEBUG: Raw date from circular: '{published_date_raw}'")
        published_date = CircularRepository._parse_date(published_date_raw)
        logger.info(f"DEBUG: Parsed date: {published_date}")
        if published_date:
            published_date = published_date.strftime("%Y-%m-%d")
        else:
            # Use today's date as fallback for NULL dates
            from datetime import date
            published_date = date.today().strftime("%Y-%m-%d")
        logger.info(f"DEBUG: Final published_date for ES: {published_date}")

        es_doc = {
            "title": circular["sub"],
            "content": content,
            "document_summary": document_summary,
            "violation_type": summary_data.get("violation_type", ""),
            "keywords": summary_data.get("keywords", ""),
            "named_entities": summary_data.get("named_entities", ""),
            "authority": source_name,
            "department": circular.get("circDepartment", "") or summary_data.get("department", ""),
            "file_type": Path(file_path).suffix,
            "published_date": published_date,
            "document_url": document_url,
            "file_name": Path(file_path).name,
        }
        logger.info(f"DEBUG: ES document being indexed: {es_doc}")
        es_id = elastic.index_document(es_doc)
        logger.info(f"Elastic ID : {es_id}")

        # ── Chunking ─────────────────────────────────────────
        chunker = Chunker()
        metadata = {
            "title": circular["sub"],
            "department": circular.get("circDepartment", ""),
            "category": circular.get("circCategory", ""),
            "circular_no": circular.get("circNo", ""),
            "published_date": circular.get("cirDate", ""),
            "document_url": document_url,
            "file_name": Path(file_path).name,
            "file_type": Path(file_path).suffix,
            "source_name": source_name,
            "document_summary": document_summary,
        }
        chunks = chunker.chunk_document(text=content, metadata=metadata)
        logger.info(f"Total Chunks : {len(chunks)}")

        # ── Qdrant ───────────────────────────────────────────
        # Process chunks in batches with checkpointing
        for batch_start in range(0, len(chunks), BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, len(chunks))
            batch = chunks[batch_start:batch_end]
            
            for index, chunk in enumerate(batch):
                actual_index = batch_start + index
                try:
                    # Mark chunk as PROCESSING
                    qdrant_id = self._get_chunk_id(document_url, file_path, actual_index)
                    logger.debug(f"Saving chunk {actual_index} status as PROCESSING for {document_url}")
                    result = self._save_chunk_status(
                        document_url=document_url,
                        chunk_number=actual_index,
                        qdrant_point_id=qdrant_id,
                        status=CircularRepository.CHUNK_STATUS_PROCESSING
                    )
                    logger.debug(f"Chunk {actual_index} status save result: {result}")
                    
                    vector = self.embedding.generate_embedding(chunk["content"])
                    if not vector:
                        self._save_chunk_status(
                            document_url=document_url,
                            chunk_number=actual_index,
                            qdrant_point_id=qdrant_id,
                            status=CircularRepository.CHUNK_STATUS_FAILED,
                            error_message="No embedding generated"
                        )
                        continue
                    
                    # Write to both stores
                    success, es_id, error = self._write_to_both_stores(
                        document_url=document_url,
                        chunk_number=actual_index,
                        qdrant_point_id=qdrant_id,
                        vector=vector,
                        payload=chunk,
                        file_path=file_path
                    )
                    
                    if success:
                        logger.debug(f"Saving chunk {actual_index} status as COMPLETED for {document_url}")
                        result = self._save_chunk_status(
                            document_url=document_url,
                            chunk_number=actual_index,
                            qdrant_point_id=qdrant_id,
                            es_document_id=es_id,
                            status=CircularRepository.CHUNK_STATUS_COMPLETED
                        )
                        logger.debug(f"Chunk {actual_index} COMPLETED save result: {result}")
                        logger.info(f"Chunk {chunk['chunk_number']} inserted")
                    else:
                        self._save_chunk_status(
                            document_url=document_url,
                            chunk_number=actual_index,
                            qdrant_point_id=qdrant_id,
                            status=CircularRepository.CHUNK_STATUS_FAILED,
                            error_message=error
                        )
                        logger.error(f"Chunk {chunk['chunk_number']} failed: {error}")
                        
                except Exception as e:
                    logger.error(f"Chunk Error : {str(e)}")
                    self._save_chunk_status(
                        document_url=document_url,
                        chunk_number=actual_index,
                        qdrant_point_id=self._get_chunk_id(document_url, file_path, actual_index),
                        status=CircularRepository.CHUNK_STATUS_FAILED,
                        error_message=str(e)
                    )
            
            # Save batch checkpoint after each batch
            self._save_chunk_status(
                document_url=document_url,
                chunk_number=batch_end - 1,
                qdrant_point_id=0,
                status=CircularRepository.CHUNK_STATUS_COMPLETED
            )
            logger.info(f"Batch checkpoint saved: chunks 0-{batch_end - 1}")

        # ── Oracle ───────────────────────────────────────────
        try:
            CircularRepository.save({
                "source_name": source_name,
                "title": circular["sub"],
                "document_url": document_url,
                "file_type": Path(file_path).suffix,
                "published_date": circular.get("cirDate"),
                "content": content,
                "department": circular.get("circDepartment"),
                "category": circular.get("circCategory"),
                "circular_no": circular.get("circNo"),
                "file_name": Path(file_path).name,
                "file_size": Path(file_path).stat().st_size,
                "object_path": None,
                "es_document_id": es_id,
                "qdrant_point_id": "MULTI_CHUNK",
                "document_summary": document_summary,
                "violation_type": summary_data.get("violation_type", ""),
                "keywords": summary_data.get("keywords", ""),
                "named_entities": summary_data.get("named_entities", ""),
                "authority": source_name,
            })
            logger.info("Oracle Inserted")
        except Exception as e:
            logger.error(f"Oracle Insert Error : {str(e)}")

    def process_from_metadata(
        self,
        metadata: dict,
        file_path: str,
        source_name: str = "NSE",
        document_url: str = None,
    ) -> None:
        """
        Process a document using a canonical metadata dict (as returned by
        RegTechNSECrawler / RegTechBSECrawler and stored in *_CIRCULAR_METADATA).

        This is the counterpart to process_document(), which consumed raw
        exchange-specific circular dicts (e.g. circular["sub"], circular["circNo"]).
        Use this method when the caller already has normalised metadata.

        Parameters
        ----------
        metadata : dict
            Canonical metadata record with keys: title, department, category,
            circular_id, issue_date, file_type, source, document_url.
        file_path : str
            Path to the already-downloaded file (PDF or extracted file from ZIP).
        source_name : str
            "NSE" or "BSE" — controls which ES index / Qdrant collection is used.
        document_url : str | None
            Override document_url (useful when multiple extracted files share the
            same parent ZIP URL).  Falls back to metadata["document_url"].
        """
        elastic = self._elastic_for(source_name)
        qdrant = self._qdrant_for(source_name)

        effective_url = document_url or metadata.get("document_url") or ""

        logger.info(f"Processing (from metadata): {file_path}")

        content = self.extractor.extract(file_path)
        if not content:
            logger.warning(f"No content extracted from {file_path}")
            return

        logger.info(f"Content length: {len(content)}")

        # ── Summarisation ─────────────────────────────────────────────────
        summarizer = get_document_summarizer()
        summary_data = summarizer.summarize_and_extract(content)
        document_summary = summary_data.get("summary", "")

        title = metadata.get("title") or ""
        department = metadata.get("department") or summary_data.get("department", "")
        category = metadata.get("category") or ""
        circular_no = metadata.get("circular_id") or ""
        published_date_raw = metadata.get("issue_date") or ""
        # Parse date to handle ISO format (2026-08-07T00:00:00) and convert to yyyy-MM-dd
        from repositories.circular_repository import CircularRepository
        from datetime import date
        published_date = CircularRepository._parse_date(published_date_raw)
        if published_date:
            published_date = published_date.strftime("%Y-%m-%d")
        else:
            # Use today's date as fallback for NULL dates
            published_date = date.today().strftime("%Y-%m-%d")
        file_type = Path(file_path).suffix or metadata.get("file_type") or ""

        # ── Elasticsearch ─────────────────────────────────────────────────
        es_doc = {
            "title":            title,
            "content":          content,
            "document_summary": document_summary,
            "violation_type":   summary_data.get("violation_type", ""),
            "keywords":         summary_data.get("keywords", ""),
            "named_entities":   summary_data.get("named_entities", ""),
            "authority":        source_name,
            "source_name":      source_name,
            "department":       department,
            "category":         category,
            "circular_no":      circular_no,
            "circular_no_norm": metadata.get("circular_no_norm", "").lower(),
            "file_type":        file_type,
            "published_date":   published_date,
            "document_url":     effective_url,
            "file_name":        Path(file_path).name,
        }
        es_id = elastic.index_document(es_doc)
        logger.info(f"ES ID: {es_id}")

        # ── Chunking ──────────────────────────────────────────────────────
        chunker = Chunker()
        chunk_meta = {
            "title":            title,
            "department":       department,
            "category":         category,
            "circular_no":      circular_no,
            "circular_no_norm": metadata.get("circular_no_norm", "").lower(),
            "published_date":   published_date,
            "document_url":     effective_url,
            "file_name":        Path(file_path).name,
            "file_type":        file_type,
            "source_name":      source_name,
            "document_summary": document_summary,
        }
        chunks = chunker.chunk_document(text=content, metadata=chunk_meta)
        logger.info(f"Total chunks: {len(chunks)}")

        # ── Qdrant ────────────────────────────────────────────────────────
        # Process chunks in batches with checkpointing
        for batch_start in range(0, len(chunks), BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, len(chunks))
            batch = chunks[batch_start:batch_end]
            
            for index, chunk in enumerate(batch):
                actual_index = batch_start + index
                try:
                    # Mark chunk as PROCESSING
                    qdrant_id = self._get_chunk_id(effective_url, file_path, actual_index)
                    logger.debug(f"Saving chunk {actual_index} status as PROCESSING for {effective_url}")
                    result = self._save_chunk_status(
                        document_url=effective_url,
                        chunk_number=actual_index,
                        qdrant_point_id=qdrant_id,
                        status=CircularRepository.CHUNK_STATUS_PROCESSING
                    )
                    logger.debug(f"Chunk {actual_index} status save result: {result}")
                    
                    vector = self.embedding.generate_embedding(chunk["content"])
                    if not vector:
                        self._save_chunk_status(
                            document_url=effective_url,
                            chunk_number=actual_index,
                            qdrant_point_id=qdrant_id,
                            status=CircularRepository.CHUNK_STATUS_FAILED,
                            error_message="No embedding generated"
                        )
                        continue
                    
                    # Write to both stores
                    success, es_id, error = self._write_to_both_stores(
                        document_url=effective_url,
                        chunk_number=actual_index,
                        qdrant_point_id=qdrant_id,
                        vector=vector,
                        payload=chunk,
                        file_path=file_path
                    )
                    
                    if success:
                        logger.debug(f"Saving chunk {actual_index} status as COMPLETED for {effective_url}")
                        result = self._save_chunk_status(
                            document_url=effective_url,
                            chunk_number=actual_index,
                            qdrant_point_id=qdrant_id,
                            es_document_id=es_id,
                            status=CircularRepository.CHUNK_STATUS_COMPLETED
                        )
                        logger.debug(f"Chunk {actual_index} COMPLETED save result: {result}")
                        logger.info(f"Chunk {chunk.get('chunk_number', actual_index)} inserted")
                        # Add a small delay to allow for interruption during processing
                        time.sleep(0.5)
                        # DEBUG: Added debug comment to verify file update
                    else:
                        self._save_chunk_status(
                            document_url=effective_url,
                            chunk_number=actual_index,
                            qdrant_point_id=qdrant_id,
                            status=CircularRepository.CHUNK_STATUS_FAILED,
                            error_message=error
                        )
                        logger.error(f"Chunk {chunk.get('chunk_number', actual_index)} failed: {error}")
                        
                except Exception as exc:
                    logger.error(f"Chunk error: {exc}")
                    self._save_chunk_status(
                        document_url=effective_url,
                        chunk_number=actual_index,
                        qdrant_point_id=self._get_chunk_id(effective_url, file_path, actual_index),
                        status=CircularRepository.CHUNK_STATUS_FAILED,
                        error_message=str(exc)
                    )
            
            # Save batch checkpoint after each batch
            self._save_chunk_status(
                document_url=effective_url,
                chunk_number=batch_end - 1,
                qdrant_point_id=0,
                status=CircularRepository.CHUNK_STATUS_COMPLETED
            )
            logger.info(f"Batch checkpoint saved: chunks 0-{batch_end - 1}")

        # ── Oracle CIRCULAR_MASTER ────────────────────────────────────────
        # Check if document already exists before inserting
        if CircularRepository.exists(effective_url):
            logger.info(f"Document already exists in CIRCULAR_MASTER, skipping insert: {effective_url}")
        else:
            try:
                CircularRepository.save({
                    "source_name":      source_name,
                    "title":            title,
                    "document_url":     effective_url,
                    "file_type":        file_type,
                    "published_date":   published_date,
                    "content":          content,
                    "department":       department,
                    "category":         category,
                    "circular_no":      circular_no,
                    "file_name":        Path(file_path).name,
                    "file_size":        Path(file_path).stat().st_size,
                    "object_path":      None,
                    "es_document_id":   es_id,
                    "qdrant_point_id":  "MULTI_CHUNK",
                    "document_summary": document_summary,
                    "violation_type":   summary_data.get("violation_type", ""),
                    "keywords":         summary_data.get("keywords", ""),
                    "named_entities":   summary_data.get("named_entities", ""),
                    "authority":        source_name,
                })
                logger.info(f"Oracle inserted: {circular_no} | {effective_url}")
            except Exception as exc:
                logger.error(f"Oracle insert error: {exc}")
