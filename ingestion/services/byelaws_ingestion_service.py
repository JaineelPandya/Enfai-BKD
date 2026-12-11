"""
app/ingestion/services/byelaws_ingestion_service.py

Orchestrator for NSE byelaws/regulations ingestion. Mirrors
NSEIngestionService's two-phase shape exactly:
  1. Crawler fetches metadata, ByelawsMetadataRepository.upsert() stages it
     in BYELAWS_CIRCULAR_METADATA (MERGE-based, re-queues on hash change).
  2. _process_pending() loads STATUS IN ('NEW','PENDING') rows and runs the
     full document pipeline (download -> extract -> summarise -> index
     ES/Qdrant -> save CIRCULAR_MASTER -> mark_processed), via
     RegulationsDocumentProcessor pointed at byelaws' own collection/index.
"""
from datetime import datetime

from config.regulations_settings import ELASTICSEARCH_INDEX_BYELAWS, QDRANT_COLLECTION_BYELAWS, BYELAWS_CRAWLER_TYPE
from ingestion.crawlers.byelaws_crawler import ByelawsCrawler
from ingestion.crawlers.regtech_byelaws_crawler import RegTechByelawsCrawler
from ingestion.services.download_service import DownloadService
from ingestion.services.regulations_document_processor import RegulationsDocumentProcessor
from ingestion.extractors.zip_extractor import ZipExtractor
from repositories.circular_repository import CircularRepository
from repositories.byelaws_metadata_repository import ByelawsMetadataRepository
from repositories.ingestion_tracker_repository import IngestionTrackerRepository
from services.infra.elasticsearch_service import ElasticsearchService
from services.infra.embedding_service import EmbeddingService
from services.infra.qdrant_service import QdrantService
from utils.logger import get_logger

logger = get_logger(__name__)

_SOURCE = "BYELAWS"


def _make_crawler(crawler_type: str):
    if crawler_type == "direct":
        logger.info("ByelawsIngestionService: using direct ByelawsCrawler")
        return ByelawsCrawler()
    logger.info("ByelawsIngestionService: using RegTechByelawsCrawler")
    return RegTechByelawsCrawler()


class ByelawsIngestionService:

    def __init__(self, crawler=None, metadata_repo=None):
        self.crawler = crawler or _make_crawler(BYELAWS_CRAWLER_TYPE)
        self.metadata_repo = metadata_repo or ByelawsMetadataRepository
        self.download_service = DownloadService()

        embedding = EmbeddingService()  # shared MiniLM, 384-dim — same as NSE/BSE
        # Use the actual model dimension to avoid vector size mismatches
        actual_vector_size = embedding.model.get_sentence_embedding_dimension() if embedding.model else 384
        qdrant = QdrantService(collection_name=QDRANT_COLLECTION_BYELAWS, vector_size=actual_vector_size)
        try:
            # Check if collection exists with wrong vector size and recreate it
            collection_info = qdrant.get_collection_info()
            if hasattr(collection_info, 'config') and hasattr(collection_info.config, 'params'):
                existing_vector_size = collection_info.config.params.vectors.size
                if existing_vector_size != actual_vector_size:
                    logger.warning(f"Qdrant collection {QDRANT_COLLECTION_BYELAWS} has wrong vector size ({existing_vector_size} vs {actual_vector_size}). Recreating...")
                    qdrant.recreate_collection()
                else:
                    logger.info(f"Qdrant collection {QDRANT_COLLECTION_BYELAWS} already exists with correct vector size ({actual_vector_size})")
            else:
                qdrant.create_collection()
        except Exception as exc:
            logger.warning(f"Could not create Qdrant collection {QDRANT_COLLECTION_BYELAWS}: {exc}")
        elastic = ElasticsearchService(index_name=ELASTICSEARCH_INDEX_BYELAWS)
        try:
            elastic.create_index()
        except Exception as exc:
            logger.warning(f"Could not create ES index {ELASTICSEARCH_INDEX_BYELAWS}: {exc}")

        self.document_processor = RegulationsDocumentProcessor(elastic, qdrant, embedding)

    # ── Public entry points ───────────────────────────────────────────────

    def load_historical_data(self, from_date: str = None, limit: int = None) -> int:
        from_date = from_date or "01-01-2000"
        to_date = datetime.now().strftime("%d-%m-%Y")
        logger.info(f"BYELAWS HISTORICAL LOAD  from={from_date}  to={to_date}")
        return self._run(from_date, to_date, limit=limit)

    def load_incremental_data(self, limit: int = None) -> int:
        last_run_date = IngestionTrackerRepository.get_last_run_date(_SOURCE)
        from_date = last_run_date.strftime("%d-%m-%Y") if last_run_date else "01-01-2000"
        to_date = datetime.now().strftime("%d-%m-%Y")
        logger.info(f"BYELAWS INCREMENTAL LOAD  from={from_date}  to={to_date}")
        return self._run(from_date, to_date, limit=limit)

    # ── Internal pipeline ─────────────────────────────────────────────────

    def _run(self, from_date: str, to_date: str, limit: int = None) -> int:
        records = self.crawler.fetch_metadata(from_date, to_date)
        if limit:
            records = records[:limit]
        logger.info(f"BYELAWS crawler returned {len(records)} canonical records")

        upsert_ok = upsert_err = 0
        for rec in records:
            try:
                self.metadata_repo.upsert(rec)
                upsert_ok += 1
            except Exception as exc:
                logger.error(f"BYELAWS metadata upsert failed for {rec.get('circular_id')!r}: {exc}")
                upsert_err += 1
        logger.info(f"BYELAWS metadata upsert — ok={upsert_ok}, errors={upsert_err}")

        count = self._process_pending(limit=limit)

        try:
            IngestionTrackerRepository.update_last_run_date(_SOURCE, datetime.now())
            logger.info("BYELAWS tracker updated")
        except Exception as exc:
            logger.error(f"BYELAWS tracker update failed: {exc}")

        logger.info(f"BYELAWS total documents processed: {count}")
        return count

    def _process_pending(self, limit: int = None) -> int:
        pending = self.metadata_repo.get_pending(limit=limit)
        logger.info(f"BYELAWS pending metadata rows to process: {len(pending)}")

        count = 0
        for meta in pending:
            circular_id = meta.get("circular_id") or ""
            document_url = meta.get("document_url") or ""
            file_type = (meta.get("file_type") or "").lower()

            if file_type not in ("pdf", "zip"):
                logger.info(f"BYELAWS: skipping non-pdf/zip {circular_id!r} (type={file_type!r})")
                self.metadata_repo.mark_skipped(circular_id)
                continue

            if CircularRepository.exists(document_url):
                logger.info(f"BYELAWS: already in CIRCULAR_MASTER, skipping {document_url!r}")
                self.metadata_repo.mark_skipped(circular_id)
                continue

            try:
                file_path = self.download_service.download_document(
                    source_name="byelaws", document_url=document_url
                )
                logger.info(f"BYELAWS downloaded: {file_path}")

                if file_path.lower().endswith(".zip"):
                    extracted = ZipExtractor.extract(file_path)
                    logger.info(f"BYELAWS: extracted {len(extracted)} file(s) from ZIP")
                    for extracted_file in extracted:
                        try:
                            self.document_processor.process_from_metadata(
                                metadata=meta, file_path=extracted_file,
                                source_name=_SOURCE, document_url=document_url,
                            )
                        except Exception as exc:
                            logger.error(f"BYELAWS extracted file error ({extracted_file}): {exc}")
                else:
                    self.document_processor.process_from_metadata(
                        metadata=meta, file_path=file_path,
                        source_name=_SOURCE, document_url=document_url,
                    )

                self.metadata_repo.mark_processed(circular_id)
                count += 1

            except Exception as exc:
                logger.error(f"BYELAWS pipeline error for {document_url!r}: {exc}")
                # Leave STATUS as NEW so the next run retries

        logger.info(f"BYELAWS _process_pending done: {count} documents processed")
        return count
