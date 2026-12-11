"""
app/ingestion/services/sebi_ingestion_service.py

Orchestrator for SEBI Master Circulars / regular Circulars ingestion.
Mirrors NSEIngestionService's/ByelawsIngestionService's two-phase shape.
One class handles both sub-sources (pass sub_source="master"|"circulars")
— they differ only in which SebiCrawler is used, which Qdrant collection
they write to, and the Oracle tracker watermark name, exactly like this
project's IngestionService parametrized master-vs-circulars in the
standalone `merge/app/sebi` project.

SEBI documents are PDFs or HTML detail pages. The crawler's circular_id
identifies a staging row, while circular_no contains the official number.
"""
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from qdrant_client.models import FieldCondition, Filter, MatchAny, UpdateStatus

from config.regulations_settings import (
    ELASTICSEARCH_INDEX_SEBI,
    QDRANT_COLLECTION_SEBI_CIRCULARS,
    QDRANT_COLLECTION_SEBI_MASTER,
    SEBI_CIRCULARS_HISTORICAL_FROM_DATE,
    SEBI_MASTER_HISTORICAL_FROM_DATE,
    SEBI_CRAWLER_TYPE,
    settings,
)
from ingestion.crawlers.sebi_crawler import SebiCrawler
from ingestion.crawlers.regtech_sebi_crawler import RegTechSebiCrawler, sebi_circular_no
from ingestion.services.crawl_history import save_crawl_history
from ingestion.services.download_service import DownloadService
from repositories.sebi_metadata_repository import SebiMetadataRepository
from repositories.ingestion_tracker_repository import IngestionTrackerRepository
from services.infra.elasticsearch_service import ElasticsearchService
from services.infra.qdrant_service import QdrantService
from services.search.query_preprocessor import QueryPreprocessor
from utils.logger import get_logger

logger = get_logger(__name__)

_SOURCE = "SEBI"
_BATCH_SIZE = 50

_SUB_SOURCE_CONFIG = {
    "master": {
        "qdrant_collection": QDRANT_COLLECTION_SEBI_MASTER,
        "historical_from_date": SEBI_MASTER_HISTORICAL_FROM_DATE,
        "tracker_source_name": "SEBI_MASTER",
        "download_subdir": "sebi_master",
    },
    "circulars": {
        "qdrant_collection": QDRANT_COLLECTION_SEBI_CIRCULARS,
        "historical_from_date": SEBI_CIRCULARS_HISTORICAL_FROM_DATE,
        "tracker_source_name": "SEBI_CIRCULARS",
        "download_subdir": "sebi_circulars",
    },
}


def _make_crawler(crawler_type: str, sub_source: str, *, raise_on_error: bool = False):
    if crawler_type == "direct":
        logger.info(f"SebiIngestionService: using direct SebiCrawler (sub_source={sub_source})")
        return SebiCrawler(sub_source=sub_source, raise_on_error=raise_on_error)
    logger.info(f"SebiIngestionService: using RegTechSebiCrawler (sub_source={sub_source})")
    return RegTechSebiCrawler(sub_source=sub_source, raise_on_error=raise_on_error)


def _crawl_records(crawler, from_date: str, to_date: str) -> list:
    start = datetime.strptime(from_date, "%d-%m-%Y")
    end = datetime.strptime(to_date, "%d-%m-%Y")
    if end < start:
        raise ValueError("to_date must be on or after from_date")
    fetch_range = getattr(crawler, "fetch_metadata_range", None)
    if fetch_range and (end - start).days > 60:
        return fetch_range(from_date, to_date, chunk_days=30)
    return crawler.fetch_metadata(from_date, to_date)


def _circular_fields(number: str) -> dict:
    return {
        "circular_no": number,
        "circular_no_norm": QueryPreprocessor.normalise_circular_no(number),
    }


class SebiIngestionService:

    def __init__(self, sub_source: str = "master", crawler=None, metadata_repo=None):
        from ingestion.services.regulations_document_processor import RegulationsDocumentProcessor
        from services.infra.sebi_embedding_service import SebiEmbeddingService

        if sub_source not in _SUB_SOURCE_CONFIG:
            raise ValueError(f"sub_source must be 'master' or 'circulars', got {sub_source!r}")
        self._sub_source = sub_source
        self._cfg = _SUB_SOURCE_CONFIG[sub_source]

        self.crawler = crawler or _make_crawler(SEBI_CRAWLER_TYPE, sub_source, raise_on_error=True)
        self.metadata_repo = metadata_repo or SebiMetadataRepository
        app_dir = Path(__file__).resolve().parents[2]
        download_dir = (app_dir.parent / settings.download_dir).resolve()
        self.download_service = DownloadService(download_dir)
        self.download_folder = download_dir / self._cfg["download_subdir"]

        embedding = SebiEmbeddingService()  # bge-m3, 1024-dim — distinct from NSE/BSE/byelaws
        qdrant = QdrantService(
            collection_name=self._cfg["qdrant_collection"], vector_size=embedding.dimension
        )
        qdrant.create_collection()
        elastic = ElasticsearchService(index_name=ELASTICSEARCH_INDEX_SEBI)
        elastic.create_index()

        self.document_processor = RegulationsDocumentProcessor(elastic, qdrant, embedding)

    # ── Public entry points ───────────────────────────────────────────────

    def load_historical_data(self, from_date: str = None, to_date: str = None, limit: int = None) -> int:
        from_date = from_date or self._cfg["historical_from_date"]
        to_date = to_date or datetime.now().strftime("%d-%m-%Y")
        logger.info(f"SEBI[{self._sub_source}] HISTORICAL LOAD  from={from_date}  to={to_date}")
        return self._run(from_date, to_date, limit=limit)

    def load_incremental_data(self, days: int = 365, limit: int = None) -> int:
        last_run_date = IngestionTrackerRepository.get_last_run_date(self._cfg["tracker_source_name"])
        if last_run_date:
            from_date = last_run_date.strftime("%d-%m-%Y")
        else:
            from datetime import timedelta
            from_date = (datetime.now() - timedelta(days=days)).strftime("%d-%m-%Y")
        to_date = datetime.now().strftime("%d-%m-%Y")
        logger.info(f"SEBI[{self._sub_source}] INCREMENTAL LOAD  from={from_date}  to={to_date}")
        return self._run(from_date, to_date, limit=limit)

    @staticmethod
    def backfill_circular_numbers(sub_source: str, from_date: str, to_date: str) -> dict:
        """Refresh existing search metadata from a fresh crawl for one SEBI listing."""
        collection = _SUB_SOURCE_CONFIG[sub_source]["qdrant_collection"]
        elastic = ElasticsearchService(index_name=ELASTICSEARCH_INDEX_SEBI)
        qdrant = QdrantService(collection_name=collection)
        if not elastic.es.indices.exists(index=elastic.index_name):
            raise RuntimeError(f"Elasticsearch index {elastic.index_name!r} does not exist")
        qdrant.get_collection_info()

        crawler = _make_crawler(SEBI_CRAWLER_TYPE, sub_source, raise_on_error=True)
        records = _crawl_records(crawler, from_date, to_date)
        counts = dict(crawled=len(records), updated=0, missing_number=0, missing_index_entries=0, failed=0)

        for record in records:
            number = sebi_circular_no(record)
            url = record["document_url"]
            if not number:
                logger.warning(f"SEBI[{sub_source}] backfill: crawler returned no number for {url}")
                counts["missing_number"] += 1
                continue

            urls = sorted({url, record.get("html_url")} - {None, ""})
            fields = _circular_fields(number)
            point_filter = Filter(must=[FieldCondition(key="document_url", match=MatchAny(any=urls))])
            try:
                points = qdrant.client.count(collection_name=collection, count_filter=point_filter).count
                response = elastic.es.update_by_query(
                    index=elastic.index_name,
                    query={"bool": {"should": [
                        {"terms": {"document_url": urls}},
                        {"terms": {"document_url.keyword": urls}},
                    ], "minimum_should_match": 1}},
                    script={"source": "ctx._source.putAll(params.fields)", "params": {"fields": fields}},
                    refresh=True,
                )
                if response["timed_out"] or response["version_conflicts"] or response["failures"]:
                    raise RuntimeError("Elasticsearch reported an incomplete metadata update")

                if points:
                    result = qdrant.client.set_payload(
                        collection_name=collection, payload=fields, points=point_filter, wait=True,
                    )
                    if result.status != UpdateStatus.COMPLETED:
                        raise RuntimeError("Qdrant did not complete the payload update")

                if response["total"] and points:
                    counts["updated"] += 1
                else:
                    counts["missing_index_entries"] += 1
                    logger.warning(
                        f"SEBI[{sub_source}] backfill: ES matches={response['total']}, "
                        f"Qdrant matches={points} for {url}"
                    )
            except Exception as exc:
                counts["failed"] += 1
                logger.error(f"SEBI[{sub_source}] backfill failed for {url}: {exc}")

        return counts

    # ── Internal pipeline ─────────────────────────────────────────────────

    def _run(self, from_date: str, to_date: str, limit: int = None) -> int:
        run_id = uuid4().hex
        run = f"SEBI[{self._sub_source}] run_id={run_id}"
        totals = dict(processed=0, already_indexed=0, failed=0, expected_chunks=0,
                      qdrant_chunks=0, elasticsearch_chunks=0)
        stage = "prepare"
        logger.info(
            "%s status=started from=%s to=%s limit=%s batch_size=%d downloads=%s es_index=%s qdrant_collection=%s",
            run, from_date, to_date, limit, _BATCH_SIZE, self.download_folder,
            ELASTICSEARCH_INDEX_SEBI, self._cfg["qdrant_collection"],
        )
        try:
            if limit is not None and limit < 0:
                raise ValueError("limit must be non-negative")
            self.download_folder.mkdir(parents=True, exist_ok=True)
            stage = "crawl"
            crawled = _crawl_records(self.crawler, from_date, to_date)
            records = crawled[:limit]
            logger.info("%s crawled_documents=%d selected_documents=%d", run, len(crawled), len(records))
            stage = "save_crawl_json"
            save_crawl_history(
                _SOURCE, from_date, to_date, crawled, self.download_folder,
                selected_count=len(records), run_id=run_id, sub_source=self._sub_source,
                destination=self._planned_download_path,
            )

            stage = "process_batches"
            for offset in range(0, len(records), _BATCH_SIZE):
                batch = records[offset:offset + _BATCH_SIZE]
                batch_log = f"{run} batch={offset // _BATCH_SIZE + 1}"
                logger.info("%s status=started documents=%d", batch_log, len(batch))
                counts = dict.fromkeys(totals, 0)
                self._process_batch(batch, batch_log, counts)
                for field, value in counts.items():
                    totals[field] += value
                log = logger.warning if counts["failed"] else logger.info
                log("%s status=%s counts=%s", batch_log, "failed" if counts["failed"] else "finished", counts)

            if totals["failed"]:
                raise RuntimeError(f"{run} ingestion incomplete: {totals}")

            stage = "tracker"
            if limit is None:
                source = self._cfg["tracker_source_name"]
                end = datetime.strptime(to_date, "%d-%m-%Y")
                last_run = IngestionTrackerRepository.get_last_run_date(source)
                if last_run is None or last_run < end:
                    IngestionTrackerRepository.update_last_run_date(source, end)
                    logger.info("%s tracker_updated=%s", run, to_date)
        except Exception:
            logger.exception("%s status=failed stage=%s counts=%s", run, stage, totals)
            raise

        status = "completed" if totals["processed"] else "no_work"
        logger.info("%s status=%s counts=%s", run, status, totals)
        return totals["processed"]

    def _planned_download_path(self, record: dict) -> Path | None:
        url = record.get("document_url")
        file_type = (record.get("file_type") or "").strip().lower()
        if url and file_type in ("pdf", "html"):
            return self.download_service.downloader.destination(url, self.download_folder, file_type=file_type)
        return None

    def _process_batch(self, records: list, batch_log: str, counts: dict) -> None:
        staged_ids = set()
        for record in records:
            circular_id = record.get("circular_id")
            try:
                if not circular_id:
                    raise ValueError("Missing circular_id")
                self.metadata_repo.upsert(record)
                staged_ids.add(circular_id)
            except Exception:
                counts["failed"] += 1
                logger.exception("%s stage=metadata_upsert circular_id=%r", batch_log, circular_id)

        staged = self.metadata_repo.get_pending_by_id(sorted(staged_ids), include_terminal=True)
        missing = staged_ids - {row["circular_id"] for row in staged}
        if missing:
            counts["failed"] += len(missing)
            logger.error("%s stage=metadata_lookup missing_circular_ids=%s", batch_log, sorted(missing))

        for meta in staged:
            circular_id = meta.get("circular_id") or ""
            document_url = meta.get("document_url") or ""
            file_type = (meta.get("file_type") or "").strip().lower()
            document_counts = dict(expected_chunks=0, qdrant_chunks=0, elasticsearch_chunks=0)
            stage = "validate"
            try:
                if file_type not in ("pdf", "html") or not document_url:
                    raise ValueError(f"Unsupported SEBI document type or missing URL: {file_type!r}")
                if meta["status"] == "PROCESSED":
                    stage = "verify_existing"
                    path = self.download_service.downloader.destination(
                        document_url, self.download_folder, file_type=file_type,
                    )
                    if (path.is_file() and path.stat().st_size > 0
                            and self.document_processor.has_sebi_chunks(document_url, meta["metadata_hash"])):
                        counts["already_indexed"] += 1
                        logger.info("%s status=already_indexed circular_id=%s", batch_log, circular_id)
                        continue

                if meta["status"] not in ("NEW", "PENDING"):
                    stage = "requeue"
                    logger.warning(
                        "%s status=repairing circular_id=%s previous_status=%s url=%s",
                        batch_log, circular_id, meta["status"], document_url,
                    )
                    self.metadata_repo.mark_pending(circular_id)

                stage = "download"
                file_path = self.download_service.download_document(
                    source_name=self._cfg["download_subdir"], document_url=document_url, file_type=file_type,
                )
                logger.info("%s stage=download circular_id=%s path=%s", batch_log, circular_id, file_path)
                stage = "process_document"
                meta.update(_circular_fields(sebi_circular_no(meta)))
                self.document_processor.process_from_metadata(
                    metadata=meta, file_path=file_path,
                    source_name=_SOURCE, document_url=document_url,
                    counts=document_counts,
                )
                expected = document_counts["expected_chunks"]
                if not expected or any(document_counts[key] != expected for key in ("qdrant_chunks", "elasticsearch_chunks")):
                    raise RuntimeError("Document chunk writes did not complete in both stores")
                stage = "mark_processed"
                self.metadata_repo.mark_processed(circular_id)
                counts["processed"] += 1
                logger.info("%s status=processed circular_id=%s counts=%s", batch_log, circular_id, document_counts)
            except Exception:
                counts["failed"] += 1
                logger.exception(
                    "%s status=failed stage=%s circular_id=%s url=%s counts=%s",
                    batch_log, stage, circular_id, document_url, document_counts,
                )
            finally:
                for field, value in document_counts.items():
                    counts[field] += value


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest SEBI circulars or backfill their circular numbers")
    parser.add_argument("--mode", choices=("backfill", "historical", "incremental"), default="backfill")
    parser.add_argument("--from-date", help="First publication date (DD-MM-YYYY)")
    parser.add_argument("--to-date", help="Last publication date (DD-MM-YYYY)")
    parser.add_argument("--sub-source", choices=("both", *_SUB_SOURCE_CONFIG), default="both")
    parser.add_argument("--limit", type=int, help="Maximum documents per sub-source for an ingestion run")
    args = parser.parse_args()
    if args.mode == "backfill" and (not args.from_date or not args.to_date or args.limit is not None):
        parser.error("backfill requires --from-date and --to-date and does not support --limit")
    if args.mode == "incremental" and (args.from_date or args.to_date):
        parser.error("incremental uses the tracker date range")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative")

    sources = _SUB_SOURCE_CONFIG if args.sub_source == "both" else (args.sub_source,)
    result = {}
    for source in sources:
        try:
            if args.mode == "backfill":
                result[source] = SebiIngestionService.backfill_circular_numbers(source, args.from_date, args.to_date)
                continue
            service = SebiIngestionService(sub_source=source)
            if args.mode == "historical":
                count = service.load_historical_data(args.from_date, args.to_date, limit=args.limit)
            else:
                count = service.load_incremental_data(limit=args.limit)
            result[source] = {"status": "completed" if count else "no_work", "processed": count}
        except Exception as exc:
            logger.exception("SEBI[%s] mode=%s status=failed", source, args.mode)
            result[source] = {"status": "failed", "failed": 1, "error": str(exc)}
    print(json.dumps(result, indent=2))
    if any(stats.get(key) for stats in result.values() for key in ("failed", "missing_index_entries", "missing_number")):
        raise SystemExit(1)
