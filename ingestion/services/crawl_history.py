import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from config.settings import settings
from ingestion.downloaders.file_downloaders import FileDownloader
from utils.logger import get_logger

logger = get_logger(__name__)


def save_crawl_history(
    source: str,
    from_date: str,
    to_date: str,
    records: list[dict],
    download_folder: Path,
    *,
    selected_count: int | None,
    run_id: str | None = None,
    sub_source: str | None = None,
    destination: Callable[[dict], Path | None] | None = None,
) -> Path:
    """Write crawler records before processing and return the completed snapshot path."""
    run_id = run_id or uuid4().hex
    label = f"{source}_{sub_source}" if sub_source else source
    filename = f"{label.lower()}_{from_date}_{to_date}_{run_id}.json"
    filename = filename.replace("/", "-").replace("\\", "-")
    # On the VM the module lives inside <backend>/app/ingestion/services.
    archive_dir = (Path(__file__).resolve().parents[3] / settings.download_dir / "JSON").resolve()
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive = archive_dir / filename
    download_folder = download_folder.resolve()

    documents = []
    for index, record in enumerate(records):
        document = dict(record)
        raw_payload = document.get("raw_payload")
        if isinstance(raw_payload, str):
            try:
                document["raw_payload"] = json.loads(raw_payload)
            except ValueError:
                pass
        url = document.get("document_url")
        path = destination(record) if destination else (
            FileDownloader.destination(url, download_folder) if url else None
        )
        document["planned_download_path"] = str(path.resolve()) if path is not None else None
        if selected_count is not None:
            document["selected_for_ingestion"] = index < selected_count
        documents.append(document)

    snapshot = {
        "run_id": run_id,
        "source": source,
        "sub_source": sub_source,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "from_date": from_date,
        "to_date": to_date,
        "download_folder": str(download_folder),
        "crawled_documents": len(records),
        "selected_documents": selected_count,
        "records": documents,
    }
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=archive_dir, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(snapshot, file, ensure_ascii=False, indent=2)
            file.write("\n")
            file.close()
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)
    logger.info("%s run_id=%s crawl_json=%s", label, run_id, archive)
    return archive
