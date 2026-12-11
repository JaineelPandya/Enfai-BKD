"""
app/main.py — SEBI Regulatory Search platform, FastAPI entry point.
(Inspection AI Search + NSE Circular Crawler + BSE Circular Crawler, merged.)

Run:
  python -m app.main
  uvicorn app.main:app --host 0.0.0.0 --port 8089
"""
import atexit
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from app.core.logging_setup import setup_logging
from app.core.security_middleware import SecurityHeadersMiddleware
from app.core.swagger_ui import setup_swagger_ui
from app.core.async_utils import cleanup_threads

setup_logging()

# Register cleanup function to run on exit
atexit.register(cleanup_threads)

from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from swagger_ui_bundle import swagger_ui_path

app = FastAPI(
    title="SEBI Regulatory Search",
    description=(
        "Unified NLP search over NSE circulars, BSE circulars, and "
        "Enforcement Department inspection cases."
    ),
    version="2.0.0",
    docs_url=None,  # Disable default docs endpoint
    # redoc_url=None,  # Disable default redoc endpoint
    # openapi_version="3.0.3",  # Explicitly set OpenAPI version
    # swagger_ui_oauth2_redirect_url="/docs/oauth2-redirect",
)

# Override OpenAPI version to 3.0.3 for better compatibility
app.openapi_version = "3.0.3"

app.mount("/static.swagger",StaticFiles(directory=swagger_ui_path),name="static-swagger")

@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui_html():
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=app.title + " - Swagger UI",
        oauth2_redirect_url=app.swagger_ui_oauth2_redirect_url,
        swagger_js_url="/static.swagger/swagger-ui-bundle.js",
        swagger_css_url="/static.swagger/swagger-ui.css",
    )


from app.config.settings import settings

app.add_middleware(SecurityHeadersMiddleware)

# Setup custom Swagger UI with local assets
# setup_swagger_ui(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from app.api import inspection, search, health, rag  # noqa: E402

app.include_router(health.router)
app.include_router(inspection.router)
app.include_router(search.router)
app.include_router(rag.router)

# ── SAT Ingestion API ────────────────────────────────────────────────────
from app.ingestion.services.sat_ingestion_service import SATIngestionService
from app.ingestion.crawlers.sat_crawler import SATCrawler

@app.post("/api/v1/sat/ingest/historical", tags=["SAT Ingestion"])
async def ingest_sat_historical(
    from_date: str = Query(..., description="Start date in DD-MM-YYYY format"),
    to_date: str = Query(..., description="End date in DD-MM-YYYY format"),
    apl_type: str = Query(None, description="Filter by appeal type: sebi, irda, or pfrda"),
    limit: int = Query(None, description="Limit number of records to process"),
):
    """
    Run historical SAT ingestion for a specific date range.

    This endpoint triggers a full crawl of SAT case orders between the specified dates.
    The ingestion pipeline includes: crawl → download → extract → index → persist.

    Parameters:
    - from_date: Start date in DD-MM-YYYY format
    - to_date: End date in DD-MM-YYYY format
    - apl_type: Optional filter for appeal type (sebi, irda, or pfrda)
    - limit: Optional limit on number of records to process (for testing)

    Returns:
    - count: Number of documents processed
    - status: Success/failure status
    - message: Detailed result message
    """
    try:
        from app.repositories.sat_metadata_repository import TableNotFoundError

        # Create crawler with optional appeal type filter
        crawler = SATCrawler(apl_type=apl_type) if apl_type else SATCrawler()

        # Create ingestion service
        service = SATIngestionService(crawler=crawler)

        # Run historical ingestion
        count = service.load_historical_data(from_date=from_date, limit=limit)

        return {
            "status": "success",
            "count": count,
            "message": f"SAT historical ingestion completed. Processed {count} documents from {from_date} to {to_date}."
        }

    except TableNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc)
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"SAT historical ingestion failed: {str(exc)}"
        )

@app.post("/api/v1/sat/ingest/incremental", tags=["SAT Ingestion"])
async def ingest_sat_incremental(
    apl_type: str = Query(None, description="Filter by appeal type: sebi, irda, or pfrda"),
    limit: int = Query(None, description="Limit number of records to process"),
):
    """
    Run incremental SAT ingestion from last run date to today.

    This endpoint triggers an incremental crawl of SAT case orders from the last
    recorded ingestion date to today. Use this for regular updates.

    Parameters:
    - apl_type: Optional filter for appeal type (sebi, irda, or pfrda)
    - limit: Optional limit on number of records to process (for testing)

    Returns:
    - count: Number of documents processed
    - status: Success/failure status
    - message: Detailed result message
    """
    try:
        from app.repositories.sat_metadata_repository import TableNotFoundError

        # Create crawler with optional appeal type filter
        crawler = SATCrawler(apl_type=apl_type) if apl_type else SATCrawler()

        # Create ingestion service
        service = SATIngestionService(crawler=crawler)

        # Run incremental ingestion
        count = service.load_incremental_data(limit=limit)

        return {
            "status": "success",
            "count": count,
            "message": f"SAT incremental ingestion completed. Processed {count} documents."
        }

    except TableNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc)
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"SAT incremental ingestion failed: {str(exc)}"
        )

@app.get("/api/v1/sat/status", tags=["SAT Ingestion"])
async def get_sat_status():
    """
    Get SAT ingestion status and statistics.

    Returns:
    - total_records: Total number of SAT records in metadata repository
    - pending_records: Number of records pending processing
    - last_run_date: Date of last successful ingestion
    - status: Current system status
    """
    try:
        from app.repositories.sat_metadata_repository import SATMetadataRepository, TableNotFoundError
        from app.repositories.ingestion_tracker_repository import IngestionTrackerRepository

        try:
            total_records = SATMetadataRepository.get_total_count()
            pending_records = len(SATMetadataRepository.get_pending(limit=None))
            last_run_date = IngestionTrackerRepository.get_last_run_date("SAT")

            return {
                "status": "success",
                "total_records": total_records,
                "pending_records": pending_records,
                "last_run_date": last_run_date.isoformat() if last_run_date else None,
                "message": "SAT ingestion status retrieved successfully"
            }
        except TableNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail=str(exc)
            )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve SAT status: {str(exc)}"
        )

# ── Auth & Users ────────────────────────────────────────────────────────
from app.api.auth.captcha_controller import router as captcha_router
from app.api.auth.auth_controller import router as auth_router
from app.exceptions.exception_handler import register_exception_handlers
from app.api.auth.user_controller import router as user_router
from app.api.auth.admin_controller import router as admin_router

register_exception_handlers(app)

app.include_router(captcha_router, prefix="/api/v1/captcha", tags=["Captcha"])
app.include_router(auth_router, prefix="/api/v1/auth", tags=["Authentication"])
app.include_router(user_router, prefix="/api/v1")
app.include_router(admin_router, prefix="/api/v1")


if __name__ == "__main__":
    from app.config.settings import settings

    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
    )
