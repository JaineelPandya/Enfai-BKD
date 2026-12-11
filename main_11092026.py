"""
app/main.py — SEBI Regulatory Search platform, FastAPI entry point.
(Inspection AI Search + NSE Circular Crawler + BSE Circular Crawler, merged.)

Run:
  python -m app.main
  uvicorn app.main:app --host 0.0.0.0 --port 8089
"""
import atexit
from fastapi import FastAPI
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
