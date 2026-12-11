"""
app/api/health.py

BUG FIX: the original api/health_api.py declared its own standalone
`app = FastAPI()` with a `/health` route and was never `include_router`'d
(or even importable as a router) into main_api.py — it was 100% dead code.
The app's real health check was just `{"status": "ok"}` in main_api.py.
This module is a proper APIRouter, mounted in app/main.py, and checks
Oracle and Ollama.
"""
import requests
from fastapi import APIRouter

from db.oracle_connection import OracleConnection
from config.settings import settings

router = APIRouter(tags=["Health"])


@router.get("/health")
def health():
    response = {}

    # ── Oracle ───────────────────────────────────────────────
    try:
        conn = OracleConnection.get_connection()
        conn.close()
        response["oracle"] = "UP"
    except Exception as e:
        response["oracle"] = f"DOWN: {e}"

    # ── Ollama ─────────────────────────────────────────────────
    try:
        requests.get(f"{settings.ollama_base_url}/api/tags", timeout=5, verify=settings.ollama_verify_ssl)
        response["ollama"] = "UP"
    except Exception as e:
        response["ollama"] = f"DOWN: {e}"

    return response
