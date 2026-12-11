#rag.py
import logging
from fastapi import APIRouter, Query, HTTPException, Depends
from services.search.rag_service import RAGService
from dependencies.auth_dependencies import get_current_user
from models.enf_user import User
from utils.date_utils import validate_and_format_dates
from repositories.search_history_repository import SearchHistoryRepository

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/rag", tags=["RAG"])

def get_rag_service():
    return RAGService()


@router.get("/health")
def home():
    return {"application": "Regulatory Intelligence API", "status": "UP", "version": "2.0.0"}


@router.get("/ask")
def ask(
    q: str = Query(..., description="Enter Regulatory Query"),
    from_date: str = Query(None, description="Start date (YYYY-MM-DD)"),
    to_date: str = Query(None, description="End date (YYYY-MM-DD)"),
    current_user: User = Depends(get_current_user),
    service: RAGService = Depends(get_rag_service)
):
    try:
        if from_date or to_date:
            from_date, to_date = validate_and_format_dates(from_date, to_date, "%d-%m-%Y")

        try:
            SearchHistoryRepository.upsert_query(str(current_user.user_id), q.strip(), "RAG_ASK")
        except Exception as e:
            logger.error(f"Failed to save RAG search history: {e}")

        return service.ask(q, from_date, to_date)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

from services.search.unified_rag_service import UnifiedRAGService
from fastapi.responses import StreamingResponse

def get_unified_rag_service():
    return UnifiedRAGService()


@router.get("/unified_ask")
def unified_ask(
    q: str = Query(..., description="Enter Regulatory Query"),
    from_date: str = Query(None, description="Start date (YYYY-MM-DD)"),
    to_date: str = Query(None, description="End date (YYYY-MM-DD)"),
    current_user: User = Depends(get_current_user),
    service: UnifiedRAGService = Depends(get_unified_rag_service)
):
    try:
        if from_date or to_date:
            from_date, to_date = validate_and_format_dates(from_date, to_date, "%d-%m-%Y")

        try:
            SearchHistoryRepository.upsert_query(str(current_user.user_id), q.strip(), "RAG_UNIFIED_ASK")
        except Exception as e:
            logger.error(f"Failed to save RAG search history: {e}")

        return service.ask(q, from_date, to_date)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/unified_ask_stream")
def unified_ask_stream(
    q: str = Query(..., description="Enter Regulatory Query"),
    from_date: str = Query(None, description="Start date (YYYY-MM-DD)"),
    to_date: str = Query(None, description="End date (YYYY-MM-DD)"),
    use_llm: bool = Query(False, description="Whether to include LLM AI summary"),
    current_user: User = Depends(get_current_user),
    service: UnifiedRAGService = Depends(get_unified_rag_service)
):
    try:
        if from_date or to_date:
            from_date, to_date = validate_and_format_dates(from_date, to_date, "%d-%m-%Y")

        try:
            SearchHistoryRepository.upsert_query(str(current_user.user_id), q.strip(), "RAG_UNIFIED_ASK")
        except Exception as e:
            logger.error(f"Failed to save RAG search history: {e}")

        stream_generator = (
            service.ask_stream(q, from_date, to_date)
            if use_llm
            else service.ask_stream_no_llm(q, from_date, to_date)
        )

        return StreamingResponse(
            stream_generator,
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"}
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/circular_ask_stream")
def circular_ask_stream(
    q: str = Query(..., description="Enter Regulatory Query"),
    from_date: str = Query(None, description="Start date (YYYY-MM-DD)"),
    to_date: str = Query(None, description="End date (YYYY-MM-DD)"),
    current_user: User = Depends(get_current_user),
    service: UnifiedRAGService = Depends(get_unified_rag_service)
):
    """
    Returns circular search results via SSE without calling the LLM.
    AI Summary is disabled — only documents are returned so the frontend
    can display circular results without showing any AI summary box.
    """
    try:
        if from_date or to_date:
            from_date, to_date = validate_and_format_dates(from_date, to_date, "%d-%m-%Y")

        try:
            SearchHistoryRepository.upsert_query(str(current_user.user_id), q.strip(), "RAG_CIRCULAR_ASK")
        except Exception as e:
            logger.error(f"Failed to save RAG search history: {e}")

        return StreamingResponse(
            service.ask_stream_no_llm(q, from_date, to_date),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"}
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
 