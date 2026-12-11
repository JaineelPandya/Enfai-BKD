import logging
from typing import List, Optional
from fastapi import APIRouter, Query, HTTPException, Depends
from services.search.search_service import SearchService
from dependencies.auth_dependencies import get_current_user, get_search_user
from models.enf_user import User
from utils.date_utils import validate_and_format_dates
from repositories.search_history_repository import SearchHistoryRepository
from repositories.query_bookmark_repository import QueryBookmarkRepository
from schemas.bookmark_request import BookmarkRequest

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/search", tags=["Unified Search"])


def get_search_service():
    return SearchService()


@router.get(
    "",
    summary="Search NSE, BSE and inspection records",
    description="Search the combined regulatory corpus. Use `q` for the query and optional `from_date` and `to_date` filters. The query is saved to the signed-in user's search history.",
)
@router.get(
    "/unified",
    summary="Search NSE, BSE and inspection records",
    description="Search the combined regulatory corpus. This is the explicit-path equivalent of `GET /api/v1/search`. Use `q` for the query and optional date filters.",
)
def search(
    q: str = Query(...),
    from_date: str = Query(None, description="Start date (DD-MM-YYYY)"),
    to_date: str = Query(None, description="End date (DD-MM-YYYY)"),
    authorities: Optional[List[str]] = Query(None, description="Filter by authority (e.g. NSE, BSE). Repeat the param for multiple: ?authorities=NSE&authorities=BSE"),
    current_user: Optional[User] = Depends(get_search_user),
    service: SearchService = Depends(get_search_service)
):
    try:
        if from_date or to_date:
            from_date, to_date = validate_and_format_dates(from_date, to_date, "%d-%m-%Y")

        if current_user is not None:
            try:
                SearchHistoryRepository.upsert_query(str(current_user.user_id), q.strip(), "UNIFIED_SEARCH")
            except Exception as e:
                logger.error(f"Failed to save search history: {e}")

        return service.search(q, from_date, to_date, authorities=authorities)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unified search failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/history", summary="View your recent searches", description="Returns recent search queries saved for the currently signed-in user.")
def get_history(current_user: User = Depends(get_current_user)):
    try:
        return SearchHistoryRepository.get_recent_queries(user_id=str(current_user.user_id))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/bookmarks", summary="Save a search query", description="Adds a query to the currently signed-in user's saved bookmarks.")
def add_bookmark(request: BookmarkRequest, current_user: User = Depends(get_current_user)):
    try:
        QueryBookmarkRepository.add_bookmark(str(current_user.user_id), request.query_text.strip())
        return {"message": "Bookmark added successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/bookmarks", summary="View saved search queries", description="Returns the currently signed-in user's bookmarked queries. Use `limit` to control how many are returned.")
def get_bookmarks(limit: int = Query(50), current_user: User = Depends(get_current_user)):
    try:
        return QueryBookmarkRepository.get_bookmarks(user_id=str(current_user.user_id), limit=limit)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.delete("/bookmarks/{bookmark_id}", summary="Delete a saved search query", description="Removes the specified bookmark belonging to the currently signed-in user.")
def remove_bookmark(bookmark_id: int, current_user: User = Depends(get_current_user)):
    try:
        QueryBookmarkRepository.remove_bookmark(str(current_user.user_id), bookmark_id)
        return {"message": "Bookmark removed successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
