"""
app/api/enhanced_rag.py
Enhanced RAG API endpoint with all improvements for accurate and relevant answers.

Enhancements:
1. Advanced query understanding with entity detection
2. Dynamic weighting and better fusion
3. Multi-stage re-ranking pipeline
4. Context-aware retrieval with department filtering
5. Enhanced hallucination prevention with confidence scoring
6. Source citation tracking
7. Answer quality validation
"""

import logging
from fastapi import APIRouter, Query, HTTPException, Depends
from services.search.enhanced_unified_rag_service import EnhancedUnifiedRAGService
from dependencies.auth_dependencies import get_current_user
from models.enf_user import User
from utils.date_utils import validate_and_format_dates
from repositories.search_history_repository import SearchHistoryRepository

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/enhanced_rag", tags=["Enhanced RAG"])


def get_enhanced_rag_service():
    """Get enhanced RAG service instance."""
    return EnhancedUnifiedRAGService()


@router.get("/health")
def enhanced_health():
    """Health check for enhanced RAG service."""
    return {
        "application": "Enhanced Regulatory Intelligence API",
        "status": "UP",
        "version": "3.0.0",
        "features": [
            "advanced_query_understanding",
            "dynamic_weighting",
            "multi_stage_reranking",
            "context_aware_retrieval",
            "enhanced_hallucination_prevention",
            "confidence_scoring",
            "source_citation_tracking",
        ]
    }


@router.get("/ask")
def enhanced_ask(
    q: str = Query(..., description="Enter Regulatory Query"),
    from_date: str = Query(None, description="Start date (YYYY-MM-DD)"),
    to_date: str = Query(None, description="End date (YYYY-MM-DD)"),
    include_inspection: bool = Query(True, description="Whether to include inspection cases"),
    authorities: str = Query(None, description="Comma-separated list of authorities (NSE,BSE,SEBI,SAT)"),
    current_user: User = Depends(get_current_user),
    service: EnhancedUnifiedRAGService = Depends(get_enhanced_rag_service)
):
    """
    Enhanced RAG endpoint with advanced query understanding and confidence scoring.
    
    Features:
    - Advanced entity detection and intent classification
    - Dynamic weighting based on query type
    - Multi-stage re-ranking pipeline
    - Context-aware retrieval with department filtering
    - Enhanced hallucination prevention
    - Confidence scoring for answers
    - Source citation tracking
    """
    try:
        if from_date or to_date:
            from_date, to_date = validate_and_format_dates(from_date, to_date, "%d-%m-%Y")
        
        # Parse authorities
        authorities_list = None
        if authorities:
            authorities_list = [a.strip() for a in authorities.split(",") if a.strip()]
        
        try:
            SearchHistoryRepository.upsert_query(
                str(current_user.user_id), q.strip(), "ENHANCED_RAG_ASK"
            )
        except Exception as e:
            logger.error(f"Failed to save enhanced RAG search history: {e}")
        
        return service.ask(q, from_date, to_date, include_inspection, authorities_list)
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/ask_stream")
def enhanced_ask_stream(
    q: str = Query(..., description="Enter Regulatory Query"),
    from_date: str = Query(None, description="Start date (YYYY-MM-DD)"),
    to_date: str = Query(None, description="End date (YYYY-MM-DD)"),
    include_inspection: bool = Query(True, description="Whether to include inspection cases"),
    authorities: str = Query(None, description="Comma-separated list of authorities (NSE,BSE,SEBI,SAT)"),
    current_user: User = Depends(get_current_user),
    service: EnhancedUnifiedRAGService = Depends(get_enhanced_rag_service)
):
    """
    Stream enhanced RAG results with progress updates.
    
    Returns SSE stream with:
    - Progress updates (10%, 40%, 85%, 100%)
    - Final response with confidence score and hallucination detection
    """
    try:
        if from_date or to_date:
            from_date, to_date = validate_and_format_dates(from_date, to_date, "%d-%m-%Y")
        
        # Parse authorities
        authorities_list = None
        if authorities:
            authorities_list = [a.strip() for a in authorities.split(",") if a.strip()]
        
        try:
            SearchHistoryRepository.upsert_query(
                str(current_user.user_id), q.strip(), "ENHANCED_RAG_ASK_STREAM"
            )
        except Exception as e:
            logger.error(f"Failed to save enhanced RAG search history: {e}")
        
        return service.ask_stream(q, from_date, to_date, include_inspection, authorities_list)
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/ask_stream_no_llm")
def enhanced_ask_stream_no_llm(
    q: str = Query(..., description="Enter Regulatory Query"),
    from_date: str = Query(None, description="Start date (YYYY-MM-DD)"),
    to_date: str = Query(None, description="End date (YYYY-MM-DD)"),
    include_inspection: bool = Query(True, description="Whether to include inspection cases"),
    authorities: str = Query(None, description="Comma-separated list of authorities (NSE,BSE,SEBI,SAT)"),
    current_user: User = Depends(get_current_user),
    service: EnhancedUnifiedRAGService = Depends(get_enhanced_rag_service)
):
    """
    Stream enhanced RAG results without LLM (for circular-only display).
    
    Returns SSE stream with:
    - Progress updates
    - Documents and inspection cases without AI summary
    """
    try:
        if from_date or to_date:
            from_date, to_date = validate_and_format_dates(from_date, to_date, "%d-%m-%Y")
        
        # Parse authorities
        authorities_list = None
        if authorities:
            authorities_list = [a.strip() for a in authorities.split(",") if a.strip()]
        
        try:
            SearchHistoryRepository.upsert_query(
                str(current_user.user_id), q.strip(), "ENHANCED_RAG_ASK_STREAM_NO_LLM"
            )
        except Exception as e:
            logger.error(f"Failed to save enhanced RAG search history: {e}")
        
        return service.ask_stream_no_llm(q, from_date, to_date, include_inspection, authorities_list)
    
    except HTTPException:
        raise
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/circular_ask_stream")
def enhanced_circular_ask_stream(
    q: str = Query(..., description="Enter Regulatory Query"),
    from_date: str = Query(None, description="Start date (YYYY-MM-DD)"),
    to_date: str = Query(None, description="End date (YYYY-MM-DD)"),
    authorities: str = Query(None, description="Comma-separated list of authorities (NSE,BSE,SEBI,SAT)"),
    current_user: User = Depends(get_current_user),
    service: EnhancedUnifiedRAGService = Depends(get_enhanced_rag_service)
):
    """
    Returns circular search results via SSE without calling the LLM.
    AI Summary is disabled — only documents are returned so the frontend
    can display circular results without showing any AI summary box.
    """
    try:
        if from_date or to_date:
            from_date, to_date = validate_and_format_dates(from_date, to_date, "%d-%m-%Y")
        
        # Parse authorities
        authorities_list = None
        if authorities:
            authorities_list = [a.strip() for a in authorities.split(",") if a.strip()]
        
        try:
            SearchHistoryRepository.upsert_query(
                str(current_user.user_id), q.strip(), "ENHANCED_RAG_CIRCULAR_ASK"
            )
        except Exception as e:
            logger.error(f"Failed to save enhanced RAG search history: {e}")
        
        return service.ask_stream_no_llm(q, from_date, to_date, include_inspection=False, authorities=authorities_list)
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/search_only")
def enhanced_search_only(
    q: str = Query(..., description="Enter Regulatory Query"),
    from_date: str = Query(None, description="Start date (YYYY-MM-DD)"),
    to_date: str = Query(None, description="End date (YYYY-MM-DD)"),
    include_inspection: bool = Query(True, description="Whether to include inspection cases"),
    authorities: str = Query(None, description="Comma-separated list of authorities (NSE,BSE,SEBI,SAT)"),
    current_user: User = Depends(get_current_user),
    service: EnhancedUnifiedRAGService = Depends(get_enhanced_rag_service)
):
    """
    Returns only search results without AI summary generation.
    Useful for debugging or when only retrieval is needed.
    
    Returns:
    - Search results with confidence scores
    - Evaluation metrics (NDCG@K, MRR, Recall@K)
    - Query understanding details
    """
    try:
        if from_date or to_date:
            from_date, to_date = validate_and_format_dates(from_date, to_date, "%d-%m-%Y")
        
        # Parse authorities
        authorities_list = None
        if authorities:
            authorities_list = [a.strip() for a in authorities.split(",") if a.strip()]
        
        try:
            SearchHistoryRepository.upsert_query(
                str(current_user.user_id), q.strip(), "ENHANCED_RAG_SEARCH_ONLY"
            )
        except Exception as e:
            logger.error(f"Failed to save enhanced RAG search history: {e}")
        
        # Run search without LLM
        search_results, deduped = service._run_search(q, from_date, to_date, include_inspection, authorities_list)
        all_cases, all_circulars = service._split_results(deduped)
        
        # Apply re-ranking
        if all_cases:
            all_cases, _ = service.search.rerank_items(
                query=q,
                items=all_cases,
                text_fn=lambda x: f"{x.get('title', '')} {x.get('summary', '')}",
                min_score=0.55,
                rel_delta=0.30,
            )
        
        if all_circulars:
            all_circulars, _ = service.search.rerank_items(
                query=q,
                items=all_circulars,
                text_fn=lambda x: f"{x.get('title', '')} {x.get('summary', '')}",
                min_score=0.55,
                rel_delta=0.30,
            )
        
        # Filter by relevance
        all_cases = service._filter_by_relevance(all_cases)
        all_circulars = service._filter_by_relevance(all_circulars)
        
        # Apply score gap detection
        all_cases = service._apply_score_gap_detection(all_cases)
        all_circulars = service._apply_score_gap_detection(all_circulars)
        
        # Compute evaluation metrics
        query_type = search_results.get("query_type", "conceptual")
        eval_metrics = service.compute_evaluation_metrics(search_results, query_type, k=5)
        
        return {
            "query": q,
            "search_results": search_results,
            "retrieved_chunks": len(all_cases) + len(all_circulars),
            "inspection_cases": all_cases,
            "circulars": all_circulars,
            "evaluation_metrics": eval_metrics,
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))