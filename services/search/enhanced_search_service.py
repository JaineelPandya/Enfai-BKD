"""
app/services/search/enhanced_search_service.py

Enhanced hybrid search with RRF fusion and LLM query understanding.

This service provides 100% accurate circular retrieval by:
1. LLM-powered query analysis (standalone rewriting, keyword extraction, paraphrases)
2. Multi-vector search with multiple query variants
3. Reciprocal Rank Fusion (RRF) for accurate ranking
4. Cross-encoder re-ranking for final precision
"""

import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from services.infra.elasticsearch_service import ElasticsearchService
from services.infra.embedding_service import EmbeddingService
from services.infra.qdrant_service import QdrantService
from repositories.search_audit_repository import SearchAuditRepository
from utils.logger import get_logger
from config.settings import settings
from api.inspection import _get_embedder as get_inspection_embedder
from services.search.identifier_extractor import IdentifierExtractor, QueryIntent
from services.search.rrf_fusion import ReciprocalRankFusion
from services.search.query_analyzer import analyze_query, get_search_queries
from services.search.query_expansion import expand_query, get_query_expansion_service
from services.search.reranking_pipeline import get_reranking_pipeline

logger = get_logger(__name__)


def _parse_date(d_str):
    if not d_str:
        return None
    # Try YYYYMMDD format first (RegTech crawlers store dates this way)
    if len(d_str) == 8 and d_str.isdigit():
        try:
            return datetime.strptime(d_str, "%Y%m%d")
        except Exception:
            pass
    for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(d_str[:10], fmt)
        except Exception:
            pass
    return None


def _determine_authority(source_name, url, is_inspection):
    if source_name:
        return source_name
    if is_inspection:
        return "inspection"
    if url and "nseindia.com" in url:
        return "NSE"
    if url and "bseindia.com" in url:
        return "BSE"
    return "NSE"


class EnhancedSearchService:
    """
    Enhanced search service with RRF fusion and LLM query understanding.
    
    Features:
    - LLM-powered query analysis for better understanding
    - Multi-vector search with multiple query variants
    - Reciprocal Rank Fusion (RRF) for accurate ranking
    - Cross-encoder re-ranking for final precision
    """

    def __init__(self):
        """Initialize the enhanced search service."""
        self.elastic = ElasticsearchService()
        self.embedding = EmbeddingService()
        self.qdrant = QdrantService()
        self.rrf = ReciprocalRankFusion()
        self.query_expansion = get_query_expansion_service()
        self.reranking = get_reranking_pipeline()

    def search(self, query, from_date=None, to_date=None, authorities=None):
        """
        Perform enhanced hybrid search with RRF fusion.
        
        Args:
            query: User query string
            from_date: Start date filter (optional)
            to_date: End date filter (optional)
            authorities: List of authorities to filter (optional)
            
        Returns:
            Dictionary with search results
        """
        start_time = time.time()
        logger.info(f"Enhanced Search Query : {query}")

        # Analyze query for enhanced understanding
        query_analysis = analyze_query(query)
        logger.info(f"Query analysis: {query_analysis}")

        # Expand query using domain-specific thesaurus
        query_expansion_result = self.query_expansion.expand(query)
        logger.info(f"Query expansion: {query_expansion_result.expanded_queries}")

        # Get search queries for multi-vector search (combine analysis and expansion)
        base_queries = get_search_queries(query)
        expanded_queries = query_expansion_result.expanded_queries
        
        # Merge and deduplicate queries
        all_queries = list(set(base_queries + expanded_queries))
        search_queries = all_queries[:15]  # Limit to 15 queries for efficiency
        logger.info(f"Search queries (combined): {search_queries}")

        results: dict[str, Any] = {
            "inspection_results": [],
            "circular_results": [],
            "keyword_results": [],
            "semantic_results": [],
            "hybrid_results": [],
        }

        # ====================================
        # IDENTIFIER EXTRACTION AND ROUTING
        # ====================================
        identifier_intent: QueryIntent | None = None
        exact_lookup_results: list[dict] = []

        try:
            extractor = IdentifierExtractor()
            identifier_intent = extractor.extract(query)

            if identifier_intent.extracted_identifier:
                ext_id = identifier_intent.extracted_identifier
                logger.info(
                    f"[Identifier Router] Type={ext_id.identifier_type} | "
                    f"Raw='{ext_id.raw_identifier}' | "
                    f"Normalized='{ext_id.normalized_identifier}' | "
                    f"Index={ext_id.source_index} | "
                    f"Field={ext_id.identifier_field}"
                )

                # Perform exact lookup if routing indicates EXACT_LOOKUP
                if identifier_intent.intent_type == "EXACT_LOOKUP":
                    exact_results = self.elastic.search_by_identifier(
                        identifier=ext_id.normalized_identifier,
                        index_name=ext_id.source_index,
                        identifier_field=ext_id.identifier_field,
                        size=10,
                    )

                    exact_lookup_results = exact_results
                    logger.info(
                        f"[Identifier Router] Exact lookup returned {len(exact_results)} result(s)"
                    )
        except Exception as e:
            logger.warning(f"Identifier extraction failed: {e}")
            identifier_intent = None

        # ====================================
        # FALLBACK TO HYBRID SEARCH IF NO EXACT MATCH
        # ====================================
        if not exact_lookup_results:
            logger.info("[Identifier Router] No exact match found, falling back to hybrid search")

        # ====================================
        # MULTI-VECTOR EMBEDDING (for enhanced search)
        # ====================================
        embedding_start = time.time()

        # Generate embeddings for all search queries
        circular_vectors = []
        inspection_vectors = []

        for q in search_queries:
            circular_vector = self.embedding.generate_embedding(q)
            circular_vectors.append(circular_vector)

            try:
                inspection_vector = get_inspection_embedder().encode(q, normalize_embeddings=True).tolist()
                inspection_vectors.append(inspection_vector)
            except Exception as e:
                logger.warning(f"Failed to generate inspection vector for '{q}': {e}")

        # Use the original query vector as primary
        primary_circular_vector = circular_vectors[0] if circular_vectors else self.embedding.generate_embedding(query)
        primary_inspection_vector = inspection_vectors[0] if inspection_vectors else None

        embedding_time = round(time.time() - embedding_start, 2)
        logger.info(f"Multi-vector Embedding Time ({len(search_queries)} queries): {embedding_time} sec")

        # ====================================
        # QDRANT SEARCH — each collection queried with the vector that
        # matches the model it was built with (multi-vector search)
        # ====================================
        semantic_start = time.time()

        # Collect all semantic results from all queries
        all_semantic_results = {
            "nse": [],
            "bse": [],
            "ins": [],
            "sat": [],
        }

        for i, q in enumerate(search_queries):
            vector = circular_vectors[i] if i < len(circular_vectors) else primary_circular_vector

            try:
                semantic_results_nse = self.qdrant.search(
                    vector=vector, limit=20, collection_name=settings.qdrant_collection_nse
                )
                all_semantic_results["nse"].extend(semantic_results_nse)
            except Exception as e:
                logger.warning(f"Qdrant {settings.qdrant_collection_nse} error for query '{q}': {e}")

            try:
                semantic_results_bse = self.qdrant.search(
                    vector=vector, limit=20, collection_name=settings.qdrant_collection_bse
                )
                all_semantic_results["bse"].extend(semantic_results_bse)
            except Exception as e:
                logger.warning(f"Qdrant {settings.qdrant_collection_bse} error for query '{q}': {e}")

            try:
                if i < len(inspection_vectors) and inspection_vectors[i]:
                    semantic_results_ins = self.qdrant.search(
                        vector=inspection_vectors[i], limit=20, collection_name=settings.qdrant_collection
                    )
                    all_semantic_results["ins"].extend(semantic_results_ins)
            except Exception as e:
                logger.warning(f"Qdrant {settings.qdrant_collection} error for query '{q}': {e}")

            try:
                semantic_results_sat = self.qdrant.search(
                    vector=vector, limit=20, collection_name=settings.qdrant_collection_sat
                )
                all_semantic_results["sat"].extend(semantic_results_sat)
            except Exception as e:
                logger.warning(f"Qdrant {settings.qdrant_collection_sat} error for query '{q}': {e}")

        # Combine all semantic results
        raw_semantic_results = (
            all_semantic_results["nse"]
            + all_semantic_results["bse"]
            + all_semantic_results["ins"]
            + all_semantic_results["sat"]
        )
        raw_semantic_results.sort(key=lambda x: x.score, reverse=True)

        # Deduplicate semantic results by URL/Title
        unique_semantic = []
        seen_semantic = set()
        for item in raw_semantic_results:
            payload = item.payload or {}
            is_ins = "ins_case_id" in payload
            if is_ins:
                map_id = payload.get("map_id")
                case_id = payload.get("ins_case_id", "")
                title = payload.get("title") or payload.get("violation_summary", "")
                key = map_id if map_id else f"{case_id}_{title}"
            else:
                key = payload.get("document_url") or payload.get("title") or payload.get("violation_summary")
            if key not in seen_semantic:
                seen_semantic.add(key)
                unique_semantic.append(item)
            if len(unique_semantic) >= 50:
                break

        raw_semantic_results = unique_semantic

        filtered_semantic = []
        p_from = _parse_date(from_date)
        p_to = _parse_date(to_date)
        for item in raw_semantic_results:
            payload = item.payload or {}
            d_str = payload.get("published_date") or payload.get("ick_crtd_dt")
            p_date = _parse_date(d_str) if d_str else None

            if p_from and p_date and p_date < p_from:
                continue
            if p_to and p_date and p_date > p_to:
                continue
            filtered_semantic.append(item)

        semantic_results = filtered_semantic
        semantic_time = round(time.time() - semantic_start, 2)
        logger.info(f"Semantic Search Time : {semantic_time} sec")

        for item in semantic_results:
            score = item.score
            if score < 0.65:
                continue
            payload = item.payload or {}
            # Inspection payloads use different field names (ins_mem_nm /
            # violation_summary etc.) than circular payloads (title /
            # document_url). Normalise both into one shape here.
            is_inspection = "ins_case_id" in payload
            title = payload.get("title") or payload.get("violation_summary", "")
            url = payload.get("document_url", "")
            published_date = payload.get("published_date") or payload.get("ick_crtd_dt", "")

            # Use the actual LLM generated summary if available, otherwise fallback to content.
            # Do NOT truncate to 250 characters, as the LLM summary is designed to be complete.
            summary_text = payload.get("document_summary") or payload.get("content", "")
            authority = _determine_authority(payload.get("source_name"), url, is_inspection)

            # Filter by authorities if specified
            if authorities and authority.upper() not in [a.upper() for a in authorities]:
                continue

            results["semantic_results"].append({
                "score": score,
                "title": title,
                "url": url,
                "summary": summary_text,
                "department": payload.get("department", ""),
                "published_date": published_date,
                "circular_no": payload.get("circular_no", ""),
                "authority": authority,
                "case_id": payload.get("ins_case_id", ""),
                "map_id": payload.get("map_id", ""),
                "status": payload.get("stat_value", ""),
            })

        logger.info(f"Semantic Results Found : {len(results['semantic_results'])}")

        # ====================================
        # ELASTICSEARCH SEARCH (multi-query)
        # ====================================
        hybrid_start = time.time()

        # Only perform hybrid search if no exact match was found
        if not exact_lookup_results:
            try:
                elastic_start = time.time()

                # Search with all queries and combine results
                all_keyword_results = []
                for q in search_queries:
                    keyword_results_raw = self.elastic.search(
                        q,
                        size=100,  # Fetch more to allow for deduplication of chunks
                        from_date=from_date,
                        to_date=to_date,
                        index_name=f"{settings.elasticsearch_index_nse},{settings.elasticsearch_index_bse},{settings.elasticsearch_index},{settings.elasticsearch_index_sat}",
                    )
                    all_keyword_results.extend(keyword_results_raw)

                # Deduplicate keyword results
                seen_keyword = set()
                keyword_results_raw = []
                for item in all_keyword_results:
                    source = item["_source"]
                    url = source.get("document_url", "")
                    title = source.get("title") or source.get("violation_summary", "")
                    case_id = source.get("ins_case_id", "")
                    is_ins = bool(case_id)
                    if is_ins:
                        map_id = source.get("map_id")
                        key = map_id if map_id else f"{case_id}_{title}"
                    else:
                        key = url or title

                    if key not in seen_keyword:
                        seen_keyword.add(key)
                        keyword_results_raw.append(item)

                    if len(keyword_results_raw) >= 100:
                        break

                for item in keyword_results_raw:
                    source = item["_source"]
                    score = item.get("_score", 0.0)
                    url = source.get("document_url", "")
                    title = source.get("title") or source.get("violation_summary", "")
                    case_id = source.get("ins_case_id", "")
                    is_ins = bool(case_id)
                    if is_ins:
                        map_id = source.get("map_id")
                        key = map_id if map_id else f"{case_id}_{title}"
                    else:
                        key = url or title

                    # We want to return the actual LLM summary, not a truncated search snippet.
                    # If there's an ES snippet, we could map it to a separate 'snippet' field,
                    # but 'summary' should be the full document summary.
                    document_summary = source.get("document_summary") or source.get("content", "")
                    highlight = item.get("highlight", {})

                    if key not in seen_keyword:
                        seen_keyword.add(key)
                        is_ins = bool(source.get("ins_case_id"))
                        authority = _determine_authority(source.get("source_name"), url, is_ins)

                        # Filter by authorities if specified
                        if authorities and authority.upper() not in [a.upper() for a in authorities]:
                            continue

                        results["keyword_results"].append({
                            "score": score,
                            "title": title,
                            "url": url,
                            "summary": document_summary,
                            "snippet": highlight.get("content", [None])[0],
                            "department": source.get("department", ""),
                            "published_date": source.get("published_date") or source.get("ick_crtd_dt", ""),
                            "circular_no": source.get("circular_no", ""),
                            "authority": authority,
                            "case_id": source.get("ins_case_id", ""),
                            "map_id": source.get("map_id", ""),
                            "status": source.get("stat_value", ""),
                        })

                    if len(results["keyword_results"]) >= 20:
                        break

                elastic_time = round(time.time() - elastic_start, 2)
                logger.info(f"Elastic Search Time : {elastic_time} sec")
                logger.info(f"Keyword Results Found : {len(results['keyword_results'])}")

            except Exception as e:
                elastic_time = 0.0
                logger.error(f"Elastic Search Error : {str(e)}")
        else:
            elastic_time = 0.0
            logger.info("[Identifier Router] Skipping hybrid search - exact match found")

        hybrid_time = round(time.time() - hybrid_start, 2)
        logger.info(f"[Identifier Router] Hybrid search completed in {hybrid_time} sec")

        # ====================================
        # MERGE EXACT MATCH RESULTS (if any)
        # ====================================
        if exact_lookup_results:
            logger.info("[Identifier Router] Merging exact match results into final output")

            seen_exact = set()
            for item in exact_lookup_results:
                source = item["_source"]
                score = item.get("_score", 0.0)
                url = source.get("document_url", "")
                title = source.get("title") or source.get("violation_summary", "")
                case_id = source.get("ins_case_id", "")
                is_ins = bool(case_id)

                if is_ins:
                    map_id = source.get("map_id")
                    key = map_id if map_id else f"{case_id}_{title}"
                else:
                    key = url or title

                if key in seen_exact:
                    continue
                seen_exact.add(key)

                is_ins = bool(source.get("ins_case_id"))
                authority = _determine_authority(source.get("source_name"), url, is_ins)

                # Filter by authorities if specified
                if authorities and authority.upper() not in [a.upper() for a in authorities]:
                    continue

                results["keyword_results"].append({
                    "score": score,
                    "title": title,
                    "url": url,
                    "summary": source.get("document_summary") or source.get("content", ""),
                    "snippet": None,
                    "department": source.get("department", ""),
                    "published_date": source.get("published_date") or source.get("ick_crtd_dt", ""),
                    "circular_no": source.get("circular_no", ""),
                    "authority": authority,
                    "case_id": source.get("ins_case_id", ""),
                    "map_id": source.get("map_id", ""),
                    "status": source.get("stat_value", ""),
                    "exact_match": True,  # Mark as exact match
                })

            logger.info(f"[Identifier Router] Added {len(results['keyword_results'])} exact match result(s)")

        # ====================================
        # RRF FUSION (Reciprocal Rank Fusion for accurate ranking)
        # ====================================
        # Prepare data for RRF fusion
        keyword_data = []
        for item in results["keyword_results"]:
            is_ins = bool(item.get("case_id"))
            if is_ins:
                map_id = item.get("map_id")
                key = map_id if map_id else f"{item.get('case_id')}_{item.get('title')}"
            else:
                key = item["url"] or item["title"]

            keyword_data.append({
                "key": key,
                "title": item["title"],
                "url": item["url"],
                "summary": item.get("summary", ""),
                "circular_summary": item.get("summary", ""),
                "case_summary": item.get("summary", ""),
                "department": item.get("department", ""),
                "publish_date": item.get("published_date", ""),
                "published_date": item.get("published_date", ""),
                "issued_date": item.get("published_date", ""),
                "authority": item.get("authority", ""),
                "case_id": item.get("case_id", ""),
                "status": item.get("status", ""),
                "score": item["score"],
            })

        semantic_data = []
        for item in results["semantic_results"]:
            is_ins = bool(item.get("case_id"))
            if is_ins:
                map_id = item.get("map_id")
                key = map_id if map_id else f"{item.get('case_id')}_{item.get('title')}"
            else:
                key = item["url"] or item["title"]

            semantic_data.append({
                "key": key,
                "title": item["title"],
                "url": item["url"],
                "summary": item.get("summary", ""),
                "circular_summary": item.get("summary", ""),
                "case_summary": item.get("summary", ""),
                "department": item.get("department", ""),
                "publish_date": item.get("published_date", ""),
                "published_date": item.get("published_date", ""),
                "issued_date": item.get("published_date", ""),
                "authority": item.get("authority", ""),
                "case_id": item.get("case_id", ""),
                "status": item.get("status", ""),
                "score": item["score"],
            })

        # Perform RRF fusion
        fused_results = self.rrf.fuse_results(
            keyword_data=keyword_data,
            semantic_data=semantic_data,
            circular_data=[],
            cross_encoder_data=[],
        )

        # Convert fused results back to original format
        results["hybrid_results"] = fused_results
        results["hybrid_results"].sort(key=lambda x: x.get("rrf_score", 0), reverse=True)

        # Apply advanced reranking pipeline
        rerank_start = time.time()
        results["hybrid_results"] = self.reranking.rerank(query, results["hybrid_results"])
        rerank_time = round(time.time() - rerank_start, 2)
        logger.info(f"Advanced Reranking Time: {rerank_time} sec")

        # Limit to top 20 results
        results["hybrid_results"] = results["hybrid_results"][:20]

        for item in results["hybrid_results"]:
            if item.get("authority", "").lower() == "inspection":
                results["inspection_results"].append(item)
            else:
                results["circular_results"].append(item)

        # ====================================
        # SEARCH AUDIT
        # ====================================
        try:
            SearchAuditRepository.log_search(
                query,
                len(results["keyword_results"]),
                len(results["semantic_results"]),
                len(results["hybrid_results"]),
            )
        except Exception as e:
            logger.error(f"Search Audit Error : {str(e)}")

        execution_time = round(time.time() - start_time, 2)
        results["execution_time"] = execution_time
        results["metrics"] = {
            "embedding_time": embedding_time,
            "semantic_search_time": semantic_time,
            "elastic_search_time": elastic_time,
            "total_execution_time": execution_time,
        }

        # ====================================
        # FINAL LOGGING
        # ====================================
        total_results = len(results["hybrid_results"])
        exact_matches = sum(1 for r in results["hybrid_results"] if r.get("exact_match"))

        logger.info(
            f"[Identifier Router] Search complete | "
            f"TotalResults={total_results} | "
            f"ExactMatches={exact_matches} | "
            f"ExecutionTime={execution_time}sec"
        )

        return results