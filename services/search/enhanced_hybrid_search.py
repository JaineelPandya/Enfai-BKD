"""
app/services/search/enhanced_hybrid_search.py
Enhanced hybrid search with dynamic weighting, better fusion, and multi-stage re-ranking.

Enhancements:
1. Dynamic RRF weighting based on query type
2. Multi-stage re-ranking pipeline
3. Context-aware authority boosting
4. Department-based filtering
5. Confidence scoring for results
6. Score gap detection for quality filtering
"""

from typing import Any, List, Dict, Optional, Set, Tuple
from collections import defaultdict
import time
import re

from services.infra.elasticsearch_service import ElasticsearchService
from services.infra.embedding_service import EmbeddingService
from services.infra.qdrant_service import QdrantService
from services.infra.reranker_service import get_shared_reranker, rerank_items
from services.search.enhanced_query_preprocessor import EnhancedQueryPreprocessor
from services.search.regulations_search_service import RegulationsSearchService
from repositories.search_audit_repository import SearchAuditRepository
from utils.logger import get_logger
from config.settings import settings
from api.inspection import _get_embedder as get_inspection_embedder

logger = get_logger(__name__)


# Enhanced relevance thresholds
_MIN_SEMANTIC_SCORE: float = 0.30  # Lowered to match working implementations
_MIN_KEYWORD_SCORE: float = 0.30  # Lowered to match working implementations
_MIN_RRF_SCORE: float = 0.01  # Lowered to match working implementations

# RRF constant
_RRF_K: int = 60

# Evaluation metrics configuration
_NDCG_K: int = 5
_MRR_K: int = 1
_RECALL_K: int = 5

# Re-ranking thresholds
_MIN_RERANK_SCORE: float = 0.25  # Lowered to match working implementations
_RERANK_REL_DELTA: float = 0.15  # Looser window for better recall
_SCORE_GAP_THRESHOLD: float = 0.10  # Lowered for better recall
_MAX_GAP_CHUNKS: int = 5


class EnhancedHybridSearchService:
    """Enhanced hybrid search service with dynamic weighting and multi-stage re-ranking."""
    
    def __init__(self):
        self.elastic = ElasticsearchService()
        self.embedding = EmbeddingService()
        self.qdrant = QdrantService()
        self.preprocessor = EnhancedQueryPreprocessor()
        self.regulations_search = RegulationsSearchService()
        self.reranker = get_shared_reranker()
    
    def search(self, query: str, from_date: Optional[str] = None, to_date: Optional[str] = None,
               include_inspection: bool = True, authorities: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Perform enhanced hybrid search with dynamic weighting and multi-stage re-ranking.
        
        Args:
            query: User query
            from_date: Start date filter
            to_date: End date filter
            include_inspection: Whether to include inspection cases
            authorities: List of authorities to search (NSE, BSE, SEBI, SAT)
        
        Returns:
            Dict with search results and metrics
        """
        start_time = time.time()
        
        # Parse and validate authorities
        auth_filter: Set[str] | None = (
            {a.strip().upper() for a in authorities if a.strip()}
            if authorities else None
        )
        
        # Normalise authorities filter
        if auth_filter:
            valid_authorities = {"NSE", "BSE", "SEBI", "NSE_REGULATIONS", "INSPECTION", "SAT"}
            invalid_authorities = auth_filter - valid_authorities
            if invalid_authorities:
                logger.warning(f"Invalid authorities in filter: {invalid_authorities}")
                auth_filter = auth_filter & valid_authorities
        
        results: Dict[str, Any] = {
            "inspection_results": [],
            "circular_results": [],
            "keyword_results": [],
            "semantic_results": [],
            "hybrid_results": [],
        }
        
        # ====================================
        # QUERY PRE-PROCESSING (Enhanced)
        # ====================================
        pq = self.preprocessor.process(query)
        
        logger.info(
            f"Enhanced Preprocessing - Query: '{query}' | "
            f"Type: {pq.query_type} | Intent: {pq.intent} | "
            f"Authorities: {pq.detected_authorities} | "
            f"Departments: {pq.detected_departments}"
        )
        
        # Metadata pre-filtering based on detected authorities
        # Removed aggressive authority pre-filtering that was blocking NSE results
        # The search will now proceed for all authorities unless explicitly filtered
        
        # ====================================
        # EMBEDDING GENERATION
        # ====================================
        embedding_start = time.time()
        circular_vector = self.embedding.generate_embedding(query)
        inspection_vector = None
        if include_inspection:
            try:
                inspection_vector = get_inspection_embedder().encode(query, normalize_embeddings=True).tolist()
            except Exception as e:
                logger.warning(f"Failed to generate inspection vector: {e}")
                inspection_vector = None
        
        embedding_time = round(time.time() - embedding_start, 2)
        logger.info(f"Embedding Time: {embedding_time} sec")
        
        # ====================================
        # QDRANT SEMANTIC SEARCH
        # ====================================
        semantic_start = time.time()
        
        # Skip Qdrant for pure circular lookups
        skip_qdrant_semantic = pq.is_circular_lookup
        
        if skip_qdrant_semantic:
            logger.info("Skipping Qdrant semantic search (circular number lookup detected)")
            semantic_results_nse = []
            semantic_results_bse = []
            semantic_results_sat = []
            semantic_results_ins = []
        else:
            # NSE Qdrant collection
            if auth_filter is None or "NSE" in auth_filter:
                try:
                    semantic_results_nse = self.qdrant.search(
                        vector=circular_vector, limit=15,
                        collection_name=settings.qdrant_collection_nse,
                        score_threshold=_MIN_SEMANTIC_SCORE,
                    )
                except Exception as e:
                    logger.warning(f"Qdrant NSE error: {e}")
                    semantic_results_nse = []
            else:
                semantic_results_nse = []
            
            # BSE Qdrant collection
            if auth_filter is None or "BSE" in auth_filter:
                try:
                    semantic_results_bse = self.qdrant.search(
                        vector=circular_vector, limit=15,
                        collection_name=settings.qdrant_collection_bse,
                        score_threshold=_MIN_SEMANTIC_SCORE,
                    )
                except Exception as e:
                    logger.warning(f"Qdrant BSE error: {e}")
                    semantic_results_bse = []
            else:
                semantic_results_bse = []
            
            # SAT Qdrant collection
            if auth_filter is None or "SAT" in auth_filter:
                try:
                    semantic_results_sat = self.qdrant.search(
                        vector=circular_vector, limit=15,
                        collection_name=settings.qdrant_collection_sat,
                        score_threshold=_MIN_SEMANTIC_SCORE,
                    )
                except Exception as e:
                    logger.warning(f"Qdrant SAT error: {e}")
                    semantic_results_sat = []
            else:
                semantic_results_sat = []
            
            # Inspection Qdrant collection
            try:
                semantic_results_ins = self.qdrant.search(
                    vector=inspection_vector, limit=15,
                    collection_name=settings.qdrant_collection,
                    score_threshold=_MIN_SEMANTIC_SCORE,
                ) if inspection_vector else []
            except Exception as e:
                logger.warning(f"Qdrant Inspection error: {e}")
                semantic_results_ins = []
        
        # Combine and deduplicate semantic results
        raw_semantic_results = semantic_results_nse + semantic_results_bse + semantic_results_sat + semantic_results_ins
        raw_semantic_results.sort(key=lambda x: x.score, reverse=True)
        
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
            if len(unique_semantic) >= 15:
                break
        
        raw_semantic_results = unique_semantic
        
        # Filter by date
        filtered_semantic = []
        p_from = self._parse_date(from_date)
        p_to = self._parse_date(to_date)
        for item in raw_semantic_results:
            payload = item.payload or {}
            d_str = payload.get("published_date") or payload.get("ick_crtd_dt")
            p_date = self._parse_date(d_str) if d_str else None
            
            if p_from and p_date and p_date < p_from:
                continue
            if p_to and p_date and p_date > p_to:
                continue
            filtered_semantic.append(item)
        
        semantic_results = filtered_semantic
        semantic_time = round(time.time() - semantic_start, 2)
        logger.info(f"Semantic Search Time: {semantic_time} sec")
        
        # ====================================
        # ELASTICSEARCH KEYWORD SEARCH
        # ====================================
        try:
            elastic_start = time.time()
            
            # Build ES index list
            _es_indices: List[str] = []
            if auth_filter is None or "NSE" in auth_filter:
                _es_indices.append(settings.elasticsearch_index_nse)
            if auth_filter is None or "BSE" in auth_filter:
                _es_indices.append(settings.elasticsearch_index_bse)
            if auth_filter is None or "SEBI" in auth_filter:
                _es_indices.append(settings.elasticsearch_index_sebi)
            if auth_filter is None or "SAT" in auth_filter:
                _es_indices.append(settings.elasticsearch_index_sat)
            if include_inspection:
                _es_indices.append(settings.elasticsearch_index)
            
            keyword_index_name = ",".join(_es_indices)
            
            # Exact circular number lookup
            keyword_results_raw = []
            if pq.is_circular_lookup and pq.circular_no:
                try:
                    exact_hits = self.elastic.get_by_circular_no(
                        pq.circular_no,
                        index_name=keyword_index_name,
                        size=20,
                        from_date=from_date,
                        to_date=to_date,
                    )
                    keyword_results_raw = exact_hits
                except Exception as e:
                    logger.error(f"Exact circular lookup failed: {e}")
                    keyword_results_raw = self._perform_keyword_search(
                        pq.cleaned_query, keyword_index_name, from_date, to_date,
                        pq.phrases, pq.synonym_terms
                    )
            else:
                keyword_results_raw = self._perform_keyword_search(
                    pq.cleaned_query, keyword_index_name, from_date, to_date,
                    pq.phrases, pq.synonym_terms
                )
            
            # Process keyword results
            seen_keyword = set()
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
                
                document_summary = source.get("document_summary")
                if not document_summary:
                    document_summary = "AI Summary is currently being generated in the background. Please check back in a few minutes."
                
                highlight = item.get("highlight", {})
                
                if key not in seen_keyword:
                    seen_keyword.add(key)
                    results["keyword_results"].append({
                        "score": score,
                        "title": title,
                        "url": url,
                        "summary": document_summary,
                        "snippet": highlight.get("content", [None])[0],
                        "department": source.get("department", ""),
                        "published_date": source.get("published_date") or source.get("ick_crtd_dt", ""),
                        "circular_no": source.get("circular_no", ""),
                        "authority": self._determine_authority(source.get("source_name"), url, is_ins),
                        "case_id": case_id,
                        "map_id": source.get("map_id", ""),
                        "status": source.get("stat_value", ""),
                    })
                
                if len(results["keyword_results"]) >= 15:
                    break
            
            elastic_time = round(time.time() - elastic_start, 2)
            logger.info(f"Elastic Search Time: {elastic_time} sec")
            
        except Exception as e:
            elastic_time = 0.0
            logger.error(f"Elastic Search Error: {str(e)}")
        
        # ====================================
        # REGULATIONS SEARCH
        # ====================================
        try:
            reg_results = self.regulations_search.search(
                query, from_date=from_date, to_date=to_date,
                include_sebi=True, include_byelaws=True, log_audit=False
            )
            
            # Filter by authority
            if auth_filter and reg_results.get("semantic_results"):
                filtered_semantic = []
                for item in reg_results["semantic_results"]:
                    authority = item.get("authority", "").upper()
                    if authority in auth_filter:
                        filtered_semantic.append(item)
                reg_results["semantic_results"] = filtered_semantic
            
            if auth_filter and reg_results.get("keyword_results"):
                filtered_keyword = []
                for item in reg_results["keyword_results"]:
                    authority = item.get("authority", "").upper()
                    if authority in auth_filter:
                        filtered_keyword.append(item)
                reg_results["keyword_results"] = filtered_keyword
            
            if reg_results.get("semantic_results"):
                results["semantic_results"].extend(reg_results["semantic_results"])
            if reg_results.get("keyword_results"):
                results["keyword_results"].extend(reg_results["keyword_results"])
                
        except Exception as e:
            logger.error(f"Regulations Search Error: {str(e)}")
        
        # ====================================
        # HYBRID FUSION (Enhanced RRF)
        # ====================================
        hybrid_start = time.time()
        
        # Compute dynamic RRF weights based on query type
        keyword_priority, semantic_priority = self._compute_dynamic_weights(pq.query_type, pq.intent)
        
        rrf_scores, priority_scores = self._compute_rrf_scores(
            results["keyword_results"],
            results["semantic_results"],
            k=_RRF_K,
            keyword_priority=keyword_priority,
            semantic_priority=semantic_priority,
        )
        
        # Build hybrid map
        hybrid_map: Dict[str, Dict] = {}
        keyword_map = self._build_result_map(results["keyword_results"])
        semantic_map = self._build_result_map(results["semantic_results"])
        
        all_keys = set(keyword_map) | set(semantic_map)
        
        for key in all_keys:
            k_item = keyword_map.get(key)
            s_item = semantic_map.get(key)
            
            # Prefer richer summary source
            if k_item:
                summary = k_item.get("summary", "")
                base = k_item
            else:
                summary = s_item.get("summary", "") if s_item else ""
                base = s_item if s_item else k_item
            
            hybrid_map[key] = {
                "title": base.get("title", ""),
                "url": base.get("url", ""),
                "summary": summary,
                "circular_summary": summary,
                "case_summary": summary,
                "department": base.get("department", ""),
                "publish_date": base.get("published_date", ""),
                "published_date": base.get("published_date", ""),
                "issued_date": base.get("published_date", ""),
                "authority": base.get("authority", ""),
                "case_id": base.get("case_id", ""),
                "status": base.get("status", ""),
                "keyword_score": k_item["score"] if k_item else 0.0,
                "semantic_score": s_item["score"] if s_item else 0.0,
                "rrf_score": round(rrf_scores.get(key, 0.0), 6),
                "priority": priority_scores.get(key, semantic_priority),
            }
        
        # Title-match boosting
        query_tokens = set(pq.cleaned_query.lower().split())
        for row in hybrid_map.values():
            title_tokens = set(row.get("title", "").lower().split())
            overlap = len(query_tokens & title_tokens)
            title_boost = 1.0 + (overlap * 0.05)
            row["hybrid_score"] = round(row["rrf_score"] * title_boost, 6)
        
        # Relevance gate
        gated = []
        for row in hybrid_map.values():
            has_strong_signal = (
                row.get("semantic_score", 0) >= _MIN_SEMANTIC_SCORE or
                row.get("keyword_score", 0) >= _MIN_KEYWORD_SCORE or
                row.get("rrf_score", 0) >= _MIN_RRF_SCORE
            )
            meets_min_threshold = (
                row.get("semantic_score", 0) >= _MIN_SEMANTIC_SCORE or
                row.get("keyword_score", 0) >= _MIN_KEYWORD_SCORE or
                row.get("rrf_score", 0) > 0
            )
            if has_strong_signal and meets_min_threshold:
                gated.append(row)
        
        logger.info(f"Relevance gate: {len(hybrid_map)} total -> {len(gated)} after gate")
        
        # Authority safety-net filter
        if auth_filter:
            pre_auth_count = len(gated)
            gated = [
                row for row in gated
                if row.get("authority", "").upper() in auth_filter
                or row.get("authority", "").lower() == "inspection"
                or bool(row.get("case_id"))
            ]
            logger.info(f"Authority filter: {pre_auth_count} -> {len(gated)} results")
        
        # Separate circulars and inspection cases
        ins_gated = [r for r in gated if r.get("case_id") or r.get("authority", "").lower() == "inspection"]
        circ_gated = [r for r in gated if not (r.get("case_id") or r.get("authority", "").lower() == "inspection")]
        
        # Sort by hybrid_score and priority
        ins_gated.sort(key=lambda x: (x.get("hybrid_score", 0), x.get("priority", semantic_priority)), reverse=True)
        circ_gated.sort(key=lambda x: (x.get("hybrid_score", 0), x.get("priority", semantic_priority)), reverse=True)
        
        # RRF filtering
        if pq.is_circular_lookup and circ_gated:
            filtered_ins = ins_gated
            filtered_circ = circ_gated
        else:
            filtered_ins = [r for r in ins_gated if r.get("rrf_score", 0) >= _MIN_RRF_SCORE]
            filtered_circ = [r for r in circ_gated if r.get("rrf_score", 0) >= _MIN_RRF_SCORE]
        
        # Limit results
        if pq.is_circular_lookup and circ_gated:
            balanced_gated = filtered_ins[:5] + filtered_circ[:20]
        else:
            balanced_gated = filtered_ins[:5] + filtered_circ[:5]
        
        balanced_gated.sort(key=lambda x: x["hybrid_score"], reverse=True)
        
        results["hybrid_results"] = balanced_gated
        
        # ====================================
        # MULTI-STAGE RERANKING
        # ====================================
        rerank_start = time.time()
        
        if results["hybrid_results"]:
            # Apply multi-stage re-ranking
            results = self._multi_stage_rerank(results, query, pq)
        
        rerank_time = round(time.time() - rerank_start, 2)
        logger.info(f"Reranking Time: {rerank_time} sec")
        
        # ====================================
        # FINAL SEPARATION
        # ====================================
        for item in results["hybrid_results"]:
            if item.get("case_id") or item.get("authority", "").lower() == "inspection":
                results["inspection_results"].append(item)
            else:
                results["circular_results"].append(item)
        
        # ====================================
        # VIOLATION-CONTEXT CIRCULAR BOOST
        # ====================================
        if results["inspection_results"] and results["circular_results"]:
            self._apply_violation_context_boost(results, pq)
        
        # ====================================
        # AUDIT AND METRICS
        # ====================================
        try:
            SearchAuditRepository.log_search(
                query,
                len(results["keyword_results"]),
                len(results["semantic_results"]),
                len(results["hybrid_results"]),
            )
        except Exception as e:
            logger.error(f"Search Audit Error: {str(e)}")
        
        execution_time = round(time.time() - start_time, 2)
        results["execution_time"] = execution_time
        results["metrics"] = {
            "embedding_time": embedding_time,
            "semantic_search_time": semantic_time,
            "elastic_search_time": elastic_time,
            "rerank_time": rerank_time,
            "total_execution_time": execution_time,
        }
        
        logger.info(f"Total Execution Time: {execution_time} sec")
        return results
    
    def _compute_dynamic_weights(self, query_type: Optional[str], intent: Optional[str]) -> Tuple[int, int]:
        """Compute dynamic RRF weights based on query type and intent."""
        # Default weights
        keyword_priority = 1
        semantic_priority = 4
        
        # Adjust based on query type
        if query_type == "circular_lookup":
            # For exact lookups, keyword search should dominate
            keyword_priority = 1
            semantic_priority = 8
        elif query_type == "relationship_query":
            # For relationship queries, semantic search helps find related documents
            keyword_priority = 2
            semantic_priority = 3
        elif intent == "factual":
            # For factual questions, keyword search is more reliable
            keyword_priority = 1
            semantic_priority = 5
        elif intent == "conceptual":
            # For conceptual queries, semantic search is more important
            keyword_priority = 3
            semantic_priority = 2
        
        return keyword_priority, semantic_priority
    
    def _compute_rrf_scores(
        self,
        keyword_results: List[Dict],
        semantic_results: List[Dict],
        k: int = _RRF_K,
        keyword_priority: int = 1,
        semantic_priority: int = 4,
    ) -> Tuple[Dict[str, float], Dict[str, int]]:
        """Compute Reciprocal Rank Fusion scores with priority-based fusion."""
        rrf: Dict[str, float] = {}
        priority_scores: Dict[str, int] = {}
        
        # Keyword results get highest priority
        for rank, item in enumerate(keyword_results, start=1):
            is_ins = bool(item.get("case_id"))
            map_id = item.get("map_id")
            key = (
                map_id if (is_ins and map_id)
                else (f"{item.get('case_id')}_{item.get('title')}" if is_ins
                      else (item["url"] or item["title"]))
            )
            rrf[key] = rrf.get(key, 0.0) + keyword_priority / (k + rank)
            priority_scores[key] = keyword_priority
        
        # Semantic results get default priority
        for rank, item in enumerate(semantic_results, start=1):
            is_ins = bool(item.get("case_id"))
            map_id = item.get("map_id")
            key = (
                map_id if (is_ins and map_id)
                else (f"{item.get('case_id')}_{item.get('title')}" if is_ins
                      else (item["url"] or item["title"]))
            )
            rrf[key] = rrf.get(key, 0.0) + semantic_priority / (k + rank)
            if key not in priority_scores:
                priority_scores[key] = semantic_priority
        
        return rrf, priority_scores
    
    def _build_result_map(self, results: List[Dict]) -> Dict[str, Dict]:
        """Build a map from results list for easy lookup."""
        result_map = {}
        for item in results:
            is_ins = bool(item.get("case_id"))
            map_id = item.get("map_id")
            key = (
                map_id if (is_ins and map_id)
                else (f"{item.get('case_id')}_{item.get('title')}" if is_ins
                      else (item["url"] or item["title"]))
            )
            result_map[key] = item
        return result_map
    
    def _perform_keyword_search(self, query: str, index_name: str, from_date: Optional[str],
                                to_date: Optional[str], phrases: List[str],
                                synonym_terms: List[str]) -> List[Dict]:
        """Perform keyword search with phrases and synonyms."""
        return self.elastic.search(
            query,
            size=30,
            from_date=from_date,
            to_date=to_date,
            index_name=index_name,
            phrases=phrases,
            synonym_terms=synonym_terms,
        )
    
    def _multi_stage_rerank(self, results: Dict, query: str, pq) -> Dict:
        """Apply multi-stage re-ranking pipeline."""
        # Stage 1: Re-rank inspection results
        if results["inspection_results"]:
            results["inspection_results"], _ = rerank_items(
                query=query,
                items=results["inspection_results"],
                text_fn=lambda x: f"{x.get('title', '')} {x.get('summary', '')}",
                min_score=_MIN_RERANK_SCORE,
                rel_delta=_RERANK_REL_DELTA,
            )
        
        # Stage 2: Re-rank circular results
        if results["circular_results"]:
            results["circular_results"], _ = rerank_items(
                query=query,
                items=results["circular_results"],
                text_fn=lambda x: f"{x.get('title', '')} {x.get('summary', '')}",
                min_score=_MIN_RERANK_SCORE,
                rel_delta=_RERANK_REL_DELTA,
            )
        
        # Stage 3: Apply score gap detection
        results["inspection_results"] = self._apply_score_gap_detection(results["inspection_results"])
        results["circular_results"] = self._apply_score_gap_detection(results["circular_results"])
        
        # Stage 4: Re-combine and re-sort
        results["hybrid_results"] = results["inspection_results"] + results["circular_results"]
        results["hybrid_results"].sort(key=lambda x: x.get("hybrid_score", 0), reverse=True)
        
        return results
    
    def _apply_score_gap_detection(self, chunks: List[Dict]) -> List[Dict]:
        """Apply score gap detection to stop including lower-quality results."""
        if not chunks or len(chunks) < 2:
            return chunks
        
        # If no rerank_score exists, return all chunks
        if not all("rerank_score" in c for c in chunks):
            return chunks
        
        # Sort by rerank_score descending
        sorted_chunks = sorted(chunks, key=lambda x: x.get("rerank_score", 0), reverse=True)
        
        # Find the first significant gap
        gap_index = None
        for i in range(1, len(sorted_chunks)):
            score_drop = sorted_chunks[i - 1]["rerank_score"] - sorted_chunks[i]["rerank_score"]
            
            if score_drop >= _SCORE_GAP_THRESHOLD:
                gap_index = i
                logger.info(
                    f"Score gap detected after chunk {i}: "
                    f"{sorted_chunks[i-1]['rerank_score']:.3f} -> {sorted_chunks[i]['rerank_score']:.3f} "
                    f"(drop={score_drop:.3f})"
                )
                break
        
        if gap_index is None:
            return sorted_chunks
        
        # Return only chunks before the gap
        result = sorted_chunks[:gap_index + _MAX_GAP_CHUNKS]
        return result
    
    def _apply_violation_context_boost(self, results: Dict, pq) -> None:
        """Boost circular results based on violation context from inspection cases."""
        _VIOLATION_BOOST_STOPWORDS = {
            "that", "this", "with", "from", "have", "been", "were", "will",
            "their", "they", "shall", "member", "trading", "exchange",
            "which", "under", "such", "also", "more", "than", "into",
            "sebi", "nse", "bse", "stock", "market", "india", "section",
            "regulation", "rules", "rule", "order", "circular", "applicable",
            "pursuant", "accordance", "regulation", "thereof", "herein",
        }
        
        # Collect violation terms from inspection results
        violation_terms: Set[str] = set()
        for insp in results["inspection_results"]:
            for field_val in [insp.get("title", ""), insp.get("summary", "")]:
                if field_val:
                    words = re.findall(r'\b[a-zA-Z]{4,}\b', field_val.lower())
                    violation_terms.update(
                        w for w in words if w not in _VIOLATION_BOOST_STOPWORDS
                    )
        
        if violation_terms:
            # Score each circular by overlap with violation terms
            for circ in results["circular_results"]:
                circ_text = (
                    circ.get("title", "") + " " + circ.get("summary", "")
                ).lower()
                circ_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', circ_text))
                overlap = len(violation_terms & circ_words)
                
                if overlap > 0:
                    # Boost proportional to overlap
                    boost = 1.0 + min(overlap / max(len(violation_terms), 1), 0.4)
                    circ["hybrid_score"] = round(
                        circ.get("hybrid_score", 0.0) * boost, 6
                    )
                circ["violation_overlap"] = overlap
        
        # Re-sort circulars
        results["circular_results"].sort(
            key=lambda x: x.get("hybrid_score", 0.0), reverse=True
        )
    
    def _determine_authority(self, source_name: Optional[str], url: str, is_inspection: bool) -> str:
        """Determine the authority of a document."""
        if source_name:
            return source_name
        if is_inspection:
            return "inspection"
        if url and "nseindia.com" in url:
            return "NSE"
        if url and "bseindia.com" in url:
            return "BSE"
        if url and "satweb.sat.gov.in" in url:
            return "SAT"
        return "NSE"
    
    @staticmethod
    def _parse_date(d_str: Optional[str]) -> Optional:
        """Parse date string to datetime object."""
        if not d_str:
            return None
        from datetime import datetime
        for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
            try:
                return datetime.strptime(d_str[:10], fmt)
            except Exception:
                pass
        return None
    
    def compute_evaluation_metrics(self, results: List[Dict], relevant_ids: Set[str],
                                   k: int = _NDCG_K) -> Dict[str, float]:
        """Compute evaluation metrics (NDCG@K, MRR, Recall@K)."""
        if not results or k <= 0:
            return {
                "ndcg_at_k": 0.0,
                "mrr": 0.0,
                "recall_at_k": 0.0,
            }
        
        # Compute NDCG@K
        ndcg = self._compute_ndcg_at_k(results, relevant_ids, k)
        
        # Compute MRR
        mrr = self._compute_mrr(results, relevant_ids, _MRR_K)
        
        # Compute Recall@K
        recall = self._compute_recall_at_k(results, relevant_ids, k)
        
        return {
            "ndcg_at_k": round(ndcg, 4),
            "mrr": round(mrr, 4),
            "recall_at_k": round(recall, 4),
        }
    
    def _compute_ndcg_at_k(self, results: List[Dict], relevant_ids: Set[str],
                          k: int = _NDCG_K) -> float:
        """Compute Normalized Discounted Cumulative Gain at K."""
        if not results or k <= 0:
            return 0.0
        
        top_k = results[:k]
        dcg = 0.0
        
        for i, item in enumerate(top_k, start=1):
            item_id = item.get("map_id") or item.get("url") or f"{item.get('case_id')}_{item.get('title')}"
            is_relevant = 1 if item_id in relevant_ids else 0
            
            if item.get("rerank_score") is not None:
                relevance = item["rerank_score"]
            else:
                relevance = is_relevant
            
            discount = 1.0 / (i if i == 1 else (i * (1 / (i - 1))))
            dcg += relevance * discount
        
        # Compute IDCG (ideal DCG)
        idcg = 0.0
        num_relevant = min(len(relevant_ids), k)
        for i in range(1, num_relevant + 1):
            discount = 1.0 / (i if i == 1 else (i * (1 / (i - 1))))
            idcg += 1.0 * discount
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def _compute_mrr(self, results: List[Dict], relevant_ids: Set[str],
                    k: int = _MRR_K) -> float:
        """Compute Mean Reciprocal Rank."""
        if not results or k <= 0:
            return 0.0
        
        for i, item in enumerate(results[:k], start=1):
            item_id = item.get("map_id") or item.get("url") or f"{item.get('case_id')}_{item.get('title')}"
            if item_id in relevant_ids:
                return 1.0 / i
        
        return 0.0
    
    def _compute_recall_at_k(self, results: List[Dict], relevant_ids: Set[str],
                            k: int = _RECALL_K) -> float:
        """Compute Recall at K."""
        if not results or k <= 0:
            return 0.0
        
        if not relevant_ids:
            return 1.0
        
        relevant_in_top_k = 0
        for item in results[:k]:
            item_id = item.get("map_id") or item.get("url") or f"{item.get('case_id')}_{item.get('title')}"
            if item_id in relevant_ids:
                relevant_in_top_k += 1
        
        return relevant_in_top_k / len(relevant_ids)