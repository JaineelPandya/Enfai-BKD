"""
app/services/search/search_service.py — unified hybrid search across
NSE circulars and BSE circulars.
"""
import time
from datetime import datetime
from typing import Any

from services.infra.elasticsearch_service import ElasticsearchService
from services.infra.embedding_service import EmbeddingService
from services.infra.qdrant_service import QdrantService
from services.infra.reranker_service import get_shared_reranker as get_reranker
from repositories.search_audit_repository import SearchAuditRepository
from utils.logger import get_logger
from config.settings import settings
from api.inspection import _get_embedder as get_inspection_embedder
from services.search.identifier_extractor import (
    IdentifierExtractor,
    QueryIntent,
    SAT_APPEAL_AL_PATTERN,
    SAT_APPEAL_PATTERN,
)
from services.search.reranking_pipeline import RerankingPipeline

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


def _determine_authority(source_name, url, is_inspection, index_name=None):
    if index_name == settings.elasticsearch_index_sat:
        return "SAT"
    if index_name == settings.elasticsearch_index_nse:
        return "NSE"
    if index_name == settings.elasticsearch_index_sebi:
        return "SEBI"
    if source_name:
        return source_name
    if is_inspection:
        return "inspection"
    if url and "nseindia.com" in url:
        return "NSE"
    if url and "bseindia.com" in url:
        return "BSE"
    # Determine authority from index name if source_name is not available
    if index_name:
        index_lower = index_name.lower()
        if "nse" in index_lower:
            return "NSE"
        elif "bse" in index_lower:
            return "BSE"
        elif "sebi" in index_lower:
            return "SEBI"
        elif "sat" in index_lower:
            return "SAT"
        elif "inspection" in index_lower:
            return "inspection"
    return "NSE"


def _result_circular_no(document, authority):
    circular_no = document.get("circular_no") or ""
    if authority.upper() == "SEBI":
        number = str(circular_no).strip()
        if number.isdigit() and not document.get("circular_no_norm"):
            return ""
        if number.lower().startswith(("https://", "http://", "sebi_master::", "sebi_circulars::")):
            return ""
        return number
    if authority.upper() != "SAT":
        return circular_no

    for field in ("appeal_no", "circular_no", "circular_no_norm", "title"):
        value = str(document.get(field) or "")
        match = SAT_APPEAL_PATTERN.search(value) or SAT_APPEAL_AL_PATTERN.search(value)
        if match:
            return "".join(match[0].split()).upper()
    return circular_no


class SearchService:

    def __init__(self):
        self.elastic = ElasticsearchService()
        self.embedding = EmbeddingService()
        self.qdrant = QdrantService()

    def search(self, query, from_date=None, to_date=None, authorities=None, include_inspection=None):
        start_time = time.time()
        authority_filter = {authority.upper() for authority in authorities or ()}
        inspection_enabled = include_inspection is not False or "INSPECTION" in authority_filter
        logger.info(f"Search Query : {query}")

        results: dict[str, Any] = {"inspection_results": [], "circular_results": [], "keyword_results": [], "semantic_results": [], "hybrid_results": []}
        
        # ====================================
        # IDENTIFIER EXTRACTION AND ROUTING
        # ====================================
        identifier_intent: QueryIntent | None = None
        exact_lookup_results: list[dict] = []
        lookup_authority = None
        nse_exact_lookup = False
        nse_identifier_only = False
        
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
                lookup_authority = {"NSE_CIRCULAR": "NSE", "SAT_APPEAL": "SAT", "SEBI_CIRCULAR": "SEBI"}.get(ext_id.identifier_type)
                excluded = lookup_authority and authority_filter and lookup_authority not in authority_filter
                if identifier_intent.intent_type == "EXACT_LOOKUP" and not excluded:
                    nse_identifier_only = lookup_authority == "NSE" and query.strip() == ext_id.raw_identifier
                    date_filters = {}
                    if lookup_authority in {"NSE", "SEBI"}:
                        date_filters = {
                            key: value for key, value in (("from_date", from_date), ("to_date", to_date)) if value
                        }
                    exact_results = self.elastic.search_by_identifier(
                        identifier=ext_id.normalized_identifier,
                        index_name=ext_id.source_index,
                        identifier_field=ext_id.identifier_field,
                        size=10,
                        **date_filters,
                    )
                    
                    if ext_id.identifier_type == "SAT_APPEAL" and (from_date or to_date):
                        start_date, end_date = _parse_date(from_date), _parse_date(to_date)
                        dated_results = []
                        for hit in exact_results:
                            date = _parse_date(hit["_source"].get("published_date"))
                            if date and (not start_date or date >= start_date) and (not end_date or date <= end_date):
                                dated_results.append(hit)
                        exact_results = dated_results
                    exact_lookup_results = exact_results
                    nse_exact_lookup = lookup_authority == "NSE" and bool(exact_results)
                    logger.info(
                        f"[Identifier Router] Exact lookup returned {len(exact_results)} result(s)"
                    )
                    
                    # If no results from identifier lookup, try exact title match
                    if not exact_lookup_results and lookup_authority not in {"NSE", "SAT"}:
                        logger.info("[Identifier Router] No results from identifier lookup, trying exact title match")
                        title_exact_results = self.elastic.search_by_title(
                            title=query,
                            index_name=ext_id.source_index,
                            size=10,
                        )
                        if title_exact_results:
                            exact_lookup_results = title_exact_results
                            logger.info(f"[Identifier Router] Title match returned {len(title_exact_results)} result(s)")
        except Exception as e:
            logger.warning(f"Identifier routing or exact lookup failed: {e}", exc_info=True)
            identifier_intent = None
        
        # ====================================
        # FALLBACK TO HYBRID SEARCH IF NO EXACT MATCH
        # ====================================
        if not exact_lookup_results and not nse_identifier_only:
            logger.info("[Identifier Router] No exact match found, falling back to hybrid search")
            
            # Extract circular number from query for exact matching (legacy)
            circular_no = None
            circular_no_norm = None
            try:
                from services.search.query_preprocessor import QueryPreprocessor
                pq = QueryPreprocessor().process(query)
                circular_no = pq.circular_no
                # Normalize circular number if found
                if circular_no:
                    circular_no_norm = QueryPreprocessor.normalise_circular_no(circular_no)
                    logger.info(f"Extracted circular_no: {circular_no}, normalized: {circular_no_norm}")
            except Exception as e:
                logger.warning(f"Failed to extract circular number: {e}")
        
        # ====================================
        # EMBEDDING (one vector per model)
        # ====================================
        embedding_start = time.time()
        circular_vector = inspection_vector = sebi_vector = None
        sebi_exact_lookup = lookup_authority == "SEBI" and bool(exact_lookup_results)
        if not (nse_exact_lookup or nse_identifier_only or sebi_exact_lookup):
            if authority_filter != {"SEBI"}:
                try:
                    circular_vector = self.embedding.generate_embedding(query)
                except Exception as exc:
                    logger.warning("Circular embedding failed, continuing with keyword search: %s", exc)
            if "SEBI" in authority_filter:
                try:
                    from services.infra.sebi_embedding_service import SebiEmbeddingService

                    sebi_vector = SebiEmbeddingService().generate_embedding(query)
                except Exception as exc:
                    logger.warning("SEBI embedding failed, continuing with keyword search: %s", exc)
            if inspection_enabled and (not authority_filter or "INSPECTION" in authority_filter):
                try:
                    inspection_vector = get_inspection_embedder().encode(query, normalize_embeddings=True).tolist()
                except Exception as exc:
                    logger.warning("Failed to generate inspection vector: %s", exc)

        embedding_time = round(time.time() - embedding_start, 2)
        logger.info(f"Embedding Time : {embedding_time} sec")

        # ====================================
        # QDRANT SEARCH — each collection queried with the vector that
        # matches the model it was built with.
        # ====================================
        semantic_start = time.time()

        # Build authority-to-collection mapping
        # Only query collections that match the specified authorities
        collections_to_query = []
        qdrant_filter = None
        
        if authorities:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            authority_conditions = []
            for auth in authorities:
                auth_upper = auth.upper()
                # Map authority to source_name values in Qdrant
                if auth_upper == "NSE":
                    authority_conditions.append(FieldCondition(key="source_name", match=MatchValue(value="NSE")))
                    collections_to_query.append(("nse", settings.qdrant_collection_nse, circular_vector))
                elif auth_upper == "BSE":
                    authority_conditions.append(FieldCondition(key="source_name", match=MatchValue(value="BSE")))
                    collections_to_query.append(("bse", settings.qdrant_collection_bse, circular_vector))
                elif auth_upper == "SEBI":
                    # SEBI authority maps to SEBI collections (source_name="SEBI")
                    authority_conditions.append(FieldCondition(key="source_name", match=MatchValue(value="SEBI")))
                    collections_to_query.append(("sebi_master", settings.qdrant_collection_sebi_master, sebi_vector))
                    collections_to_query.append(("sebi_circulars", settings.qdrant_collection_sebi_circulars, sebi_vector))
                elif auth_upper == "INSPECTION":
                    authority_conditions.append(FieldCondition(key="source_name", match=MatchValue(value="inspection")))
                    if inspection_vector:
                        collections_to_query.append(("inspection", settings.qdrant_collection, inspection_vector))
                elif auth_upper == "SAT":
                    authority_conditions.append(FieldCondition(key="source_name", match=MatchValue(value="SAT")))
                    collections_to_query.append(("sat", settings.qdrant_collection_sat, circular_vector))
            
            if authority_conditions:
                qdrant_filter = Filter(should=authority_conditions)
                logger.info(f"[Qdrant] Authority filter applied: {[a.upper() for a in authorities]}")
        else:
            # No authority filter - query all collections
            collections_to_query = [
                ("nse", settings.qdrant_collection_nse, circular_vector),
                ("bse", settings.qdrant_collection_bse, circular_vector),
            ]
            if inspection_enabled and inspection_vector:
                collections_to_query.append(("inspection", settings.qdrant_collection, inspection_vector))
            collections_to_query.append(("sat", settings.qdrant_collection_sat, circular_vector))

        # Initialize result containers
        semantic_results_nse = []
        semantic_results_bse = []
        semantic_results_ins = []
        semantic_results_sat = []
        semantic_results_sebi_master = []
        semantic_results_sebi_circulars = []

        # Execute queries only for relevant collections
        for collection_type, collection_name, vector in collections_to_query:
            if not vector:
                continue
            try:
                # Build collection-specific filter for this query
                collection_filter = None
                if authorities:
                    from qdrant_client.models import Filter, FieldCondition, MatchValue
                    collection_conditions = []
                    for auth in authorities:
                        auth_upper = auth.upper()
                        if auth_upper == "NSE" and collection_type == "nse":
                            collection_conditions.append(FieldCondition(key="source_name", match=MatchValue(value="NSE")))
                        elif auth_upper == "BSE" and collection_type == "bse":
                            collection_conditions.append(FieldCondition(key="source_name", match=MatchValue(value="BSE")))
                        elif auth_upper == "SEBI" and collection_type in ("sebi_master", "sebi_circulars"):
                            collection_conditions.append(FieldCondition(key="source_name", match=MatchValue(value="SEBI")))
                        elif auth_upper == "INSPECTION" and collection_type == "inspection":
                            collection_conditions.append(FieldCondition(key="source_name", match=MatchValue(value="inspection")))
                        elif auth_upper == "SAT" and collection_type == "sat":
                            collection_conditions.append(FieldCondition(key="source_name", match=MatchValue(value="SAT")))
                    
                    if collection_conditions:
                        collection_filter = Filter(should=collection_conditions)
                
                result = self.qdrant.search(
                    vector=vector, limit=20, collection_name=collection_name, query_filter=collection_filter
                )
                logger.info(f"[Qdrant] {collection_type.upper()} search completed with authority filter")
                
                if collection_type == "nse":
                    semantic_results_nse = result
                elif collection_type == "bse":
                    semantic_results_bse = result
                elif collection_type == "inspection":
                    semantic_results_ins = result
                elif collection_type == "sat":
                    semantic_results_sat = result
                elif collection_type == "sebi_master":
                    semantic_results_sebi_master = result
                elif collection_type == "sebi_circulars":
                    semantic_results_sebi_circulars = result
            except Exception as e:
                logger.warning(f"Qdrant {collection_name} error: {e}")

        raw_semantic_results = semantic_results_nse + semantic_results_bse + semantic_results_ins + semantic_results_sat + semantic_results_sebi_master + semantic_results_sebi_circulars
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
            if len(unique_semantic) >= 20:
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
            # Lowered threshold for better recall - semantic search should be more inclusive
            # High-scoring results will be filtered by reranking later
            if score < 0.55:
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
            authority = _determine_authority(payload.get("source_name"), url, is_inspection, None)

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
                "circular_no": _result_circular_no(payload, authority),
                "authority": authority,
                "case_id": payload.get("ins_case_id", ""),
                "map_id": payload.get("map_id", ""),
                "status": payload.get("stat_value", ""),
                "semantic_match": True,  # Mark as semantic match for reranking
            })

        logger.info(f"Semantic Results Found : {len(results['semantic_results'])}")

        # ====================================
        # HYBRID SEARCH (fallback when no exact match)
        # ====================================
        hybrid_start = time.time()
        
        # Only perform hybrid search if no exact match was found
        sat_phrase_matches = set()
        nse_keyword_matches = set()
        if not exact_lookup_results and not nse_identifier_only:
            try:
                elastic_start = time.time()
                # Build authority-based index list for Elasticsearch
                es_index_list = []
                if authorities:
                    for auth in authorities:
                        auth_upper = auth.upper()
                        if auth_upper == "NSE":
                            es_index_list.append(settings.elasticsearch_index_nse)
                        elif auth_upper == "BSE":
                            es_index_list.append(settings.elasticsearch_index_bse)
                        elif auth_upper == "SEBI":
                            # SEBI authority maps to SEBI index
                            es_index_list.append(settings.elasticsearch_index_sebi)
                        elif auth_upper == "INSPECTION":
                            es_index_list.append(settings.elasticsearch_index)
                        elif auth_upper == "SAT":
                            es_index_list.append(settings.elasticsearch_index_sat)
                    
                    if es_index_list:
                        index_name = ",".join(es_index_list)
                        logger.info(f"[Elasticsearch] Authority-based index filter: {index_name}")
                    else:
                        index_name = f"{settings.elasticsearch_index_nse},{settings.elasticsearch_index_bse},{settings.elasticsearch_index},{settings.elasticsearch_index_sat}"
                else:
                    index_name = ",".join((
                        settings.elasticsearch_index_nse, settings.elasticsearch_index_bse,
                        settings.elasticsearch_index, settings.elasticsearch_index_sat, settings.elasticsearch_index_sebi,
                    ))
                
                if not inspection_enabled:
                    index_name = ",".join(name for name in index_name.split(",") if name != settings.elasticsearch_index)

                keyword_results_raw = self.elastic.search(
                    query,
                    size=100,  # Fetch more to allow for deduplication of chunks
                    from_date=from_date,
                    to_date=to_date,
                    index_name=index_name,
                )

                # Check for high-scoring exact match (title match with score > 300)
                # This indicates an exact title match in Elasticsearch
                exact_match_found = None
                has_verified_phrase = any(
                    name.startswith(("sat_phrase_", "nse_title_", "nse_entity_"))
                    for hit in keyword_results_raw
                    for name in hit.get("matched_queries", ())
                )
                for item in keyword_results_raw:
                    score = item.get("_score", 0.0)
                    source = item["_source"]
                    hit_authority = _determine_authority(
                        source.get("source_name"), source.get("document_url", ""),
                        bool(source.get("ins_case_id")), item.get("_index"),
                    )
                    if (
                        score >= 300.0
                        and hit_authority.upper() not in {"SAT", "NSE"}
                        and "SAT" not in authority_filter
                        and not has_verified_phrase
                    ):
                        exact_match_found = item
                        logger.info(f"[Elasticsearch] Exact match found with score={score:.2f}")
                        break

                # If exact match found, return only that result
                if exact_match_found:
                    source = exact_match_found["_source"]
                    score = exact_match_found.get("_score", 0.0)
                    url = source.get("document_url", "")
                    title = source.get("title") or source.get("violation_summary", "")
                    case_id = source.get("ins_case_id", "")
                    is_ins = bool(case_id)
                    if is_ins:
                        map_id = source.get("map_id")
                        key = map_id if map_id else f"{case_id}_{title}"
                    else:
                        key = url or title
                    
                    document_summary = source.get("document_summary") or source.get("content", "")
                    is_ins = bool(source.get("ins_case_id"))
                    authority = _determine_authority(source.get("source_name"), url, is_ins, exact_match_found.get("_index", index_name))

                    # Filter by authorities if specified
                    if authorities and authority.upper() not in [a.upper() for a in authorities]:
                        logger.info("[Elasticsearch] Exact match filtered out by authority")
                    else:
                        results["keyword_results"].append({
                            "score": score,
                            "title": title,
                            "url": url,
                            "summary": document_summary,
                            "snippet": None,
                            "department": source.get("department", ""),
                            "published_date": source.get("published_date") or source.get("ick_crtd_dt", ""),
                            "circular_no": _result_circular_no(source, authority),
                            "authority": authority,
                            "case_id": source.get("ins_case_id", ""),
                            "map_id": source.get("map_id", ""),
                            "status": source.get("stat_value", ""),
                            "exact_match": True,  # Mark as exact match
                            "keyword_score": 200.0,  # MAXIMUM keyword score for exact matches
                        })
                        logger.info(f"[Elasticsearch] Returning exact match only: {title}")
                else:
                    # No exact match found, proceed with normal deduplication
                    seen_keyword = set()
                    keyword_results_raw = sorted(keyword_results_raw, key=lambda hit: not any(
                        name.startswith(("sat_phrase_named_entities", "nse_title_", "nse_entity_"))
                        for name in hit.get("matched_queries", ())
                    ))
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
                            is_ins = bool(source.get("ins_case_id"))
                            authority = _determine_authority(source.get("source_name"), url, is_ins, item.get("_index", index_name))

                            # Filter by authorities if specified
                            if authorities and authority.upper() not in [a.upper() for a in authorities]:
                                continue

                            seen_keyword.add(key)
                            if authority.upper() == "SAT" and any(
                                name.startswith("sat_phrase_") for name in item.get("matched_queries", ())
                            ):
                                sat_phrase_matches.add(key)
                            if authority.upper() == "NSE" and any(
                                name.startswith(("nse_title_", "nse_entity_")) for name in item.get("matched_queries", ())
                            ):
                                nse_keyword_matches.add(key)
                            results["keyword_results"].append({
                                "score": score,
                                "title": title,
                                "url": url,
                                "summary": document_summary,
                                "snippet": (highlight.get("named_entities") or highlight.get("content") or [None])[0],
                                "department": source.get("department", ""),
                                "published_date": source.get("published_date") or source.get("ick_crtd_dt", ""),
                                "circular_no": _result_circular_no(source, authority),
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
        elif exact_lookup_results:
            elastic_time = 0.0
            logger.info("[Identifier Router] Skipping hybrid search - exact match found")
        else:
            elastic_time = 0.0
            logger.info("[Identifier Router] No verified NSE circular for identifier-only query")
        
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
                authority = _determine_authority(source.get("source_name"), url, is_ins, ext_id.source_index)
                
                logger.info(f"[Identifier Router] Merging exact match | Title='{title}' | Authority='{authority}' | Authorities={authorities}")
                
                # Filter by authorities if specified
                if authorities and authority.upper() not in [a.upper() for a in authorities]:
                    logger.info(f"[Identifier Router] Merging exact match | Title='{title}' | Authority '{authority}' not in {authorities}, filtering out")
                    continue
                else:
                    logger.info(f"[Identifier Router] Merging exact match | Title='{title}' | Authority '{authority}' in {authorities}, including")
                
                circular_no = _result_circular_no(source, authority)
                if nse_exact_lookup and (
                    not circular_no or str(circular_no).lower().startswith(("http://", "https://"))
                ):
                    circular_no = source.get("circular_no_norm") or ext_id.normalized_identifier
                results["keyword_results"].append({
                    "score": score,
                    "title": title,
                    "url": url,
                    "summary": source.get("document_summary") or source.get("content", ""),
                    "snippet": None,
                    "department": source.get("department", ""),
                    "published_date": source.get("published_date") or source.get("ick_crtd_dt", ""),
                    "circular_no": circular_no,
                    "authority": authority,
                    "case_id": source.get("ins_case_id", ""),
                    "map_id": source.get("map_id", ""),
                    "status": source.get("stat_value", ""),
                    "exact_match": True,  # Mark as exact match
                    "keyword_score": 200.0,  # MAXIMUM keyword score for exact matches
                })
            
            logger.info(f"[Identifier Router] Added {len(results['keyword_results'])} exact match result(s)")

        # ====================================
        # HYBRID SEARCH
        # ====================================
        hybrid_map = {}
        lexical_passages = {}

        for item in results["keyword_results"]:
            is_ins = bool(item.get("case_id"))
            if is_ins:
                map_id = item.get("map_id")
                key = map_id if map_id else f"{item.get('case_id')}_{item.get('title')}"
            else:
                key = item["url"] or item["title"]
            if item.get("authority", "").upper() in {"SAT", "NSE"} and item.get("snippet"):
                lexical_passages[item["url"] or item["title"]] = item["snippet"]
            hybrid_map[key] = {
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
                "keyword_score": item.get("keyword_score", item["score"]),  # Use keyword_score if available, else use score
                "semantic_score": 0,
                "exact_match": item.get("exact_match", False),
            }
            if item.get("authority", "").upper() in {"NSE", "SAT", "SEBI"}:
                hybrid_map[key]["circular_no"] = item.get("circular_no", "")

        semantic_candidates = results["semantic_results"]
        if authority_filter == {"SAT"} and (sat_phrase_matches or exact_lookup_results):
            # Keep vector scores for corroborated orders. A name or appeal
            # lookup with lexical evidence should not be padded with neighbors.
            semantic_candidates = [
                item for item in semantic_candidates
                if (item["url"] or item["title"]) in hybrid_map
            ]

        semantic_urls_to_fetch = [
            item["url"] for item in semantic_candidates if item.get("url")
        ]
        
        fetched_summaries = {}
        if semantic_urls_to_fetch:
            try:
                # Build authority-based index list for fetching summaries
                es_index_list = []
                if authorities:
                    for auth in authorities:
                        auth_upper = auth.upper()
                        if auth_upper == "NSE":
                            es_index_list.append(settings.elasticsearch_index_nse)
                        elif auth_upper == "BSE":
                            es_index_list.append(settings.elasticsearch_index_bse)
                        elif auth_upper == "SEBI":
                            # SEBI authority maps to SEBI index
                            es_index_list.append(settings.elasticsearch_index_sebi)
                        elif auth_upper == "SAT":
                            es_index_list.append(settings.elasticsearch_index_sat)
                    
                    if es_index_list:
                        index_name = ",".join(es_index_list)
                    else:
                        index_name = f"{settings.elasticsearch_index_nse},{settings.elasticsearch_index_bse},{settings.elasticsearch_index_sat}"
                else:
                    index_name = f"{settings.elasticsearch_index_nse},{settings.elasticsearch_index_bse},{settings.elasticsearch_index_sat}"
                
                fetched_summaries = self.elastic.get_summaries_by_urls(
                    urls=semantic_urls_to_fetch,
                    index_name=index_name
                )
            except Exception as e:
                logger.warning(f"Failed to fetch missing summaries from ES: {e}")

        for item in semantic_candidates:
            is_ins = bool(item.get("case_id"))
            if is_ins:
                map_id = item.get("map_id")
                key = map_id if map_id else f"{item.get('case_id')}_{item.get('title')}"
            else:
                key = item["url"] or item["title"]
            if key not in hybrid_map:
                full_summary = fetched_summaries.get(item["url"]) or item.get("summary", "")
                hybrid_map[key] = {
                    "title": item["title"],
                    "url": item["url"],
                    "summary": full_summary,
                    "circular_summary": full_summary,
                    "case_summary": full_summary,
                    "department": item.get("department", ""),
                    "publish_date": item.get("published_date", ""),
                    "published_date": item.get("published_date", ""),
                    "issued_date": item.get("published_date", ""),
                    "authority": item.get("authority", ""),
                    "case_id": item.get("case_id", ""),
                    "status": item.get("status", ""),
                    "keyword_score": 0,
                    "semantic_score": item["score"],
                }
                if item.get("authority", "").upper() in {"NSE", "SAT", "SEBI"}:
                    hybrid_map[key]["circular_no"] = item["circular_no"]
            else:
                hybrid_map[key]["semantic_score"] = item["score"]
                if item.get("authority", "").upper() in {"NSE", "SAT", "SEBI"} and not hybrid_map[key].get("circular_no"):
                    hybrid_map[key]["circular_no"] = item["circular_no"]
                # In case the semantic search had a better snippet, you could optionally merge here.

        for row in hybrid_map.values():
            # Check if this is an exact match (from identifier lookup)
            is_exact_match = row.get("exact_match", False)
            
            if is_exact_match:
                # Exact matches get maximum score (1.0) with title match bonus
                row["hybrid_score"] = 1.0  # Maximum score for exact matches
            else:
                # Normalize keyword_score to 0-1 range for fair combination with semantic_score
                # Elasticsearch scores are typically 10-200 for good matches
                keyword_score = row.get("keyword_score", 0)
                semantic_score = row.get("semantic_score", 0)
                
                if keyword_score > 1:
                    # Normalize Elasticsearch keyword score to 0-1 range
                    keyword_norm = min(1.0, keyword_score / 200.0)
                else:
                    keyword_norm = keyword_score
                
                # Title match bonus - check if title contains the query for 100% accuracy
                title = row.get("title", "").lower()
                query_lower = query.lower()
                title_match_bonus = 0.0
                
                # Strategy: Title Match Priority - EXACT MATCH gets 1.0 bonus
                # Check for exact title match (query is fully contained in title)
                if title and query_lower in title:
                    # Query is fully contained in title - very strong match
                    title_match_bonus = 1.0  # MAXIMUM BONUS for exact title match
                # Check for partial title match with more weight
                elif title:
                    # Count matching words
                    query_words = query_lower.split()
                    title_words = title.split()
                    matching_words = sum(1 for word in query_words if word in title_words and len(word) > 2)
                    total_query_words = len(query_words)
                    
                    if total_query_words > 0:
                        match_ratio = matching_words / total_query_words
                        if match_ratio >= 0.8:
                            # 80%+ words match - strong match
                            title_match_bonus = 0.5
                        elif match_ratio >= 0.5:
                            # 50%+ words match - moderate match
                            title_match_bonus = 0.25
                        elif match_ratio >= 0.3:
                            # 30%+ words match - weak match
                            title_match_bonus = 0.1
                
                # Apply title match bonus to hybrid score
                row["hybrid_score"] = round((keyword_norm * 0.4) + (semantic_score * 0.6) + title_match_bonus, 4)
            
            results["hybrid_results"].append(row)
        
        # Sort by hybrid_score to ensure exact matches are at the top
        results["hybrid_results"].sort(key=lambda x: x["hybrid_score"], reverse=True)

        # ====================================
        # RERANKING
        # ====================================
        rerank_start = time.time()
        reranker = get_reranker()

        if reranker and results["hybrid_results"]:
            try:
                texts = []
                for item in results["hybrid_results"]:
                    title = item.get("title") or ""
                    summary = item.get("summary") or ""
                    passage = lexical_passages.get(item["url"] or title)
                    text = f"{title} {passage} {summary}" if passage else f"{title} {summary}"
                    texts.append((query, text))
                scores = reranker.predict(texts)
                for i, item in enumerate(results["hybrid_results"]):
                    item["rerank_score"] = float(scores[i])
                results["hybrid_results"].sort(key=lambda x: x["rerank_score"], reverse=True)
                logger.info(f"Reranking completed in {time.time() - rerank_start:.2f} sec")
            except Exception as e:
                logger.error(f"Reranking failed: {e}")

        # Bypass reranking for exact matches - ensure they stay at rank 1
        exact_matches = [item for item in results["hybrid_results"] if item.get("exact_match")]
        other_results = [item for item in results["hybrid_results"] if not item.get("exact_match")]

        if exact_matches:
            # Keep exact matches at the top, sorted by their original score
            exact_matches.sort(key=lambda x: x.get("hybrid_score", 0), reverse=True)
            results["hybrid_results"] = exact_matches + other_results
            logger.info(f"[Reranking] {len(exact_matches)} exact match(es) prioritized at rank 1")

        # Title match priority - move documents with titles or circular_no containing the query to the top
        title_match_results = []
        phrase_results = []
        remaining_results = []
        for item in results["hybrid_results"]:
            title = item.get("title", "").lower()
            circular_no = item.get("circular_no", "").lower()
            query_lower = query.lower()
            # Check both title AND circular_no for the query
            if item.get("exact_match") or (title and (query_lower in title or query_lower in circular_no)):
                title_match_results.append(item)
            elif (
                item.get("authority", "").upper() == "SAT" and (item["url"] or item["title"]) in sat_phrase_matches
                or item.get("authority", "").upper() == "NSE" and (item["url"] or item["title"]) in nse_keyword_matches
            ):
                phrase_results.append(item)
            else:
                remaining_results.append(item)

        # Combine: title/circular_no matches first, then others
        results["hybrid_results"] = (title_match_results + phrase_results + remaining_results)[:20]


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
