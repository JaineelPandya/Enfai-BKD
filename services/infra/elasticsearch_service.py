import os
import re
from typing import Any

from elastic_transport import NodeConfig, RequestsHttpNode
from elasticsearch import Elasticsearch

from config.settings import settings
from services.infra.backend_proxy import backend_proxy_url
from utils.logger import get_logger

logger = get_logger(__name__)


class _BackendElasticsearchNode(RequestsHttpNode):
    def __init__(self, config: NodeConfig):
        super().__init__(config)
        self.session.trust_env = False
        proxy_url = backend_proxy_url("ELASTICSEARCH_PROXY_URL")
        if proxy_url:
            self.session.proxies.update(dict.fromkeys(("http", "https"), proxy_url))


class ElasticsearchService:
    """
    Thin wrapper around the Elasticsearch client.

    BUG FIX: previously defaulted index_name to "nse_circulars" for every
    caller, including BSEIngestionService and the shared health-check
    endpoint — BSE circulars were being indexed into the NSE index. Callers
    should pass an explicit index_name; the default here matches the NSE
    pipeline specifically (kept only for backward-compatible call-sites).
    """

    def __init__(self, index_name: str = settings.elasticsearch_index_nse):
        self.index_name = index_name

        client_kwargs: dict[str, Any] = {
            "hosts": [settings.elasticsearch_url],
            "basic_auth": (settings.elasticsearch_username, settings.elasticsearch_password),
            "node_class": _BackendElasticsearchNode,
        }

        ca_certs = getattr(settings, "elasticsearch_ca_certs", os.environ.get("ELASTICSEARCH_CA_CERTS"))
        if not getattr(settings, "elasticsearch_verify_certs", True):
            client_kwargs["verify_certs"] = False
        elif ca_certs:
            client_kwargs["ca_certs"] = ca_certs

        self.es = Elasticsearch(**client_kwargs)

    def create_index(self):
        if self.es.indices.exists(index=self.index_name):
            print("Elasticsearch Index Already Exists")
            return

        self.es.indices.create(
            index=self.index_name,
            mappings={
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "chunk_number": {"type": "integer"},
                    "title": {"type": "text"},
                    "department": {"type": "keyword"},
                    "category": {"type": "keyword"},
                    "circular_no": {"type": "keyword"},
                    "circular_no_norm": {"type": "keyword"},
                    "published_date": {"type": "date", "format": "dd-MM-yyyy||yyyy-MM-dd||yyyyMMDD"},
                    "document_url": {"type": "keyword"},
                    "file_name": {"type": "keyword"},
                    "source_name": {"type": "keyword"},
                    "content": {"type": "text"},
                }
            },
        )
        print("Elasticsearch Index Created")

    def index_document(self, document, doc_id=None):
        if doc_id:
            response = self.es.index(index=self.index_name, id=doc_id, document=document)
        else:
            response = self.es.index(index=self.index_name, document=document)
        return response["_id"]
        
    def update_document(self, doc_id, doc_body):
        response = self.es.update(index=self.index_name, id=doc_id, doc=doc_body)
        return response["_id"]

    def bulk_index(self, documents):
        for document in documents:
            self.index_document(document)

    def _normalize_circular_no_for_search(self, circular_no: str) -> str:
        """
        Normalize circular number for flexible search.
        Removes spaces around hyphens and slashes for consistent matching.
        E.g., "SEBI - 0021/2022" -> "SEBI-0021/2022"
        """
        if not circular_no:
            return ""
        # Remove spaces around hyphens and slashes
        normalized = re.sub(r'\s*-\s*', '-', circular_no)
        normalized = re.sub(r'\s*/\s*', '/', normalized)
        return normalized

    def search(self, query, size=20, from_date=None, to_date=None, index_name=None, authorities=None):
        import re
        
        # Extract circular number from query for flexible matching
        circular_no_match = None
        # Pattern to match SEBI-XXXX/XXXX or SEBI - XXXX/XXXX format (with flexible spacing)
        # Also matches SAT appeal numbers like "SEBI - 0021/2021"
        circular_no_pattern = r'(?:SEBI\s*-\s*\d+\s*/\s*\d+)'
        circular_no_matches = re.findall(circular_no_pattern, query, re.IGNORECASE)
        if circular_no_matches:
            circular_no_match = circular_no_matches[0]
        
        # Build must clauses
        must_clauses = []
        
        # Add multi_match for general text search with title boost
        # Also add phrase match for title to prioritize exact title matches
        must_clauses.append({
            "multi_match": {
                "query": query,
                "fields": ["title^10", "content", "department", "category"],
                "type": "best_fields",
                "boost": 1.0,
            }
        })
        
        # Add phrase match for title to prioritize exact title matches
        # This ensures documents with titles matching the full query get higher scores
        must_clauses.append({
            "match_phrase": {
                "title": {
                    "query": query,
                    "boost": 5.0,
                }
            }
        })
        
        # Add exact title match using term query for 100% accuracy
        # This ensures documents with titles that exactly match the query get maximum score
        must_clauses.append({
            "term": {
                "title.keyword": {
                    "value": query,
                    "boost": 10.0,
                }
            }
        })
        
        # Add circular number search if found in query
        if circular_no_match:
            normalized_circular_no = self._normalize_circular_no_for_search(circular_no_match)
            # Also normalize for lowercase search (since circular_no_norm is lowercase)
            normalized_circular_no_lower = normalized_circular_no.lower()
            # Remove all spaces for flexible matching
            normalized_circular_no_nospace = re.sub(r'\s+', '', normalized_circular_no)
            
            # Add wildcard query for circular_no field (handles space variations)
            # Also use circular_no_norm field for exact matching
            must_clauses.append({
                "bool": {
                    "should": [
                        # Exact match using circular_no_norm field (normalized format)
                        {"term": {"circular_no_norm": normalized_circular_no_nospace}},
                        # Exact match (normalized format without extra spaces)
                        {"term": {"circular_no.keyword": normalized_circular_no}},
                        # Lowercase match
                        {"term": {"circular_no.keyword": normalized_circular_no_lower}},
                        # Match with all spaces removed
                        {"term": {"circular_no.keyword": normalized_circular_no_nospace}},
                        # Wildcard match for flexible space handling (use keyword field)
                        {"wildcard": {"circular_no.keyword": f"*{normalized_circular_no_nospace.replace('-', '*-*').replace('/', '*/*')}*"}},
                        # Match with original query format (preserves spaces)
                        {"term": {"circular_no.keyword": circular_no_match}},
                        # Match with single space around hyphen (for "SEBI - XXXX/XXXX" format)
                        {"term": {"circular_no.keyword": circular_no_match.replace('-', ' - ')}},
                        # Match with flexible space variations using regexp
                        {"regexp": {"circular_no.keyword": {"value": f".*{normalized_circular_no_nospace.replace('-', r'\s*-\s*').replace('/', r'\s*/\s*')}.*", "case_insensitive": True}}},
                    ],
                    "minimum_should_match": 1
                }
            })
        else:
            # Add circular_no to multi_match if no specific circular number found
            must_clauses[0]["multi_match"]["fields"].append("circular_no")
        
        filter_clauses = []
        if from_date or to_date:
            date_range = {}
            if from_date:
                date_range["gte"] = from_date
            if to_date:
                date_range["lte"] = to_date
            filter_clauses.append({"range": {"published_date": date_range}})
        
        # Add authority filter if specified
        authority_terms = []

        if authorities:
            for auth in authorities:
                auth_upper = auth.upper()
                if auth_upper == "NSE":
                    authority_terms.append("NSE")
                elif auth_upper == "BSE":
                    authority_terms.append("BSE")
                elif auth_upper == "SEBI":
                    # SEBI authority maps to SEBI source_name
                    authority_terms.append("SEBI")
                elif auth_upper == "INSPECTION":
                    authority_terms.append("inspection")
                elif auth_upper == "SAT":
                    authority_terms.append("SAT")
        if authority_terms:
            filter_clauses.append({
                "terms": {
                    "source_name.keyword": authority_terms
                }
            })
            logger.info(f"[Elasticsearch] Authority filter applied: {authority_terms}")

        
        target_index = index_name or self.index_name
        sat_index = settings.elasticsearch_index_sat
        nse_index = settings.elasticsearch_index_nse
        target_indices = {name.strip() for name in target_index.split(",")}
        lexical_queries = []
        index_filters = []
        if nse_index in target_indices:
            nse_index_filter = {"term": {"_index": nse_index}}
            index_filters.append(nse_index_filter)
            lexical_queries.append({"bool": {
                "filter": [nse_index_filter],
                "should": [
                    {"term": {field: {
                        "value": query.strip(), "case_insensitive": True,
                        "boost": 35, "_name": f"nse_title_exact_{field}",
                    }}}
                    for field in ("title", "title.keyword")
                ] + [
                    {"match_phrase": {"title": {
                        "query": query, "boost": 24, "_name": "nse_title_phrase",
                    }}},
                    {"match": {"title": {
                        "query": query, "operator": "and", "boost": 8,
                    }}},
                    {"match": {"title": {
                        "query": query, "operator": "and", "fuzziness": "AUTO",
                        "prefix_length": 1, "boost": 3, "_name": "nse_title_fuzzy",
                    }}},
                    {"multi_match": {
                        "query": query, "fields": ["content", "document_summary", "keywords"],
                        "operator": "and",
                    }},
                ] + self._entity_clauses(query, match_prefix="nse_entity"),
                "minimum_should_match": 1,
            }})

        es_query = {"bool": {"must": must_clauses, "filter": filter_clauses}}
        if sat_index in target_indices:
            sat_index_filter = {"term": {"_index": sat_index}}
            index_filters.append(sat_index_filter)
            lexical_queries.append({"bool": {
                "filter": [sat_index_filter],
                "should": [
                    {"match_phrase": {field: {
                        "query": query, "boost": boost, "_name": f"sat_phrase_{field}",
                    }}}
                    for field, boost in (
                        ("title", 12), ("appellant", 10), ("respondent", 10),
                    )
                ] + self._entity_clauses(query) + self._sat_content_clauses(query) + [
                    {"multi_match": {
                        "query": query,
                        "fields": ["title^5", "appellant^4", "respondent^4"],
                        "operator": "and",
                    }},
                    {"multi_match": {
                        "query": query,
                        "fields": ["title", "appellant", "respondent", "named_entities"],
                        "operator": "and",
                        "fuzziness": "AUTO",
                        "prefix_length": 1,
                        "boost": 0.25,
                    }},
                ] + must_clauses[2:],
                "minimum_should_match": 1,
            }})
        if index_filters:
            if target_indices - {nse_index, sat_index}:
                lexical_queries.append({"bool": {
                    "must": must_clauses,
                    "must_not": index_filters,
                }})
            es_query = {"bool": {
                "should": lexical_queries,
                "minimum_should_match": 1,
                "filter": filter_clauses,
            }}

        # Log search query details
        logger.info(
            f"[Elasticsearch] Index='{target_index}' | "
            f"Query='{query}' | "
            f"CircularNo='{circular_no_match or 'N/A'}' | "
            f"Size={size} | "
            f"FromDate='{from_date or 'N/A'}' | "
            f"ToDate='{to_date or 'N/A'}'"
        )
        
        response = self.es.search(
            index=target_index,
            size=size,
            query=es_query,
            ignore_unavailable=True,
            highlight={
                "fields": {
                    "content": {"number_of_fragments": 1, "fragment_size": 250},
                    **({"named_entities": {"number_of_fragments": 1, "fragment_size": 250}}
                       if target_indices & {nse_index, sat_index} else {}),
                },
                "pre_tags": [""],
                "post_tags": [""]
            }
        )
        
        hits = response["hits"]["hits"]
        # Log search results
        logger.info(
            f"[Elasticsearch] Index='{target_index}' | "
            f"TotalHits={response['hits']['total']['value']} | "
            f"Retrieved={len(hits)} results"
        )
        
        # Log top 10 results for brevity
        for idx, hit in enumerate(hits[:10]):
            source = hit.get("_source", {})
            score = hit.get("_score", 0.0)
            logger.info(
                f"[Elasticsearch] Rank={idx+1} | "
                f"ID={hit['_id']} | "
                f"Score={score:.4f} | "
                f"Title='{source.get('title', 'N/A')}' | "
                f"Authority='{source.get('source_name', source.get('authority', 'N/A'))}' | "
                f"CaseID='{source.get('ins_case_id', source.get('case_id', 'N/A'))}' | "
                f"URL='{source.get('document_url', 'N/A')}'"
            )
        
        if len(hits) > 10:
            logger.info(f"[Elasticsearch] ... and {len(hits) - 10} more results")
        
        return hits

    def search_by_department(self, query, department, size=20):
        logger.info(
            f"[Elasticsearch] Index='{self.index_name}' | "
            f"Query='{query}' | "
            f"Department='{department}' | "
            f"Size={size}"
        )
        
        response = self.es.search(
            index=self.index_name,
            size=size,
            query={
                "bool": {
                    "must": [{"multi_match": {"query": query, "fields": ["title^3", "content"]}}],
                    "filter": [{"term": {"department": department}}],
                }
            },
        )
        
        hits = response["hits"]["hits"]
        logger.info(
            f"[Elasticsearch] Index='{self.index_name}' | "
            f"TotalHits={response['hits']['total']['value']} | "
            f"Retrieved={len(hits)} results"
        )
        
        return hits

    def get_summaries_by_urls(self, urls: list[str], index_name=None) -> dict[str, str]:
        if not urls:
            return {}
        target_index = index_name if index_name else self.index_name
        
        logger.info(
            f"[Elasticsearch] Index='{target_index}' | "
            f"URLsCount={len(urls)} | "
            f"IndexName='{target_index}'"
        )
        
        response = self.es.search(
            index=target_index,
            size=len(urls),
            query={"terms": {"document_url.keyword": urls}},
            _source=["document_url", "document_summary"],
            ignore_unavailable=True
        )
        
        hits = response["hits"]["hits"]
        logger.info(
            f"[Elasticsearch] Index='{target_index}' | "
            f"TotalHits={response['hits']['total']['value']} | "
            f"Retrieved={len(hits)} results"
        )
        
        return {
            hit["_source"].get("document_url"): hit["_source"].get("document_summary")
            for hit in hits
            if hit["_source"].get("document_url") and hit["_source"].get("document_summary")
        }

    def exists(self, document_url):
        logger.info(
            f"[Elasticsearch] Index='{self.index_name}' | "
            f"DocumentURL='{document_url}'"
        )
        
        response = self.es.search(index=self.index_name, query={"term": {"document_url.keyword": document_url}})
        exists = response["hits"]["total"]["value"] > 0
        logger.info(
            f"[Elasticsearch] Index='{self.index_name}' | "
            f"DocumentURL='{document_url}' | "
            f"Exists={exists}"
        )
        return exists

    def get_document_count(self):
        logger.info(
            f"[Elasticsearch] Index='{self.index_name}' | "
            f"CountQuery='count'"
        )
        
        count = self.es.count(index=self.index_name)["count"]
        logger.info(
            f"[Elasticsearch] Index='{self.index_name}' | "
            f"DocumentCount={count}"
        )
        return count

    def delete_index(self):
        if self.es.indices.exists(index=self.index_name):
            self.es.indices.delete(index=self.index_name)
            print("Elasticsearch Index Deleted")

    def backfill_circular_no_norm(self, index_name: str = None) -> dict:
        """
        ONE-TIME: Fill circular_no_norm for documents indexed before this change.
        
        This method updates all existing documents in the specified index to add
        the circular_no_norm field with normalized values (spaces removed, uppercase).
        
        Usage:
            ElasticsearchService().backfill_circular_no_norm("sat_order")
            ElasticsearchService().backfill_circular_no_norm("nse_circulars")
        """
        target = index_name if index_name else self.index_name
        
        # Make sure the field exists in the mapping (no-op if already there)
        self.es.indices.put_mapping(index=target, properties={"circular_no_norm": {"type": "keyword"}})
        
        # Update all documents that have circular_no but no circular_no_norm
        response = self.es.update_by_query(
            index=target,
            body={
                "script": {
                    "source": """
                        if (ctx._source.circular_no != null) {
                            String normalized = ctx._source.circular_no.toString()
                                .replace(' ', '')
                                .toUpperCase();
                            ctx._source.circular_no_norm = normalized;
                        }
                    """,
                    "lang": "painless"
                },
                "query": {
                    "bool": {
                        "must": [{"exists": {"field": "circular_no"}}],
                        "must_not": [{"exists": {"field": "circular_no_norm"}}]
                    }
                }
            },
            refresh=True
        )
        
        logger.info(f"[Elasticsearch] backfill circular_no_norm on '{target}': updated={response.get('updated')}")
        return dict(response)

    # --------------------------------------------------------------------------
    # Exact identifier lookup methods
    # --------------------------------------------------------------------------

    def search_by_identifier(
        self,
        identifier: str,
        index_name: str,
        identifier_field: str = "circular_no",
        size: int = 10,
        from_date: str | None = None,
        to_date: str | None = None,
    ) -> list[dict]:
        """
        Perform exact lookup for a regulatory identifier.
        
        Parameters
        ----------
        identifier : str
            Normalized identifier to search for
        index_name : str
            Elasticsearch index to search
        identifier_field : str
            Field name containing the identifier (default: "circular_no")
        size : int
            Maximum number of results to return
            
        Returns
        -------
        list[dict]
            List of matching documents
        """
        logger.info(
            f"[Elasticsearch] Exact lookup | "
            f"Index='{index_name}' | "
            f"Field='{identifier_field}' | "
            f"Identifier='{identifier}' | "
            f"Size={size}"
        )
        
        # Normalize the identifier for exact matching
        # Remove all whitespace and convert to uppercase for consistent matching
        normalized_identifier = re.sub(r'\s+', '', identifier).upper()
        
        # Build should clause with multiple variations for flexible matching
        should_clauses = []
        
        # 1. Exact match using circular_no_norm field (normalized format)
        should_clauses.append({
            "term": {
                "circular_no_norm": {
                    "value": normalized_identifier
                }
            }
        })
        
        # 2. Match with spaces (for "SEBI - 0055/2006" format)
        should_clauses.append({
            "term": {
                f"{identifier_field}.keyword": {
                    "value": identifier
                }
            }
        })
        
        # 3. Match with all spaces removed (normalized)
        should_clauses.append({
            "term": {
                f"{identifier_field}.keyword": {
                    "value": normalized_identifier
                }
            }
        })
        
        # 4. Match with spaces preserved (original query format)
        should_clauses.append({
            "term": {
                f"{identifier_field}.keyword": {
                    "value": identifier.replace('-', ' - ')
                }
            }
        })
        
        # 5. Wildcard match for flexible space handling
        wildcard_pattern = normalized_identifier.replace('-', '*-*').replace('/', '*/*')
        should_clauses.append({
            "wildcard": {
                f"{identifier_field}.keyword": {
                    "value": f"*{wildcard_pattern}*"
                }
            }
        })
        
        # 6. Match with single space around hyphen (for "SEBI - XXXX/XXXX" format)
        # This handles the common format with space before and after hyphen
        space_hyphen_format = re.sub(r'\s*-\s*', ' - ', identifier)
        should_clauses.append({
            "term": {
                f"{identifier_field}.keyword": {
                    "value": space_hyphen_format
                }
            }
        })
        
        # 7. Match with flexible space variations using regexp
        # This allows for variable whitespace around hyphens and slashes
        regexp_pattern = normalized_identifier.replace('-', r'\s*-\s*').replace('/', r'\s*/\s*')
        should_clauses.append({
            "regexp": {
                f"{identifier_field}.keyword": {
                    "value": f".*{regexp_pattern}.*",
                    "case_insensitive": True
                }
            }
        })
        
        is_nse_lookup = index_name == settings.elasticsearch_index_nse
        nse_number = None
        if is_nse_lookup:
            from services.search.identifier_extractor import NSE_CIRCULAR_ISSUERS, parse_nse_circular_no

            variants = {normalized_identifier}
            nse_number = parse_nse_circular_no(normalized_identifier)
            if nse_number:
                issuer, department, number = nse_number
                variants.update({
                    f"{department}{number}",
                    f"{department}/{number}",
                    f"{department}-{number}",
                    f"{department} {number}",
                })
                for prefix in (issuer,) if issuer else NSE_CIRCULAR_ISSUERS:
                    variants.update({
                        f"{prefix}/{department}/{number}",
                        f"{prefix} / {department} / {' / '.join(number.split('/'))}",
                    })

            # Existing indices can map circular_no as either keyword or text.
            # Search the same field in both mappings and verify analyzed hits.
            should_clauses = [
                {"term": {field: {"value": value, "case_insensitive": True, "boost": 4}}}
                for field in (identifier_field, f"{identifier_field}.keyword")
                for value in sorted(variants)
            ] + [
                {"match_phrase": {identifier_field: value}}
                for value in sorted(variants)
            ]

        if index_name == settings.elasticsearch_index_sebi:
            should_clauses = [
                {"term": {field: {"value": normalized_identifier, "case_insensitive": True}}}
                for field in ("circular_no_norm", identifier_field, f"{identifier_field}.keyword")
            ]

        if index_name == settings.elasticsearch_index_sat:
            # SAT has used both direct keyword fields and .keyword subfields.
            spaced_identifier = re.sub(r"[-/]", lambda match: f" *{match[0]} *", normalized_identifier)
            should_clauses = [{"term": {"circular_no_norm": {
                "value": normalized_identifier, "case_insensitive": True,
            }}}]
            for field in (identifier_field, f"{identifier_field}.keyword"):
                should_clauses.append({"regexp": {field: {
                    "value": spaced_identifier, "case_insensitive": True,
                }}})

        es_query = {
            "bool": {
                "should": should_clauses,
                "minimum_should_match": 1
            }
        }
        date_range = {bound: value for bound, value in (("gte", from_date), ("lte", to_date)) if value}
        if date_range:
            es_query["bool"]["filter"] = [{"range": {"published_date": date_range}}]
        
        try:
            response = self.es.search(
                index=index_name,
                size=size,
                query=es_query,
                ignore_unavailable=True,
            )
            
            hits = response["hits"]["hits"]
            total = response["hits"]["total"]["value"]
            if is_nse_lookup:
                verified = []
                for hit in hits:
                    stored = str(hit["_source"].get(identifier_field) or "")
                    if re.sub(r"\s+", "", stored).upper() == normalized_identifier:
                        verified.append(hit)
                        continue
                    parsed = parse_nse_circular_no(stored)
                    if parsed and nse_number and parsed[1:] == nse_number[1:]:
                        if not parsed[0] or not nse_number[0] or parsed[0] == nse_number[0]:
                            verified.append(hit)
                hits = verified

            logger.info(
                f"[Elasticsearch] Exact lookup | "
                f"Index='{index_name}' | "
                f"Identifier='{identifier}' | "
                f"TotalHits={total} | "
                f"Retrieved={len(hits)} results"
            )
            
            # Log top 5 results for brevity
            for idx, hit in enumerate(hits[:5]):
                source = hit.get("_source", {})
                score = hit.get("_score", 0.0)
                logger.info(
                    f"[Elasticsearch] Exact lookup | "
                    f"Rank={idx+1} | "
                    f"ID={hit['_id']} | "
                    f"Score={score:.4f} | "
                    f"Title='{source.get('title', 'N/A')}' | "
                    f"Identifier='{source.get(identifier_field, 'N/A')}'"
                )
            
            if len(hits) > 5:
                logger.info(f"[Elasticsearch] Exact lookup | ... and {len(hits) - 5} more results")
            
            return hits
            
        except Exception as exc:
            logger.error(
                f"[Elasticsearch] Exact lookup error | "
                f"Index='{index_name}' | "
                f"Identifier='{identifier}' | "
                f"Error={str(exc)}"
            )
            return []

    def search_by_identifier_with_fallback(
        self,
        identifier: str,
        index_name: str,
        identifier_field: str = "circular_no",
        size: int = 10,
    ) -> tuple[list[dict], bool]:
        """
        Perform exact lookup with fallback to wildcard search if term query fails.
        
        Parameters
        ----------
        identifier : str
            Normalized identifier to search for
        index_name : str
            Elasticsearch index to search
        identifier_field : str
            Field name containing the identifier (default: "circular_no")
        size : int
            Maximum number of results to return
            
        Returns
        -------
        tuple[list[dict], bool]
            (results, exact_match_found) where exact_match_found indicates
            whether the exact term query succeeded
        """
        # First try exact term match
        exact_results = self.search_by_identifier(
            identifier=identifier,
            index_name=index_name,
            identifier_field=identifier_field,
            size=size,
        )
        
        if exact_results:
            return exact_results, True
        
        # Fallback: try wildcard search (for cases where identifier has special chars)
        logger.info(
            f"[Elasticsearch] Exact lookup fallback | "
            f"Index='{index_name}' | "
            f"Identifier='{identifier}' | "
            f"Reason='No exact match found'"
        )
        
        wildcard_query = {
            "wildcard": {
                f"{identifier_field}.keyword": {
                    "value": f"*{identifier}*",
                    "case_insensitive": True
                }
            }
        }
        
        try:
            response = self.es.search(
                index=index_name,
                size=size,
                query=wildcard_query,
                ignore_unavailable=True,
            )
            
            hits = response["hits"]["hits"]
            total = response["hits"]["total"]["value"]
            
            logger.info(
                f"[Elasticsearch] Exact lookup fallback | "
                f"Index='{index_name}' | "
                f"Identifier='{identifier}' | "
                f"TotalHits={total} | "
                f"Retrieved={len(hits)} results"
            )
            
            if hits:
                return hits, False

            return hits, False
            
        except Exception as exc:
            logger.error(
                f"[Elasticsearch] Exact lookup fallback error | "
                f"Index='{index_name}' | "
                f"Identifier='{identifier}' | "
                f"Error={str(exc)}"
            )
            return [], False

    def search_by_title(
        self,
        title: str,
        index_name: str,
        size: int = 10,
    ) -> list[dict]:
        """
        Perform exact title match search.
        
        Parameters
        ----------
        title : str
            Title to search for
        index_name : str
            Elasticsearch index to search
        size : int
            Maximum number of results to return
            
        Returns
        -------
        list[dict]
            List of matching documents
        """
        logger.info(
            f"[Elasticsearch] Title search | "
            f"Index='{index_name}' | "
            f"Title='{title}' | "
            f"Size={size}"
        )
        
        # Normalize the title for exact matching
        # Remove all whitespace and convert to uppercase for consistent matching
        normalized_title = re.sub(r'\s+', '', title).upper()
        
        # Build should clause with multiple variations for flexible matching
        should_clauses = []
        
        # 1. Exact title match using title.keyword
        should_clauses.append({
            "term": {
                "title.keyword": {
                    "value": title
                }
            }
        })
        
        # 2. Match with spaces preserved (original query format)
        should_clauses.append({
            "term": {
                "title.keyword": {
                    "value": title.replace('-', ' - ')
                }
            }
        })
        
        # 3. Match with all spaces removed (normalized)
        should_clauses.append({
            "term": {
                "title.keyword": {
                    "value": normalized_title
                }
            }
        })
        
        # 4. Wildcard match for flexible space handling
        wildcard_pattern = normalized_title.replace('-', '*-*').replace('/', '*/*')
        should_clauses.append({
            "wildcard": {
                "title.keyword": {
                    "value": f"*{wildcard_pattern}*"
                }
            }
        })
        
        # 5. Match with single space around hyphen (for "SEBI - XXXX/XXXX" format)
        space_hyphen_format = re.sub(r'\s*-\s*', ' - ', title)
        should_clauses.append({
            "term": {
                "title.keyword": {
                    "value": space_hyphen_format
                }
            }
        })
        
        # 6. Match with flexible space variations using regexp
        regexp_pattern = normalized_title.replace('-', r'\s*-\s*').replace('/', r'\s*/\s*')
        should_clauses.append({
            "regexp": {
                "title.keyword": {
                    "value": f".*{regexp_pattern}.*",
                    "case_insensitive": True
                }
            }
        })
        
        es_query = {
            "bool": {
                "should": should_clauses,
                "minimum_should_match": 1
            }
        }
        
        try:
            response = self.es.search(
                index=index_name,
                size=size,
                query=es_query,
                ignore_unavailable=True,
            )
            
            hits = response["hits"]["hits"]
            total = response["hits"]["total"]["value"]
            
            logger.info(
                f"[Elasticsearch] Title search | "
                f"Index='{index_name}' | "
                f"Title='{title}' | "
                f"TotalHits={total} | "
                f"Retrieved={len(hits)} results"
            )
            
            # Log top 5 results for brevity
            for idx, hit in enumerate(hits[:5]):
                source = hit.get("_source", {})
                score = hit.get("_score", 0.0)
                logger.info(
                    f"[Elasticsearch] Title search | "
                    f"Rank={idx+1} | "
                    f"ID={hit['_id']} | "
                    f"Score={score:.4f} | "
                    f"Title='{source.get('title', 'N/A')}' | "
                    f"Authority='{source.get('source_name', source.get('authority', 'N/A'))}'"
                )
            
            if len(hits) > 5:
                logger.info(f"[Elasticsearch] Title search | ... and {len(hits) - 5} more results")
            
            return hits
            
        except Exception as exc:
            logger.error(
                f"[Elasticsearch] Title search error | "
                f"Index='{index_name}' | "
                f"Title='{title}' | "
                f"Error={str(exc)}"
            )
            return []
    @staticmethod
    def _sat_content_clauses(query: str) -> list[dict]:
        return [
            {"match_phrase": {"content": {
                "query": query, "boost": 5, "_name": "sat_phrase_content",
            }}},
            {"match": {"content": {
                "query": query, "operator": "and", "boost": 3,
            }}},
            {"match": {"document_summary": {"query": query, "boost": 1}}},
        ]

    def search_in_content_sat(self, query: str, size: int = 10):
        """
        Search SAT appellant/respondent names and other terms
        directly inside the existing indexed content field.
        """

        try:
            response = self.es.search(
                index=settings.elasticsearch_index_sat,
                size=size,
                query={
                    "bool": {
                        "should": self._sat_content_clauses(query),
                        "minimum_should_match": 1
                    }
                },
                highlight={
                    "fields": {
                        "content": {
                            "number_of_fragments": 3,
                            "fragment_size": 300
                        }
                    }
                }
            )
            
            return response["hits"]["hits"]

        except Exception as e:
            logger.exception("SAT content search failed: %s", e)
            return []

    @staticmethod
    def _entity_clauses(query: str, match_prefix: str = "sat_phrase") -> list[dict]:
        name = " ".join(query.split())
        clauses = [
            {"match_phrase": {"named_entities": {
                "query": name, "boost": 24, "_name": f"{match_prefix}_named_entities",
            }}},
            {"term": {"named_entities.keyword": {
                "value": name, "case_insensitive": True,
                "boost": 24, "_name": f"{match_prefix}_named_entities_exact",
            }}},
            {"match": {"named_entities": {
                "query": name, "operator": "and", "boost": 5,
            }}},
        ]
        # Legacy records store the entire entity list as one keyword value.
        # Restrict substring matching to multiword, reasonably sized names.
        if 2 <= len(name.split()) <= 8 and len(name) <= 128:
            escaped = name.replace("\\", "\\\\").replace("*", "\\*").replace("?", "\\?")
            for field in ("named_entities", "named_entities.keyword"):
                clauses.append({"wildcard": {field: {
                    "value": f"*{escaped}*", "case_insensitive": True,
                    "boost": 20, "_name": f"{match_prefix}_{field}_substring",
                }}})
        return clauses

    def search_named_entities_sat(
        self,
        query: str,
        size: int = 10
        ) -> list[dict[str, Any]]:
        try:
            query = query.strip()

            if not query:
                return []

            response = self.es.search(
                index=settings.elasticsearch_index_sat,
                size=size,
                query={
                    "bool": {
                        "should": self._entity_clauses(query),
                        "minimum_should_match": 1
                    }
                }
            )

            hits = response["hits"]["hits"]

            logger.info(
                "[SAT Entity Search] Query='%s' | Results=%s",
                query,
                len(hits)
            )
            
            return hits

        except Exception as exc:
            logger.exception(
                "SAT named entity search failed: %s", exc
            )
            raise
