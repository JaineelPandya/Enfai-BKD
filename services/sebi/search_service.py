"""
app/services/sebi/search_service.py — SEBI domain adapter for the unified
search platform. Delegates to the existing RegulationsSearchService
(app/services/search/regulations_search_service.py) with the byelaws side
of that combined search switched off, so a standalone SEBI-only call never
touches the byelaws Qdrant collection or Elasticsearch index.
"""
import asyncio
from typing import Dict, List

from orchestrator.schema_mapper import SchemaMapper
from services.base_search_service import BaseSearchService
from services.search.regulations_search_service import RegulationsSearchService
from models.unified_response import SearchResult


class SebiSearchService(BaseSearchService):
    async def search(self, query: str, filters: Dict, top_k: int) -> List[SearchResult]:
        filters = filters or {}
        raw = await asyncio.to_thread(
            RegulationsSearchService().search,
            query,
            filters.get("from_date"),
            filters.get("to_date"),
            include_sebi=True,
            include_byelaws=False,
        )
        return SchemaMapper.extract(raw, domain="sebi", top_k=top_k)
