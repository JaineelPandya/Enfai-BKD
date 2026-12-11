"""
app/services/byelaws/search_service.py — Byelaws domain adapter for the
unified search platform. Delegates to the existing RegulationsSearchService
(app/services/search/regulations_search_service.py) with the SEBI side of
that combined search switched off, so a standalone byelaws-only call never
touches the SEBI Qdrant collections or Elasticsearch index.
"""
import asyncio
from typing import Dict, List

from orchestrator.schema_mapper import SchemaMapper
from services.base_search_service import BaseSearchService
from services.search.regulations_search_service import RegulationsSearchService
from models.unified_response import SearchResult


class ByelawsSearchService(BaseSearchService):
    async def search(self, query: str, filters: Dict, top_k: int) -> List[SearchResult]:
        filters = filters or {}
        raw = await asyncio.to_thread(
            RegulationsSearchService().search,
            query,
            filters.get("from_date"),
            filters.get("to_date"),
            include_sebi=False,
            include_byelaws=True,
        )
        return SchemaMapper.extract(raw, domain="byelaws", top_k=top_k)
