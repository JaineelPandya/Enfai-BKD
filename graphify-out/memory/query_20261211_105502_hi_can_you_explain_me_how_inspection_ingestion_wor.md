---
type: "query"
date: "2026-12-11T10:55:02.940590+00:00"
question: "hi can you explain me how inspection ingestion works [inspection_indexer.py](ingestion/inspection_indexer.py)"
contributor: "graphify"
outcome: "useful"
source_nodes: ["inspection_indexer.py", "oracle_inspection_client.py", "search_inspection_cases()"]
---

# Q: hi can you explain me how inspection ingestion works [inspection_indexer.py](ingestion/inspection_indexer.py)

## Answer

Expanded from graph vocabulary: inspection, indexer, oracle, qdrant, elasticsearch. The graph identifies the indexer, Oracle client, and inspection search endpoint. Source verification shows that ingestion takes Oracle checklist rows (CSV-backed mock locally), builds searchable text and optional summaries, chunks and embeds the text, and writes each chunk to Qdrant and Elasticsearch under a deterministic map ID plus chunk index UUID. Incremental mode uses a creation/update timestamp watermark, pages by ICK_MAP_ID, deletes old chunks for touched IDs, and reinserts active rows. Full mode recreates both indexes. Worker and delete failures can be logged while state still advances. The indexer writes map_id while the inspection search response reads ick_map_id.

## Outcome

- Signal: useful

## Source Nodes

- inspection_indexer.py
- oracle_inspection_client.py
- search_inspection_cases()