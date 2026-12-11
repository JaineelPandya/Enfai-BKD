# Semantic search kit - how to add it to another project

## 1_core_semantic_search  (this is the accuracy fix - share this first)
| File | What it does |
|---|---|
| services/rag/hybrid_retriever.py | `search_hybrid()`: BM25 over the whole document + vector search of every query variant, RRF fusion, guaranteed candidates, page boost |
| services/rag/embedding_service.py | adds the BGE query instruction (queries only, NO re-indexing needed) |
| tools/qa_tool/workflow.py | query understanding (`_analyze_query`), LLM re-rank (`_llm_rerank`), continuation chunks, history-aware prompt, per-session upload tracking, hash-based dedup |
| tools/qa_tool/controller.py | passes `chat_history` through to the workflow |
| services/rag/qdrant_service.py | ONE tiny change: `get_chunks_by_doc_id` also returns `page_number` (copy only that line if their file differs) |

If their files differ from yours, do NOT overwrite blindly - diff and merge. The new logic lives in:
`HybridRetriever.search_hybrid/_get_corpus`, `QAWorkflow._analyze_query/_llm_rerank/_expand_with_neighbors/_build_prompt`, `EmbeddingService.encode_query`.

### What their project must provide (rename in the code if names differ)
- Qdrant payload per chunk: `document_id`, `document_name`, `chunk_index`, `text`, `page_number`
- `qdrant.get_chunks_by_doc_id(doc_id, limit)` and `qdrant.search_with_temp(query_vector, session_id, top_k, filters)`
- `llm.generate(prompt, max_tokens=..., temperature=...)` returning text
- `DocumentRegistry` with `compute_file_hash`, `find_by_file_hash`, `find_by_filename`, `register_document(file_hash=...)`
- `RetrievalContext` (from_upload / from_doc_ids / from_global, `.active_doc_ids`, `.get_filters()`)

### Settings (.env, all optional)
- QA_QUERY_EXPANSION=true|false   (extra LLM call that adds synonyms / paraphrases)
- QA_LLM_RERANK=true|false        (extra LLM call that picks the passages that truly answer)
- EMBEDDING_QUERY_INSTRUCTION=""  (set empty to disable the BGE instruction; auto-on for bge-*-en models)

## 2_optional_memory_and_routing  (only if they also have "forgets the chat / forgets the PDF")
Their orchestrator is probably different, so apply these 4 ideas instead of copying files:
1. The session wrapper must forward `session_id` to the orchestrator (ours was dropped = no memory at all).
2. Pass recent chat history (12 msgs x 1500 chars) to general chat AND to Q&A (`chat_history`).
3. Remember the uploaded file path + ORIGINAL filename + doc_id per session and reuse them when a follow-up has no file.
4. Planner/router must know "a document is loaded" and send document questions to Q&A (`_enforce_document_routing` in orchestrator.py).

## Notes
- Existing indexed documents keep working - no re-indexing.
- Cost: +2 short LLM calls per question; turn them off with the toggles above.
