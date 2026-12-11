"""
Full RAG Q&A Workflow using Vector Search (Qdrant).

BM25 hybrid search is disabled - using vector-only retrieval.
"""

import os
import re
import json
from typing import Dict, Any, List, Optional
from services.rag.document_processor import process_document
from services.rag.qdrant_service import QdrantClientService
from services.rag.embedding_service import EmbeddingService
from services.rag.hybrid_retriever import HybridRetriever
from services.rag.retrieval_context import RetrievalContext, RetrievalMode
from services.db.document_registry import DocumentRegistry
from services.llm.llm_service import ApexCoderMaxService, user_friendly_error
from utils.logging import setup_logging

logger = setup_logging("qa_workflow")

# Session tracking for recently uploaded documents
# TODO: Replace with proper session management when frontend implements document selection
_recent_uploads = {}  # session_id -> doc_id mapping (per session; was a single shared 'default' key)

_PAGE_REF_RE = re.compile(r"\bpage\s*(?:no\.?|number|#)?\s*(\d{1,4})\b", re.I)


def _env_on(name: str, default: str = "true") -> bool:
    return os.getenv(name, default).strip().lower() not in ("0", "false", "no", "off")


_NOT_FOUND_RE = re.compile(r"^\s*this information is not in the provided (context|document)", re.I)
_STRONG_FOLLOWUP_RE = re.compile(
    r"\b(they|them|their|above|previous|earlier|former|latter|same|aforementioned)\b", re.I)
_FOLLOWUP_RE = re.compile(
    r"\b(it|its|this|that|these|those|they|them|their|he|she|his|her|above|previous|earlier|"
    r"same|former|latter|more|else|other|further|also|too|again|first|second|third|last)\b",
    re.I,
)


class QAWorkflow:
    """
    Full RAG workflow:
    1. Index document in Qdrant (with embeddings)
    2. Vector search with RetrievalContext
    3. LLM answer generation
    """
    
    def __init__(self):
        logger.info("Initializing RAG Q&A workflow...")
        try:
            # Initialize services
            self.qdrant = QdrantClientService.get_instance()
            self.embedding = EmbeddingService.get_instance()
            self.retriever = HybridRetriever(self.qdrant, self.embedding)
            # Q&A switched from local Ollama to Apex-Coder-Max
            self.llm = ApexCoderMaxService()
            
            logger.info("? RAG Q&A workflow initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize RAG workflow: {e}")
            raise
    
    def execute(
        self,
        query: str,
        file_path: str = None,
        selected_doc_ids: List[str] = None,
        original_filename: str = None,
        session_id: str = None,  # NEW: Session ID for temp doc searching
        chat_history: str = None  # Recent conversation, so follow-up questions are understood
    ) -> Dict[str, Any]:
        """
        Execute RAG Q&A workflow.
        
        Args:
            query: Question to answer
            file_path: Path to document (if uploading new)
            selected_doc_ids: List of doc_ids to search (if querying existing docs)
            original_filename: Original filename (before temp save)
            
        Returns:
            Dict with answer or error
        """
        try:
            logger.info(f"Processing RAG query: {query}")

            # Detect "extraction"/"list everything" style queries (action tracker,
            # risk register, decision log, "list all ...") which need far more
            # retrieved chunks than a single-fact question ("what is the date?")
            # — a handful of top chunks isn't enough to compile a full list that
            # may be scattered across many pages of a large document.
            is_extraction_query = bool(re.search(
                r'\b(action\s*tracker|action\s*items?|risk\s*register|decision\s*register|'
                r'decision\s*log|list\s+all|list\s+every|extract\s+all|all\s+actions?|'
                r'all\s+risks?|all\s+decisions?|every\s+action|every\s+risk|every\s+decision)\b',
                query.lower()
            ))
            retrieval_top_k = 40 if is_extraction_query else 24
            answer_chunk_count = 20 if is_extraction_query else 8
            if is_extraction_query:
                logger.info(
                    f"Extraction-style query detected — widening retrieval to "
                    f"top_k={retrieval_top_k}, chunks-to-LLM={answer_chunk_count}"
                )

            # Initialize document_id for tracking
            document_id = None
            
            # ===== STEP 1: Create RetrievalContext =====
            
            # Case 1: User uploaded a file
            if file_path:
                logger.info(f"Processing uploaded document: {file_path}")
                
                # Get original filename for registry lookup
                filename = original_filename if original_filename else os.path.basename(file_path)
                
                # Check document registry FIRST (reliable deduplication)
                registry = DocumentRegistry.get_instance()
                file_hash = registry.compute_file_hash(file_path)
                existing_doc = registry.find_by_file_hash(file_hash) if file_hash else None
                if not existing_doc:
                    by_name = registry.find_by_filename(filename)
                    # Reuse a same-named doc only if it has no stored hash (legacy row)
                    # or the hash matches; a different file with the same name must be
                    # re-indexed, otherwise answers come from the OLD document.
                    if by_name and (not by_name.get("file_hash") or not file_hash
                                    or by_name.get("file_hash") == file_hash):
                        existing_doc = by_name
                
                if existing_doc:
                    # Document already indexed - use existing doc_id
                    document_id = existing_doc['doc_id']
                    logger.info(f"? Found in registry: {filename} ? doc_id={document_id}")
                else:
                    # New document - generate doc_id and index
                    document_id = registry.generate_doc_id()
                    logger.info(f"?? New document: {filename} ? doc_id={document_id}")
                    
                    # Index the document
                    success = process_document(
                        file_path=file_path,
                        doc_id=int(document_id),
                        meeting_id=1,  # Default
                        update=False,
                        original_filename=original_filename
                    )
                    
                    if not success:
                        return {
                            "success": False,
                            "error": "Failed to index document"
                        }
                    
                    # Register in SQLite for future lookups
                    registry.register_document(
                        doc_id=document_id,
                        filename=filename,
                        file_hash=file_hash,
                        chunk_count=0  # Could track actual count
                    )
                    logger.info("? Document indexed and registered")
                
                # Track this upload for future queries (session tracking)
                _recent_uploads[session_id or 'default'] = str(document_id)
                logger.info(f"?? Tracked upload in session: doc_id={document_id}")
                
                # Create UPLOAD_SESSION context - scope to this document
                context = RetrievalContext.from_upload(str(document_id), top_k=retrieval_top_k)
                logger.info(f"?? Created {context}")
            
            # Case 2: User selected docs from sidebar
            elif selected_doc_ids and len(selected_doc_ids) > 0:
                logger.info(f"Querying {len(selected_doc_ids)} selected documents")
                
                # Convert to strings if needed
                doc_ids = [str(d) for d in selected_doc_ids]
                context = RetrievalContext.from_doc_ids(doc_ids, top_k=retrieval_top_k)
                logger.info(f"?? Created {context}")
            
            # Case 3: Check for recent upload (session tracking fallback)
            elif (session_id or 'default') in _recent_uploads:
                recent_doc_id = _recent_uploads[session_id or 'default']
                logger.info(f"Using recently uploaded document from session: doc_id={recent_doc_id}")
                context = RetrievalContext.from_upload(recent_doc_id, top_k=retrieval_top_k)
                logger.info(f"?? Created {context} (from session)")
                document_id = recent_doc_id  # For return value
            
            # Case 4: Global search (last resort)
            else:
                logger.info(f"Querying entire knowledge base (GLOBAL mode) - no recent uploads found in session")
                context = RetrievalContext.from_global(top_k=retrieval_top_k)
                logger.info(f"?? Created {context}")
            
            # ===== STEP 2: Retrieve relevant chunks =====
            
            logger.info("Searching for relevant chunks...")
            # Understand the question first: self-contained form, keywords/synonyms the
            # document might use, and alternative phrasings.
            analysis = self._analyze_query(query, chat_history)
            standalone_query = analysis["standalone"]
            search_queries = [query]
            if standalone_query and standalone_query.strip().lower() != query.strip().lower():
                search_queries.append(standalone_query)
                logger.info(f"Question resolved: '{query}' -> '{standalone_query}'")
            search_queries += analysis["alternates"][:2]
            page_m = _PAGE_REF_RE.search(query)
            page_hint = int(page_m.group(1)) if page_m else None

            try:
                results = self.retriever.search_hybrid(
                    queries=search_queries,
                    keywords=analysis["keywords"],
                    context=context,
                    session_id=session_id,
                    top_k=retrieval_top_k + (10 if page_hint else 0),
                    page=page_hint,
                )
            except Exception as e:
                logger.warning(f"Hybrid search failed ({e}); falling back to basic retrieval")
                results = self.retriever.search_with_context(query, context, session_id=session_id)
            
            if not results:
                logger.warning("No relevant chunks found")
                return {
                    "success": False,
                    "error": "No relevant information found. Please try rephrasing your question."
                }
            
            logger.info(f"Retrieved {len(results)} chunks")
            
            # ===== STEP 2.5: Focus on single document for GLOBAL search =====
            # To avoid concept mixing, select the most relevant document (by TOP chunk score)
            # This uses the best individual chunk score, not total, to avoid bias toward large docs
            
            if context.mode == RetrievalMode.GLOBAL and len(results) > 0:
                results = self._focus_on_best_document(results)
                logger.info(f"?? Focused to {len(results)} chunks from best document")
            
            # ===== STEP 3: Generate answer with LLM =====
            
            # Let the LLM pick the passages that truly answer the question (meaning-based
            # re-ranking), then pull in the chunk that continues the best hits (answers
            # very often run across a chunk / page boundary).
            if is_extraction_query or len(results) <= 3 or not _env_on("QA_LLM_RERANK"):
                top_chunks = results[:answer_chunk_count]
            else:
                top_chunks = self._llm_rerank(standalone_query or query, results, answer_chunk_count)
            if not is_extraction_query:
                top_chunks = self._expand_with_neighbors(top_chunks, context, max_extra=4)
            
            # Build context string
            context_text = self._format_context(top_chunks)
            
            # Generate answer
            logger.info("Generating answer with LLM...")
            prompt = self._build_prompt(query, context_text, chat_history, standalone_query)
            answer = self.llm.generate(prompt)
            
            # Allow short answers (dates, numbers, etc.) - only reject truly empty responses
            if not answer or len(answer.strip()) < 3:
                logger.warning("LLM generated empty answer")
                return {
                    "success": False,
                    "error": "Could not generate a meaningful answer"
                }
            
            logger.info("? Answer generated successfully")
            
            return {
                "success": True,
                "answer": answer,
                "doc_id": document_id,  # Return for session tracking
                "not_in_document": bool(_NOT_FOUND_RE.match(answer)) and len(answer) < 200,
                "sources": self._extract_sources(top_chunks)
            }
            
        except Exception as e:
            logger.error(f"RAG Q&A workflow failed: {str(e)}", exc_info=True)
            return {
                "success": False,
                "error": user_friendly_error(e)
            }
    
    def _format_context(self, chunks: List[Dict]) -> str:
        """Format retrieved chunks into context string for LLM."""
        context_parts = []
        
        for i, chunk in enumerate(chunks, 1):
            doc_name = chunk.get("document_name", "Unknown")
            text = chunk.get("text", "")
            page_num = chunk.get("page_number")
            chunk_idx = chunk.get("chunk_index", i)
            
            # Build section reference
            section_ref = f"Section {chunk_idx}"
            if page_num:
                section_ref = f"Page {page_num}, {section_ref}"
            
            context_parts.append(
                f"--- Source: {doc_name} ({section_ref}) ---\n{text}\n"
            )
        
        return "\n".join(context_parts)
    
    def _build_prompt(self, question: str, context: str, chat_history: str = None,
                      standalone_question: str = None) -> str:
        """Build LLM prompt for answer generation with strict grounding."""
        history_block = ""
        if chat_history and chat_history.strip():
            history_block = (
                "**Conversation so far** (only to understand what the question refers to - "
                "it is NOT a source of facts):\n"
                f"{chat_history.strip()[-3000:]}\n\n"
            )
        q_block = f"**Question:** {question}"
        if standalone_question and standalone_question.strip().lower() != question.strip().lower():
            q_block += f"\n**Question restated with full context:** {standalone_question}"
        return f"""You are a precise document analyst. The context below is excerpted from the user's uploaded document. Answer ONLY from that context.

{history_block}**Context from Documents:**
{context}

{q_block}

**STRICT INSTRUCTIONS:**
1. Answer ONLY using information explicitly stated in the context above
2. Be direct and clear. If the question asks for several things (threats, risks, reasons, steps, names), include EVERY relevant point found in the context, and keep figures, names, dates and countries exactly as written
3. Do NOT include quotes or source citations (these are shown separately)
4. Do NOT conflate or merge different concepts - keep them separate and distinct
5. If two different rules apply to different scenarios, explain each separately
6. If the context doesn't contain the answer, reply exactly: "This information is not in the provided context."
7. Never add information or interpretations not directly supported by the context

**Answer:**"""

    def _analyze_query(self, query: str, chat_history: str = None) -> Dict[str, Any]:
        """
        One LLM call that understands what the user wants:
          standalone  - the question rewritten to be self-contained (resolves it/that/...)
          keywords    - words/phrases and synonyms the answering passage is likely to contain
          alternates  - 2 paraphrases, phrased the way a document would state it
        Falls back to the plain question if the LLM call or its JSON fails.
        """
        result: Dict[str, Any] = {"standalone": query, "keywords": [], "alternates": []}
        if not _env_on("QA_QUERY_EXPANSION"):
            result["standalone"] = self._rewrite_query(query, chat_history)
            return result
        try:
            hist = ""
            if chat_history and chat_history.strip():
                hist = f"Conversation so far:\n{chat_history.strip()[-2500:]}\n\n"
            prompt = (
                "You prepare search queries for a search engine over ONE uploaded document "
                "(e.g. an annual report, minutes, policy). Understand what the user really wants.\n\n"
                f"{hist}User question: {query}\n\n"
                "Return ONLY a JSON object with these keys:\n"
                '  "standalone": the question rewritten to be fully self-contained (resolve words like '
                "it/that/they/the above/the second one using the conversation); unchanged if already clear,\n"
                '  "keywords": 6-12 words or short phrases the answering passage probably contains - include '
                "synonyms and related terms (e.g. threats -> risks, challenges, headwinds, concerns), "
                "singular/plural and UK/US spellings,\n"
                '  "alternates": 2 paraphrases of the question, written the way the document itself might '
                "state it.\n"
                "Do NOT answer the question. JSON only."
            )
            out = self.llm.generate(prompt, max_tokens=350, temperature=0.0) or ""
            m = re.search(r"\{.*\}", out, re.S)
            data = json.loads(m.group(0)) if m else {}
            sa = str(data.get("standalone") or "").strip().strip('"')
            if 3 <= len(sa) <= 500:
                result["standalone"] = sa
            result["keywords"] = [str(k)[:60] for k in (data.get("keywords") or []) if str(k).strip()][:12]
            result["alternates"] = [str(a)[:300] for a in (data.get("alternates") or []) if str(a).strip()][:2]
            logger.info(f"Query analysis: keywords={result['keywords']} alternates={len(result['alternates'])}")
        except Exception as e:
            logger.warning(f"Query analysis failed ({e}); using plain question")
            result["standalone"] = self._rewrite_query(query, chat_history)
        return result

    def _llm_rerank(self, question: str, chunks: List[Dict], keep: int) -> List[Dict]:
        """
        Ask the LLM which of the top candidate passages actually contain what is needed to
        answer (including passages that continue an answer). Falls back to fusion order.
        The two best fusion hits are always kept as a safety net.
        """
        cands = chunks[:24]
        try:
            listing = "\n".join(
                f"[{i + 1}] (page {c.get('page_number') or '?'}) "
                f"{(c.get('text') or '')[:500].replace(chr(10), ' ')}"
                for i, c in enumerate(cands)
            )
            prompt = (
                "You are selecting passages from a document to answer a question.\n"
                f"Question: {question}\n\nPassages:\n{listing}\n\n"
                "List the numbers of ALL passages that contain information needed to answer the "
                "question (also passages that continue an answer started in another passage), most "
                "relevant first. Output ONLY the numbers separated by commas, e.g. 4,2,7. "
                "If none are relevant output NONE."
            )
            out = self.llm.generate(prompt, max_tokens=80, temperature=0.0) or ""
            picked: List[int] = []
            for n in re.findall(r"\d+", out):
                i = int(n)
                if 1 <= i <= len(cands) and i not in picked:
                    picked.append(i)
            if not picked:
                return chunks[:keep]
            sel = [cands[i - 1] for i in picked][:keep]
            for c in cands[:2]:
                if not any(c is s for s in sel):
                    sel.append(c)
            logger.info(f"LLM re-rank picked passages {picked} of {len(cands)}")
            return sel
        except Exception as e:
            logger.warning(f"LLM re-rank skipped: {e}")
            return chunks[:keep]

    def _rewrite_query(self, query: str, chat_history: str = None) -> str:
        """
        Turn a follow-up ("what about the second one?", "and its cost?") into a
        standalone question using the recent conversation, so retrieval searches
        for the right thing. Returns the original query when there is nothing to
        resolve or if the LLM call fails.
        """
        if not chat_history or not chat_history.strip():
            return query
        if len(query.split()) > 14 and not _STRONG_FOLLOWUP_RE.search(query):
            return query  # long, self-contained question
        try:
            prompt = (
                "Rewrite the LAST user question so it is fully self-contained, using the "
                "conversation for context (resolve words like it/that/they/the above/the second one). "
                "Do NOT answer it. Keep every key term and number. If it is already self-contained, "
                "return it unchanged. Output ONLY the rewritten question on one line.\n\n"
                f"Conversation:\n{chat_history.strip()[-2500:]}\n\n"
                f"Last user question: {query}\n\nRewritten question:"
            )
            out = (self.llm.generate(prompt, max_tokens=150, temperature=0.0) or "").strip()
            out = out.splitlines()[0].strip().strip('"') if out else ""
            if 3 <= len(out) <= 500:
                return out
        except Exception as e:
            logger.warning(f"Query rewrite failed ({e}); using original query")
        return query

    def _expand_with_neighbors(self, top_chunks: List[Dict], context: RetrievalContext,
                               max_extra: int = 2) -> List[Dict]:
        """
        For a single-document scope, add the chunk that continues each of the two best
        hits (or the one before it if it is the last chunk) and return everything in
        document order, so an answer split across a chunk/page break is not cut off.
        """
        try:
            if (context.mode == RetrievalMode.GLOBAL or not context.active_doc_ids
                    or len(context.active_doc_ids) != 1 or not top_chunks):
                return top_chunks
            doc_id = context.active_doc_ids[0]
            all_chunks = self.qdrant.get_chunks_by_doc_id(doc_id, limit=3000)
            by_idx = {c.get("chunk_index"): c for c in all_chunks}
            present = {c.get("chunk_index") for c in top_chunks}
            extras = []
            for c in top_chunks[:3]:
                idx = c.get("chunk_index")
                if not isinstance(idx, int):
                    continue
                for n in (idx + 1, idx - 1):
                    if len(extras) >= max_extra:
                        break
                    if n in by_idx and n not in present:
                        nb = dict(by_idx[n])
                        nb["document_id"] = doc_id
                        extras.append(nb)
                        present.add(n)
                        break
            if not extras:
                return top_chunks
            combined = top_chunks + extras
            combined.sort(key=lambda c: c.get("chunk_index", 0) if isinstance(c.get("chunk_index"), int) else 0)
            logger.info(f"Added {len(extras)} neighbouring chunk(s) for continuity")
            return combined
        except Exception as e:
            logger.warning(f"Neighbour expansion skipped: {e}")
            return top_chunks

    def retrieve_context_text(
        self,
        query: str,
        file_path: str = None,
        selected_doc_ids: List[str] = None,
        original_filename: str = None,
        session_id: str = None,
        max_chars: int = 12000,
    ) -> str:
        """
        Relevant excerpts (as plain text) from the active document, for tools that are
        not Q&A themselves (e.g. writing an email about the document).
        Returns "" if there is no indexed document or nothing relevant.
        """
        try:
            doc_ids = None
            if file_path:
                registry = DocumentRegistry.get_instance()
                fh = registry.compute_file_hash(file_path)
                existing = (registry.find_by_file_hash(fh) if fh else None) or \
                    registry.find_by_filename(original_filename or os.path.basename(file_path))
                if existing:
                    doc_ids = [str(existing["doc_id"])]
            elif selected_doc_ids:
                doc_ids = [str(d) for d in selected_doc_ids]
            if not doc_ids:
                return ""
            ctx = RetrievalContext.from_doc_ids(doc_ids, top_k=8)
            results = self.retriever.search_with_context(query, ctx, session_id=session_id)[:4]
            return self._format_context(results)[:max_chars] if results else ""
        except Exception as e:
            logger.warning(f"retrieve_context_text failed: {e}")
            return ""
    
    def _extract_sources(self, chunks: List[Dict]) -> List[Dict]:
        """Extract source information from chunks for display."""
        sources = []
        seen = set()
        
        for chunk in chunks:
            doc_name = chunk.get("document_name", "Unknown")
            page_num = chunk.get("page_number")
            chunk_idx = chunk.get("chunk_index", 0)
            text = chunk.get("text", "")[:250]  # First 250 chars
            
            # Build section reference
            section = f"Section {chunk_idx}"
            if page_num:
                section = f"Page {page_num}, {section}"
            
            # Unique key to avoid duplicates
            key = f"{doc_name}|{chunk_idx}"
            if key not in seen:
                seen.add(key)
                sources.append({
                    "document_name": doc_name,
                    "section": section,
                    "text": text
                })
        
        return sources
    
    def _focus_on_best_document(self, results: List[Dict]) -> List[Dict]:
        """
        Focus on the single most relevant document to avoid concept mixing.
        
        Algorithm (IMPROVED):
        1. Group chunks by document_id
        2. Find the document with the HIGHEST SINGLE CHUNK SCORE (not total)
        3. Check if this top chunk is significantly better than alternatives
        4. Return only chunks from that document
        
        Args:
            results: List of search results with document_id and score
            
        Returns:
            Filtered list containing only chunks from the best document
        """
        from collections import defaultdict
        
        # Group chunks by document, track max score per document
        doc_chunks = defaultdict(list)
        doc_max_score = defaultdict(float)  # Use MAX score, not total
        
        for chunk in results:
            doc_id = chunk.get("document_id", "unknown")
            score = chunk.get("hybrid_score", chunk.get("score", 0.0))
            
            doc_chunks[doc_id].append(chunk)
            doc_max_score[doc_id] = max(doc_max_score[doc_id], score)
        
        if not doc_max_score:
            return results
        
        # Find the document with highest MAX chunk score
        best_doc_id = max(doc_max_score.keys(), key=lambda d: doc_max_score[d])
        best_score = doc_max_score[best_doc_id]
        best_doc_name = doc_chunks[best_doc_id][0].get("document_name", "Unknown") if doc_chunks[best_doc_id] else "Unknown"
        
        logger.info(f"?? Best document: {best_doc_name} (doc_id={best_doc_id}, top_score={best_score:.2f})")
        logger.info(f"   Discarding chunks from {len(doc_max_score) - 1} other document(s)")
        
        # Return only chunks from the best document
        return doc_chunks[best_doc_id]


# Singleton instance
_workflow_instance: Optional[QAWorkflow] = None


def get_qa_workflow() -> QAWorkflow:
    """Get singleton workflow instance."""
    global _workflow_instance
    if _workflow_instance is None:
        _workflow_instance = QAWorkflow()
    return _workflow_instance
