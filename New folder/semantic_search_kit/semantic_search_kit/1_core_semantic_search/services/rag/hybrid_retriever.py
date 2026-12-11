"""
Hybrid Retriever

Combines vector (semantic) and BM25 (keyword) search for better retrieval.
Uses Qdrant for vector search, then re-ranks with BM25.
"""

import math
import re
import threading
from collections import Counter, OrderedDict
from typing import List, Dict, Any, Optional
from utils.logging import setup_logging
from services.rag.qdrant_service import QdrantClientService
from services.rag.embedding_service import EmbeddingService
from services.rag.retrieval_context import RetrievalContext, RetrievalMode
from services.rag.bm25_reranker import BM25Reranker

logger = setup_logging("hybrid_retriever")


# ─────────────────────────────────────────────────────────────────────────────
# Lexical side of the hybrid search: tokenizer + light stemmer + BM25 over the
# WHOLE document (not just the vector top-N), so any word the user types can
# pull in the chunk that contains it - even when the embedding missed it.
# ─────────────────────────────────────────────────────────────────────────────
_STOPWORDS = set("""
a an the of to in on for and or is are was were be been being by with at from as that this these those
it its what which who whom whose when where why how do does did can could should would will shall may
might any all some other more most such than then there their they them you your we our us i me my he
she his her not no nor so if into about over under again further also very just please tell give show
list explain describe say says said
""".split())


def _stem(w: str) -> str:
    """Tiny English stemmer: threats/threat, visualise/visualize/visualised -> same stem."""
    if len(w) <= 3 or w.isdigit():
        return w
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("ing") and len(w) > 5:
        w = w[:-3]
    elif w.endswith("ed") and len(w) > 4:
        w = w[:-2]
    elif w.endswith("es") and len(w) > 4:
        w = w[:-2]
    elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        w = w[:-1]
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w.replace("z", "s")


def analyze_tokens(text: str, bigrams: bool = True) -> List[str]:
    """Lowercase -> stopword removal -> stem; adds adjacent-word bigrams for phrase matching."""
    raw = re.findall(r"[a-z0-9]+", (text or "").lower())
    toks = [_stem(t) for t in raw if t not in _STOPWORDS and len(t) > 1]
    if bigrams and len(toks) > 1:
        toks = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    return toks


class _BM25:
    """Minimal BM25 (Okapi) with an inverted index; no external dependency."""

    def __init__(self, docs_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.n = len(docs_tokens)
        self.k1, self.b = k1, b
        self.dl = [len(d) for d in docs_tokens]
        self.avgdl = (sum(self.dl) / self.n) if self.n else 1.0
        self.post: Dict[str, List[tuple]] = {}
        for i, toks in enumerate(docs_tokens):
            for t, f in Counter(toks).items():
                self.post.setdefault(t, []).append((i, f))
        self.idf = {
            t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.post.items()
        }

    def scores(self, weights: Dict[str, float]) -> List[float]:
        out = [0.0] * self.n
        for t, w in weights.items():
            plist = self.post.get(t)
            if not plist:
                continue
            idf = self.idf[t]
            for i, f in plist:
                denom = f + self.k1 * (1 - self.b + self.b * self.dl[i] / (self.avgdl or 1.0))
                out[i] += w * idf * f * (self.k1 + 1) / denom
        return out


def _chunk_key(c: Dict[str, Any]):
    return (str(c.get("document_id", "")), c.get("chunk_index"), hash(c.get("text", "")))


def _normalize_hit(r: Dict[str, Any]) -> Dict[str, Any]:
    """Temp-collection hits keep their fields under 'metadata'; lift them to the top level."""
    if "metadata" in r and "document_id" not in r:
        r = dict(r)
        meta = r.get("metadata") or {}
        for k in ("document_id", "document_name", "chunk_index", "page_number"):
            r.setdefault(k, meta.get(k))
    return r


class HybridRetriever:
    """
    Hybrid retriever combining vector search and BM25 re-ranking.
    
    Pipeline:
    1. Vector search (Qdrant) - finds semantically similar chunks
    2. BM25 re-ranking - boosts exact keyword matches
    3. Combined hybrid score - weighted average
    """
    
    def __init__(
        self,
        qdrant_client: Optional[QdrantClientService] = None,
        embedding_service: Optional[EmbeddingService] = None,
        use_bm25_reranking: bool = True,
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4
    ):
        """
        Initialize retriever.
        
        Args:
            qdrant_client: Qdrant client instance (or uses singleton)
            embedding_service: Embedding service instance (or uses singleton)
            use_bm25_reranking: Whether to apply BM25 re-ranking (default True)
            vector_weight: Weight for vector scores in hybrid (default 0.6)
            bm25_weight: Weight for BM25 scores in hybrid (default 0.4)
        """
        self.qdrant = qdrant_client or QdrantClientService.get_instance()
        self.embedding_service = embedding_service or EmbeddingService.get_instance()
        self.use_bm25_reranking = use_bm25_reranking
        self._corpus_cache: "OrderedDict[tuple, Dict[str, Any]]" = OrderedDict()
        self._corpus_lock = threading.Lock()
        
        if use_bm25_reranking:
            self.bm25_reranker = BM25Reranker(
                vector_weight=vector_weight,
                bm25_weight=bm25_weight
            )
            logger.info(f"HybridRetriever initialized (vector + BM25 re-ranking)")
        else:
            self.bm25_reranker = None
            logger.info("HybridRetriever initialized (vector-only mode)")
    
    def search(
        self,
        query: str,
        context: Optional[RetrievalContext] = None,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        session_id: str = None  # NEW: For temp collection searching
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant document chunks.
        
        Args:
            query: Search query
            context: Optional RetrievalContext for scoped search
            top_k: Number of results to return
            filters: Optional direct filters (overrides context)
            
        Returns:
            List of search results sorted by hybrid score
        """
        # Determine filters from context or direct param
        if context:
            filters = context.get_filters()
            top_k = context.top_k
            logger.info(f"📋 Search with context: {context}")
        
        if filters:
            logger.info(f"🔍 Scoped search with filters: {filters}")
        else:
            logger.info("🔍 Global search (no filters)")
        
        # Generate query embedding
        query_embedding = self.embedding_service.encode_query(query)
        
        if not query_embedding:
            logger.error("Failed to generate query embedding")
            return []
        
        # Fetch more results for re-ranking (2x top_k)
        fetch_k = top_k * 2 if self.use_bm25_reranking else top_k
        
        # Vector search (includes temp collection if session_id provided)
        results = self.qdrant.search_with_temp(
            query_vector=query_embedding,
            session_id=session_id,
            top_k=fetch_k,
            filters=filters
        )
        
        if not results:
            return []
        
        # Apply BM25 re-ranking if enabled
        if self.use_bm25_reranking and self.bm25_reranker:
            logger.info(f"🔄 Applying BM25 re-ranking to {len(results)} results...")
            results = self.bm25_reranker.rerank(query, results, top_k=top_k)
        else:
            # Just use vector scores
            for r in results:
                r["hybrid_score"] = r.get("normalized_score", r.get("score", 0.0))
            results = results[:top_k]
        
        logger.info(f"✅ Retrieved {len(results)} chunks (top_k={top_k})")
        return results
    
    # ------------------------------------------------------------------
    # True hybrid search
    # ------------------------------------------------------------------
    def _get_corpus(self, doc_ids: List[str]) -> Optional[Dict[str, Any]]:
        """All chunks of the active document(s) + a BM25 index over them (cached)."""
        key = tuple(sorted(str(d) for d in doc_ids))
        with self._corpus_lock:
            hit = self._corpus_cache.get(key)
            if hit is not None:
                self._corpus_cache.move_to_end(key)
                return hit
        chunks: List[Dict[str, Any]] = []
        for d in key:
            for c in self.qdrant.get_chunks_by_doc_id(d, limit=5000):
                if c.get("text"):
                    c = dict(c)
                    c["document_id"] = d
                    chunks.append(c)
        if not chunks:
            return None  # not indexed yet - don't cache an empty result
        corpus = {"chunks": chunks, "bm25": _BM25([analyze_tokens(c["text"]) for c in chunks])}
        with self._corpus_lock:
            self._corpus_cache[key] = corpus
            while len(self._corpus_cache) > 16:
                self._corpus_cache.popitem(last=False)
        logger.info(f"📚 Built BM25 index over {len(chunks)} chunks for doc(s) {list(key)}")
        return corpus

    def search_hybrid(
        self,
        queries: List[str],
        keywords: Optional[List[str]] = None,
        context: Optional[RetrievalContext] = None,
        session_id: str = None,
        top_k: int = 30,
        page: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Meaning + words, fused:
          * vector search for EVERY query variant (original, standalone, paraphrases)
          * BM25 over the entire document using the query words + expansion keywords
          * Reciprocal-rank fusion of all those rankings
          * optional page boost when the user names a page
        Returns chunks with 'hybrid_score' in 0..1 (1 = best).
        """
        queries = [q for q in dict.fromkeys(q.strip() for q in (queries or []) if q and q.strip())]
        if not queries:
            return []
        filters = context.get_filters() if context else None
        ranked_lists: List[tuple] = []   # (weight, [chunks best-first])
        list_labels: List[str] = []      # parallel to ranked_lists: vector0 / vector / own / expanded

        for qi, q in enumerate(queries):
            emb = self.embedding_service.encode_query(q)
            if not emb:
                continue
            hits = self.qdrant.search_with_temp(
                query_vector=emb, session_id=session_id, top_k=40, filters=filters
            )
            ranked_lists.append((1.2 if qi == 0 else (1.0 if qi == 1 else 0.7),
                                 [_normalize_hit(h) for h in hits]))
            list_labels.append("vector0" if qi == 0 else "vector")

        corpus = None
        if context and context.active_doc_ids and len(context.active_doc_ids) <= 8:
            corpus = self._get_corpus(context.active_doc_ids)

        if corpus:
            def _bm25_ranking(weights: Dict[str, float]) -> List[Dict[str, Any]]:
                scores = corpus["bm25"].scores(weights)
                order = [i for i in sorted(range(len(scores)), key=lambda i: -scores[i])[:40]
                         if scores[i] > 0]
                return [dict(corpus["chunks"][i], score=0.0) for i in order]

            # Vote 1: the user's OWN words/phrases (exact wording is the strongest signal)
            own = {t: 1.0 for t in analyze_tokens(queries[0])}
            ranked = _bm25_ranking(own)
            if ranked:
                ranked_lists.append((1.6, ranked))
                list_labels.append("own")
            # Vote 2: rewritten question + paraphrases + synonyms. Lower weight so
            # expansion terms (e.g. "risks") can't drown out the real match.
            expanded: Dict[str, float] = {}
            for q in queries[1:]:
                for t in analyze_tokens(q):
                    expanded[t] = max(expanded.get(t, 0.0), 0.7)
            for kw in (keywords or []):
                for t in analyze_tokens(kw):
                    expanded[t] = max(expanded.get(t, 0.0), 0.4)
            ranked = _bm25_ranking(expanded) if expanded else []
            if ranked:
                ranked_lists.append((0.8, ranked))
                list_labels.append("expanded")

        # Reciprocal-rank fusion
        fused: Dict[Any, Dict[str, Any]] = {}
        for weight, hits in ranked_lists:
            for rank, h in enumerate(hits):
                entry = fused.setdefault(_chunk_key(h), {"chunk": h, "rrf": 0.0})
                entry["rrf"] += weight / (60 + rank + 1)
                if not entry["chunk"].get("text") and h.get("text"):
                    entry["chunk"] = h
        if not fused:
            return []
        ordered = sorted(fused.values(), key=lambda e: -e["rrf"])
        best = ordered[0]["rrf"] or 1.0

        # Guaranteed candidates: whatever the fusion says, the strongest hit of EACH signal
        # (user's own words, expansion terms, the original question's vector search) stays in
        # the pool. A noisy vector search can then never bury an exact match, and the LLM
        # re-ranker makes the final meaning-based call.
        guaranteed = set()
        quota = {"own": 6, "expanded": 3}
        for label, (weight, hits) in zip(list_labels, ranked_lists):
            n = quota.get(label, 4 if label == "vector0" else 0)
            for h in hits[:n]:
                guaranteed.add(_chunk_key(h))
        pool = [e for e in ordered if _chunk_key(e["chunk"]) in guaranteed]
        pool_keys = {_chunk_key(e["chunk"]) for e in pool}
        for e in ordered:
            if len(pool) >= top_k:
                break
            if _chunk_key(e["chunk"]) not in pool_keys:
                pool.append(e)
                pool_keys.add(_chunk_key(e["chunk"]))
        pool.sort(key=lambda e: -e["rrf"])

        results = []
        for e in pool:
            c = dict(e["chunk"])
            c["hybrid_score"] = e["rrf"] / best
            results.append(c)

        # User asked about a specific page -> make sure that page's chunks are in front
        if page and corpus:
            on_page = [dict(c, score=0.0, hybrid_score=1.0) for c in corpus["chunks"]
                       if str(c.get("page_number")) == str(page)]
            if on_page:
                seen = {_chunk_key(c) for c in on_page}
                results = on_page + [r for r in results if _chunk_key(r) not in seen]

        logger.info(f"🔎 Hybrid search: {len(queries)} query variant(s), "
                    f"{len(results)} fused candidates (corpus={'yes' if corpus else 'no'})")
        return results[:max(top_k, len(results) if page else 0)]

    def search_with_context(
        self,
        query: str,
        context: RetrievalContext,
        session_id: str = None  # NEW: For temp collection searching
    ) -> List[Dict[str, Any]]:
        """
        Search with explicit RetrievalContext.
        
        This is the preferred method that enforces context-based scoping.
        
        Args:
            query: Search query
            context: RetrievalContext defining scope
            
        Returns:
            List of search results
        """
        return self.search(query=query, context=context, session_id=session_id)


# Singleton instance
_retriever_instance: Optional[HybridRetriever] = None


def get_retriever() -> HybridRetriever:
    """Get singleton retriever instance."""
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = HybridRetriever()
    return _retriever_instance
