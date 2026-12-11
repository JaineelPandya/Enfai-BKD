"""
BM25 Reranker for RAG Q&A system.
Re-ranks search results using BM25 scoring.
"""
import math
import re
from collections import Counter
from typing import List, Dict, Any, Optional
from utils.logger import get_logger

logger = get_logger(__name__)


# Stopwords for BM25 processing
_STOPWORDS = set("""
a an the of to in on for and or is are was were be been being by with at from as that this these those
it its what which who whom whose when where why how do does did can could should would will shall may
might any all some other more most such than then there their they them you your we our us i me my he
she his her not no nor so if into about over under again further also very just please tell give show
list explain describe say says said
""".split())


def _stem(w: str) -> str:
    """Simple English stemmer."""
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
    """Tokenize text: lowercase, remove stopwords, stem, add bigrams."""
    raw = re.findall(r"[a-z0-9]+", (text or "").lower())
    toks = [_stem(t) for t in raw if t not in _STOPWORDS and len(t) > 1]
    if bigrams and len(toks) > 1:
        toks = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    return toks


class BM25Reranker:
    """
    BM25 reranker for hybrid search.
    
    Combines vector search results with BM25 keyword scoring.
    
    Args:
        vector_weight: Weight for vector scores (default 0.6)
        bm25_weight: Weight for BM25 scores (default 0.4)
    """
    
    def __init__(
        self,
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4
    ):
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self._corpus_cache: Dict[tuple, Dict[str, Any]] = {}
    
    def _build_bm25_index(self, docs_tokens: List[List[str]]) -> Dict[str, Any]:
        """Build BM25 index from tokenized documents."""
        n = len(docs_tokens)
        if n == 0:
            return {}
        
        k1, b = 1.5, 0.75
        dl = [len(d) for d in docs_tokens]
        avgdl = sum(dl) / n
        
        # Build inverted index
        post: Dict[str, List[tuple]] = {}
        for i, toks in enumerate(docs_tokens):
            for t, f in Counter(toks).items():
                post.setdefault(t, []).append((i, f))
        
        # Calculate IDF
        idf = {
            t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
            for t, p in post.items()
        }
        
        return {
            "n": n,
            "k1": k1,
            "b": b,
            "dl": dl,
            "avgdl": avgdl,
            "post": post,
            "idf": idf
        }
    
    def _bm25_scores(
        self,
        query_tokens: List[str],
        bm25_index: Dict[str, Any]
    ) -> List[float]:
        """Calculate BM25 scores for query against corpus."""
        if not bm25_index:
            return []
        
        n = bm25_index["n"]
        k1, b = bm25_index["k1"], bm25_index["b"]
        dl = bm25_index["dl"]
        avgdl = bm25_index["avgdl"]
        post = bm25_index["post"]
        idf = bm25_index["idf"]
        
        scores = [0.0] * n
        
        for t, freq in Counter(query_tokens).items():
            if t not in post:
                continue
            
            idf_score = idf[t]
            plist = post[t]
            
            for i, f in plist:
                denom = f + k1 * (1 - b + b * dl[i] / (avgdl or 1.0))
                scores[i] += freq * idf_score * f * (k1 + 1) / denom
        
        return scores
    
    def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Rerank results using BM25 scoring.
        
        Args:
            query: Search query
            results: Vector search results
            top_k: Number of results to return
            
        Returns:
            Reranked results with hybrid_score
        """
        if not results:
            return []
        
        # Extract text from results
        texts = [r.get("text", "") for r in results]
        if not any(texts):
            # No text to score, return original results
            for r in results:
                r["hybrid_score"] = r.get("normalized_score", r.get("score", 0.0))
            return results[:top_k]
        
        # Tokenize query and documents
        query_tokens = analyze_tokens(query)
        doc_tokens = [analyze_tokens(t) for t in texts]
        
        # Build BM25 index
        bm25_index = self._build_bm25_index(doc_tokens)
        
        # Calculate BM25 scores
        bm25_scores = self._bm25_scores(query_tokens, bm25_index)
        
        # Normalize BM25 scores
        if bm25_scores:
            max_bm25 = max(bm25_scores)
            min_bm25 = min(bm25_scores)
            if max_bm25 > min_bm25:
                bm25_scores = [(s - min_bm25) / (max_bm25 - min_bm25) for s in bm25_scores]
            else:
                bm25_scores = [1.0] * len(bm25_scores)
        
        # Combine scores
        for i, r in enumerate(results):
            vector_score = r.get("normalized_score", r.get("score", 0.0))
            bm25_score = bm25_scores[i] if i < len(bm25_scores) else 0.0
            
            # Weighted combination
            hybrid_score = (
                self.vector_weight * vector_score +
                self.bm25_weight * bm25_score
            )
            r["hybrid_score"] = hybrid_score
        
        # Sort by hybrid score and return top_k
        results.sort(key=lambda x: x.get("hybrid_score", 0), reverse=True)
        return results[:top_k]