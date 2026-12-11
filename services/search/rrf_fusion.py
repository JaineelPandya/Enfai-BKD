"""
app/services/search/rrf_fusion.py

Reciprocal Rank Fusion (RRF) implementation for combining multiple ranking signals.

RRF combines rankings from different sources (vector search, BM25, circular number match)
to produce a more accurate final ranking.

Formula:
    RRF_score = sum(weight_i / (60 + rank_i + 1)) for each signal i

Where:
    - weight_i is the importance weight for signal i
    - rank_i is the position of the document in signal i's ranking
    - 60 is a constant that ensures even low-ranked documents get some score
"""

from typing import List, Dict, Any, Tuple
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


class ReciprocalRankFusion:
    """
    Reciprocal Rank Fusion for combining multiple ranking signals.
    
    This class implements RRF to combine:
    - Vector search results
    - BM25 keyword search results
    - Circular number exact match results
    - Cross-encoder re-ranking results
    """
    
    def __init__(
        self,
        vector_weight: float = 1.2,
        bm25_weight: float = 0.8,
        circular_weight: float = 1.6,
        cross_encoder_weight: float = 1.0
    ):
        """
        Initialize RRF fusion with weights for each ranking signal.
        
        Args:
            vector_weight: Weight for vector search results (default: 1.2)
            bm25_weight: Weight for BM25 keyword search (default: 0.8)
            circular_weight: Weight for circular number exact match (default: 1.6)
            cross_encoder_weight: Weight for cross-encoder re-ranking (default: 1.0)
        """
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.circular_weight = circular_weight
        self.cross_encoder_weight = cross_encoder_weight
        
        logger.info(
            f"RRFFusion initialized with weights: "
            f"vector={vector_weight}, bm25={bm25_weight}, "
            f"circular={circular_weight}, cross_encoder={cross_encoder_weight}"
        )
    
    def _chunk_key(self, chunk: Dict[str, Any]) -> str:
        """
        Generate a unique key for a chunk to identify duplicates across signals.
        
        Args:
            chunk: Document chunk with metadata
            
        Returns:
            Unique key string
        """
        # Try different key combinations based on available fields
        if chunk.get("map_id"):
            return f"map_id:{chunk['map_id']}"
        if chunk.get("document_url"):
            return f"url:{chunk['document_url']}"
        if chunk.get("ins_case_id"):
            return f"case:{chunk['ins_case_id']}"
        if chunk.get("circular_no"):
            return f"circular:{chunk['circular_no']}"
        
        # Fallback: combine title and summary
        title = chunk.get("title", "") or ""
        summary = chunk.get("summary", "") or ""
        return f"fallback:{title[:100]}_{summary[:100]}"
    
    def _normalize_hit(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize chunk format across different sources.
        
        Args:
            chunk: Document chunk with potentially different field names
            
        Returns:
            Normalized chunk dictionary
        """
        result = dict(chunk)
        
        # Normalize field names
        if "score" in chunk and "semantic_score" not in result:
            result["semantic_score"] = chunk.get("score", 0.0)
        if "score" in chunk and "keyword_score" not in result:
            result["keyword_score"] = chunk.get("score", 0.0)
            
        return result
    
    def fuse(
        self,
        vector_results: List[Dict[str, Any]] = None,
        bm25_results: List[Dict[str, Any]] = None,
        circular_results: List[Dict[str, Any]] = None,
        cross_encoder_results: List[Dict[str, Any]] = None,
        top_k: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Fuse multiple ranking signals using Reciprocal Rank Fusion.
        
        Args:
            vector_results: List of vector search results
            bm25_results: List of BM25 keyword search results
            circular_results: List of circular number exact match results
            cross_encoder_results: List of cross-encoder re-ranked results
            top_k: Number of results to return
            
        Returns:
            Fused and ranked list of results
        """
        # Default empty lists
        vector_results = vector_results or []
        bm25_results = bm25_results or []
        circular_results = circular_results or []
        cross_encoder_results = cross_encoder_results or []
        
        logger.info(
            f"RRF Fusion: vector={len(vector_results)}, bm25={len(bm25_results)}, "
            f"circular={len(circular_results)}, cross_encoder={len(cross_encoder_results)}"
        )
        
        # Normalize all results
        vector_results = [self._normalize_hit(c) for c in vector_results]
        bm25_results = [self._normalize_hit(c) for c in bm25_results]
        circular_results = [self._normalize_hit(c) for c in circular_results]
        cross_encoder_results = [self._normalize_hit(c) for c in cross_encoder_results]
        
        # RRF fusion dictionary: chunk_key -> {chunk, rrf_score}
        fused: Dict[str, Dict[str, Any]] = {}
        
        # Process vector search results
        for rank, chunk in enumerate(vector_results):
            key = self._chunk_key(chunk)
            entry = fused.setdefault(key, {"chunk": chunk, "rrf_score": 0.0})
            entry["rrf_score"] += self.vector_weight / (60 + rank + 1)
            if not entry["chunk"].get("semantic_score"):
                entry["chunk"]["semantic_score"] = chunk.get("semantic_score", 0.0)
        
        # Process BM25 results
        for rank, chunk in enumerate(bm25_results):
            key = self._chunk_key(chunk)
            entry = fused.setdefault(key, {"chunk": chunk, "rrf_score": 0.0})
            entry["rrf_score"] += self.bm25_weight / (60 + rank + 1)
            if not entry["chunk"].get("keyword_score"):
                entry["chunk"]["keyword_score"] = chunk.get("keyword_score", 0.0)
        
        # Process circular number results (highest weight)
        for rank, chunk in enumerate(circular_results):
            key = self._chunk_key(chunk)
            entry = fused.setdefault(key, {"chunk": chunk, "rrf_score": 0.0})
            entry["rrf_score"] += self.circular_weight / (60 + rank + 1)
            entry["chunk"]["circular_match"] = True
        
        # Process cross-encoder results
        for rank, chunk in enumerate(cross_encoder_results):
            key = self._chunk_key(chunk)
            entry = fused.setdefault(key, {"chunk": chunk, "rrf_score": 0.0})
            entry["rrf_score"] += self.cross_encoder_weight / (60 + rank + 1)
            if not entry["chunk"].get("rerank_score"):
                entry["chunk"]["rerank_score"] = chunk.get("rerank_score", 0.0)
        
        if not fused:
            logger.info("RRF Fusion: No results to fuse")
            return []
        
        # Sort by RRF score
        ordered = sorted(fused.values(), key=lambda e: -e["rrf_score"])
        
        # Get best score for normalization
        best_score = ordered[0]["rrf_score"] or 1.0
        
        # Normalize scores and add to results
        results = []
        for entry in ordered:
            chunk = dict(entry["chunk"])
            chunk["rrf_score"] = entry["rrf_score"] / best_score
            results.append(chunk)
        
        logger.info(f"RRF Fusion: {len(fused)} unique chunks, {len(results)} after fusion")
        
        return results[:top_k]
    
    def fuse_with_guaranteed_candidates(
        self,
        vector_results: List[Dict[str, Any]] = None,
        bm25_results: List[Dict[str, Any]] = None,
        circular_results: List[Dict[str, Any]] = None,
        cross_encoder_results: List[Dict[str, Any]] = None,
        top_k: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Fuse with guaranteed candidates from each signal.
        
        This ensures that the top chunk from each ranking signal is always
        included in the final results, preventing any signal from being buried.
        
        Args:
            vector_results: List of vector search results
            bm25_results: List of BM25 keyword search results
            circular_results: List of circular number exact match results
            cross_encoder_results: List of cross-encoder re-ranked results
            top_k: Number of results to return
            
        Returns:
            Fused and ranked list with guaranteed candidates
        """
        # Perform standard fusion
        fused = self.fuse(
            vector_results=vector_results,
            bm25_results=bm25_results,
            circular_results=circular_results,
            cross_encoder_results=cross_encoder_results,
            top_k=top_k * 2  # Get more candidates for guaranteed selection
        )
        
        if not fused:
            return []
        
        # Extract guaranteed candidates from each signal
        guaranteed = set()
        
        # Vector signal (top 4)
        if vector_results:
            for chunk in vector_results[:4]:
                guaranteed.add(self._chunk_key(chunk))
        
        # Circular signal (top 6 - highest priority)
        if circular_results:
            for chunk in circular_results[:6]:
                guaranteed.add(self._chunk_key(chunk))
        
        # BM25 signal (top 3)
        if bm25_results:
            for chunk in bm25_results[:3]:
                guaranteed.add(self._chunk_key(chunk))
        
        # Cross-encoder signal (top 4)
        if cross_encoder_results:
            for chunk in cross_encoder_results[:4]:
                guaranteed.add(self._chunk_key(chunk))
        
        # Build pool with guaranteed candidates first
        pool = [c for c in fused if self._chunk_key(c) in guaranteed]
        pool_keys = {self._chunk_key(c) for c in pool}
        
        # Add remaining candidates up to top_k
        for chunk in fused:
            if len(pool) >= top_k:
                break
            if self._chunk_key(chunk) not in pool_keys:
                pool.append(chunk)
                pool_keys.add(self._chunk_key(chunk))
        
        logger.info(
            f"RRF Fusion with guaranteed: {len(guaranteed)} guaranteed, "
            f"{len(pool)} total results"
        )
        
        return pool[:top_k]


def fuse_search_results(
    vector_results: List[Dict[str, Any]] = None,
    bm25_results: List[Dict[str, Any]] = None,
    circular_results: List[Dict[str, Any]] = None,
    cross_encoder_results: List[Dict[str, Any]] = None,
    top_k: int = 20,
    use_guaranteed: bool = True
) -> List[Dict[str, Any]]:
    """
    Convenience function to fuse search results.
    
    Args:
        vector_results: List of vector search results
        bm25_results: List of BM25 keyword search results
        circular_results: List of circular number exact match results
        cross_encoder_results: List of cross-encoder re-ranked results
        top_k: Number of results to return
        use_guaranteed: Whether to use guaranteed candidates
        
    Returns:
        Fused and ranked list of results
    """
    fuser = ReciprocalRankFusion()
    
    if use_guaranteed:
        return fuser.fuse_with_guaranteed_candidates(
            vector_results=vector_results,
            bm25_results=bm25_results,
            circular_results=circular_results,
            cross_encoder_results=cross_encoder_results,
            top_k=top_k
        )
    else:
        return fuser.fuse(
            vector_results=vector_results,
            bm25_results=bm25_results,
            circular_results=circular_results,
            cross_encoder_results=cross_encoder_results,
            top_k=top_k
        )

    def fuse_results(
        self,
        keyword_data: List[Dict[str, Any]] = None,
        semantic_data: List[Dict[str, Any]] = None,
        circular_data: List[Dict[str, Any]] = None,
        cross_encoder_data: List[Dict[str, Any]] = None,
        top_k: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Fuse search results from different sources.
        
        This is a convenience method that wraps fuse_with_guaranteed_candidates
        with named parameters for different result types.
        
        Args:
            keyword_data: Keyword search results (from Elasticsearch)
            semantic_data: Semantic search results (from Qdrant)
            circular_data: Circular number exact match results
            cross_encoder_data: Cross-encoder re-ranked results
            top_k: Number of results to return
            
        Returns:
            Fused and ranked list of results
        """
        return self.fuse_with_guaranteed_candidates(
            vector_results=semantic_data,
            bm25_results=keyword_data,
            circular_results=circular_data,
            cross_encoder_results=cross_encoder_data,
            top_k=top_k
        )