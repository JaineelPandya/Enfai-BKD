"""
app/services/search/reranking_pipeline.py

Advanced Reranking Pipeline for enhanced semantic search.

This module provides:
1. Cross-encoder reranking with regulatory-specific models
2. Learning-to-rank (LTR) with multiple features
3. Ensemble reranking (combine multiple rerankers)
4. Field-specific weighting for better precision
"""

import time
import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field

from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class RerankResult:
    """Result of reranking."""
    key: str
    title: str
    url: str
    summary: str
    circular_summary: str
    case_summary: str
    department: str
    publish_date: str
    published_date: str
    issued_date: str
    authority: str
    case_id: str
    status: str
    score: float
    keyword_score: float = 0.0
    semantic_score: float = 0.0
    circular_score: float = 0.0
    cross_encoder_score: float = 0.0
    ltr_score: float = 0.0
    field_weighted_score: float = 0.0
    final_score: float = 0.0
    features: Dict[str, float] = field(default_factory=dict)


class CrossEncoderReranker:
    """
    Cross-encoder reranker with regulatory-specific models.
    
    Uses cross-encoder models to score query-document pairs for
    more accurate ranking than simple vector similarity.
    """
    
    def __init__(self):
        """Initialize the cross-encoder reranker."""
        self.reranker = None
        self.model_name = settings.reranker_model_name
        self._load_model()
    
    def _load_model(self):
        """Load the cross-encoder model."""
        try:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(self.model_name)
            logger.info(f"CrossEncoder loaded: {self.model_name}")
        except Exception as e:
            logger.warning(f"Failed to load CrossEncoder: {e}")
            self.reranker = None
    
    def rerank(self, query: str, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank documents using cross-encoder.
        
        Args:
            query: User query
            documents: List of document dictionaries
            
        Returns:
            Reranked list of documents with cross-encoder scores
        """
        if not self.reranker or not documents:
            return documents
        
        try:
            # Prepare query-document pairs
            pairs = []
            for doc in documents:
                text = f"{doc.get('title', '')} [SEP] {doc.get('summary', '')}"
                pairs.append((query, text))
            
            # Get scores
            scores = self.reranker.predict(pairs)
            
            # Update documents with scores
            for i, doc in enumerate(documents):
                doc['cross_encoder_score'] = float(scores[i])
            
            # Sort by cross-encoder score
            documents.sort(key=lambda x: x.get('cross_encoder_score', 0), reverse=True)
            
            logger.info(f"Cross-encoder reranking complete: {len(documents)} documents")
            
        except Exception as e:
            logger.warning(f"Cross-encoder reranking failed: {e}")
        
        return documents


class LearningToRankReranker:
    """
    Learning-to-Rank (LTR) reranker with multiple features.
    
    Features:
    - Keyword match score
    - Semantic similarity score
    - Circular number match score
    - Authority match score
    - Date proximity score
    - Department relevance score
    """
    
    def __init__(self):
        """Initialize the LTR reranker."""
        # Feature weights (can be tuned based on feedback)
        self.feature_weights = {
            'keyword_score': 0.2,
            'semantic_score': 0.3,
            'circular_score': 0.2,
            'authority_score': 0.1,
            'date_score': 0.1,
            'department_score': 0.1,
        }
        
        logger.info("LearningToRankReranker initialized")
    
    def _calculate_circular_score(self, query: str, doc: Dict[str, Any]) -> float:
        """Calculate circular number match score."""
        circular_no = doc.get('circular_no', '')
        if not circular_no:
            return 0.0
        
        # Normalize circular number
        circular_no_norm = circular_no.lower().replace(' ', '').replace('-', '').replace('/', '')
        
        # Check if query contains circular number
        query_lower = query.lower()
        if circular_no_norm in query_lower:
            return 1.0
        if any(word in query_lower for word in circular_no_norm.split()):
            return 0.7
        if any(word in query_lower for word in circular_no_norm[:10].split()):
            return 0.5
        
        return 0.0
    
    def _calculate_authority_score(self, query: str, doc: Dict[str, Any]) -> float:
        """Calculate authority match score."""
        authority = doc.get('authority', '').lower()
        query_lower = query.lower()
        
        if authority in query_lower:
            return 1.0
        if query_lower in authority:
            return 0.8
        
        return 0.5
    
    def _calculate_date_score(self, doc: Dict[str, Any]) -> float:
        """Calculate date proximity score (recent documents get higher scores)."""
        published_date = doc.get('published_date', '')
        if not published_date:
            return 0.5  # Neutral score for unknown dates
        
        try:
            from datetime import datetime
            # Parse date
            if len(published_date) == 8 and published_date.isdigit():
                doc_date = datetime.strptime(published_date, "%Y%m%d")
            else:
                doc_date = datetime.strptime(published_date[:10], "%Y-%m-%d")
            
            # Calculate days since publication
            now = datetime.now()
            days_since = (now - doc_date).days
            
            # Score decreases with age (exponential decay)
            # Recent documents (within 30 days) get high scores
            score = 1.0 / (1 + days_since / 365)
            return min(1.0, max(0.0, score))
            
        except Exception:
            return 0.5
    
    def _calculate_department_score(self, query: str, doc: Dict[str, Any]) -> float:
        """Calculate department relevance score."""
        department = doc.get('department', '').lower()
        query_lower = query.lower()
        
        # Check for department keywords in query
        department_keywords = [
            'mr', 'market regulation', 'market regulation department',
            'cf', 'corporate finance', 'corporate finance department',
            'cfd', 'corporate finance department',
            'it', 'investor protection', 'investor protection department',
            'ip', 'investor protection', 'investor protection department',
            'ps', 'public surveillance', 'public surveillance department',
            'sd', 'securities regulation', 'securities regulation department',
            'ss', 'securities surveillance', 'securities surveillance department',
            'rd', 'research department', 'research department',
            'itd', 'investor protection department',
        ]
        
        for keyword in department_keywords:
            if keyword in department and keyword in query_lower:
                return 1.0
        
        return 0.5
    
    def rerank(self, query: str, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank documents using LTR features.
        
        Args:
            query: User query
            documents: List of document dictionaries
            
        Returns:
            Reranked list of documents with LTR scores
        """
        if not documents:
            return documents
        
        try:
            for doc in documents:
                # Calculate features
                features = {
                    'keyword_score': doc.get('keyword_score', 0),
                    'semantic_score': doc.get('semantic_score', 0),
                    'circular_score': self._calculate_circular_score(query, doc),
                    'authority_score': self._calculate_authority_score(query, doc),
                    'date_score': self._calculate_date_score(doc),
                    'department_score': self._calculate_department_score(query, doc),
                }
                
                # Calculate weighted LTR score
                ltr_score = sum(
                    features[key] * self.feature_weights.get(key, 0)
                    for key in features
                )
                
                doc['ltr_score'] = ltr_score
                doc['ltr_features'] = features
            
            # Sort by LTR score
            documents.sort(key=lambda x: x.get('ltr_score', 0), reverse=True)
            
            logger.info(f"LTR reranking complete: {len(documents)} documents")
            
        except Exception as e:
            logger.warning(f"LTR reranking failed: {e}")
        
        return documents


class FieldWeightedReranker:
    """
    Field-weighted reranker for better precision.
    
    Applies different weights to different fields:
    - circular_no: High weight (0.4)
    - title: Medium weight (0.3)
    - summary: Low weight (0.2)
    - department: Medium weight (0.1)
    """
    
    def __init__(self):
        """Initialize the field-weighted reranker."""
        self.field_weights = {
            'circular_no': 0.4,
            'title': 0.3,
            'summary': 0.2,
            'department': 0.1,
        }
        
        logger.info("FieldWeightedReranker initialized")
    
    def rerank(self, query: str, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank documents using field-weighted scoring.
        
        Args:
            query: User query
            documents: List of document dictionaries
            
        Returns:
            Reranked list of documents with field-weighted scores
        """
        if not documents:
            return documents
        
        try:
            query_lower = query.lower()
            
            for doc in documents:
                # Calculate field scores
                field_scores = {}
                
                # Circular number field
                circular_no = doc.get('circular_no', '').lower()
                if circular_no and any(word in circular_no for word in query_lower.split()):
                    field_scores['circular_no'] = 1.0
                else:
                    field_scores['circular_no'] = 0.0
                
                # Title field
                title = doc.get('title', '').lower()
                if title and any(word in title for word in query_lower.split()):
                    field_scores['title'] = 1.0
                else:
                    field_scores['title'] = 0.0
                
                # Summary field
                summary = doc.get('summary', '').lower()
                if summary and any(word in summary for word in query_lower.split()):
                    field_scores['summary'] = 1.0
                else:
                    field_scores['summary'] = 0.0
                
                # Department field
                department = doc.get('department', '').lower()
                if department and any(word in department for word in query_lower.split()):
                    field_scores['department'] = 1.0
                else:
                    field_scores['department'] = 0.0
                
                # Calculate weighted score
                field_weighted_score = sum(
                    field_scores.get(field, 0) * self.field_weights.get(field, 0)
                    for field in self.field_weights
                )
                
                doc['field_weighted_score'] = field_weighted_score
                doc['field_scores'] = field_scores
            
            # Sort by field-weighted score
            documents.sort(key=lambda x: x.get('field_weighted_score', 0), reverse=True)
            
            logger.info(f"Field-weighted reranking complete: {len(documents)} documents")
            
        except Exception as e:
            logger.warning(f"Field-weighted reranking failed: {e}")
        
        return documents


class EnsembleReranker:
    """
    Ensemble reranker combining multiple rerankers.
    
    Combines:
    - Cross-encoder reranker
    - LTR reranker
    - Field-weighted reranker
    """
    
    def __init__(self):
        """Initialize the ensemble reranker."""
        self.cross_encoder = CrossEncoderReranker()
        self.ltr = LearningToRankReranker()
        self.field_weighted = FieldWeightedReranker()
        
        # Ensemble weights
        self.weights = {
            'cross_encoder': 0.4,
            'ltr': 0.3,
            'field_weighted': 0.3,
        }
        
        logger.info("EnsembleReranker initialized")
    
    def rerank(self, query: str, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank documents using ensemble of rerankers.
        
        Args:
            query: User query
            documents: List of document dictionaries
            
        Returns:
            Reranked list of documents with ensemble scores
        """
        if not documents:
            return documents
        
        try:
            # Apply individual rerankers (but don't sort - just calculate scores)
            # Cross-encoder: calculate scores but don't sort
            if self.cross_encoder.reranker:
                pairs = []
                for doc in documents:
                    text = f"{doc.get('title', '')} [SEP] {doc.get('summary', '')}"
                    pairs.append((query, text))
                
                if pairs:
                    scores = self.cross_encoder.reranker.predict(pairs)
                    for i, doc in enumerate(documents):
                        doc['cross_encoder_score'] = float(scores[i])
            
            # LTR: calculate scores but don't sort
            for doc in documents:
                # Calculate features
                features = {
                    'keyword_score': doc.get('keyword_score', 0),
                    'semantic_score': doc.get('semantic_score', 0),
                    'circular_score': self.ltr._calculate_circular_score(query, doc),
                    'authority_score': self.ltr._calculate_authority_score(query, doc),
                    'date_score': self.ltr._calculate_date_score(doc),
                    'department_score': self.ltr._calculate_department_score(query, doc),
                }
                
                # Calculate weighted LTR score
                ltr_score = sum(
                    features[key] * self.ltr.feature_weights.get(key, 0)
                    for key in features
                )
                
                doc['ltr_score'] = ltr_score
                doc['ltr_features'] = features
            
            # Field-weighted: calculate scores but don't sort
            query_lower = query.lower()
            for doc in documents:
                # Calculate field scores
                field_scores = {}
                
                # Circular number field
                circular_no = doc.get('circular_no', '').lower()
                if circular_no and any(word in circular_no for word in query_lower.split()):
                    field_scores['circular_no'] = 1.0
                else:
                    field_scores['circular_no'] = 0.0
                
                # Title field
                title = doc.get('title', '').lower()
                if title and any(word in title for word in query_lower.split()):
                    field_scores['title'] = 1.0
                else:
                    field_scores['title'] = 0.0
                
                # Summary field
                summary = doc.get('summary', '').lower()
                if summary and any(word in summary for word in query_lower.split()):
                    field_scores['summary'] = 1.0
                else:
                    field_scores['summary'] = 0.0
                
                # Department field
                department = doc.get('department', '').lower()
                if department and any(word in department for word in query_lower.split()):
                    field_scores['department'] = 1.0
                else:
                    field_scores['department'] = 0.0
                
                # Calculate weighted score
                field_weighted_score = sum(
                    field_scores.get(field, 0) * self.field_weighted.field_weights.get(field, 0)
                    for field in self.field_weighted.field_weights
                )
                
                doc['field_weighted_score'] = field_weighted_score
                doc['field_scores'] = field_scores
            
            # Combine scores
            for doc in documents:
                cross_encoder_score = doc.get('cross_encoder_score', 0)
                ltr_score = doc.get('ltr_score', 0)
                field_weighted_score = doc.get('field_weighted_score', 0)
                
                # Normalize scores to 0-1 range
                cross_encoder_norm = min(1.0, max(0.0, cross_encoder_score))
                ltr_norm = min(1.0, max(0.0, ltr_score))
                field_weighted_norm = min(1.0, max(0.0, field_weighted_score))
                
                # Calculate ensemble score
                ensemble_score = (
                    self.weights['cross_encoder'] * cross_encoder_norm +
                    self.weights['ltr'] * ltr_norm +
                    self.weights['field_weighted'] * field_weighted_norm
                )
                
                doc['ensemble_score'] = ensemble_score
            
            logger.info(f"Ensemble reranking complete: {len(documents)} documents")
            
        except Exception as e:
            logger.warning(f"Ensemble reranking failed: {e}")
        
        return documents


class RerankingPipeline:
    """
    Main reranking pipeline.
    
    Combines:
    - Cross-encoder reranking
    - LTR reranking
    - Field-weighted reranking
    - Ensemble reranking
    """
    
    def __init__(self):
        """Initialize the reranking pipeline."""
        self.ensemble = EnsembleReranker()
        
        logger.info("RerankingPipeline initialized")
    
    def rerank(self, query: str, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank documents using the full pipeline.
        
        Args:
            query: User query
            documents: List of document dictionaries
            
        Returns:
            Reranked list of documents
        """
        if not documents:
            return documents
        
        start_time = time.time()
        
        # Apply ensemble reranking
        documents = self.ensemble.rerank(query, documents)
        
        # Calculate final scores
        for doc in documents:
            # Combine original scores with reranker scores
            original_score = doc.get('score', 0)
            keyword_score = doc.get('keyword_score', 0)
            semantic_score = doc.get('semantic_score', 0)
            ensemble_score = doc.get('ensemble_score', 0)
            
            # Normalize keyword score to 0-1 range for fair comparison
            if keyword_score > 1:
                keyword_norm = min(1.0, keyword_score / 200.0)
            else:
                keyword_norm = keyword_score
            
            # Normalize semantic score to 0-1 range
            semantic_norm = min(1.0, max(0.0, semantic_score))
            
            # Title match bonus - check if title contains the query
            title = doc.get('title', '').lower()
            query_lower = query.lower()
            title_match_bonus = 0.0
            
            # Strategy 3: Title Match Priority - EXACT MATCH gets 1.0 bonus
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
            
            # Strategy 2: Score Thresholding - If keyword_score > 100, use keyword ranking only
            # This ensures strong keyword matches dominate the ranking
            if keyword_score > 100:
                # Strong keyword match - prioritize keyword score (90% weight)
                final_score = 0.05 * original_score + 0.9 * keyword_norm + 0.05 * ensemble_score + title_match_bonus
            else:
                # Weak keyword match - use hybrid scoring
                final_score = 0.1 * original_score + 0.2 * keyword_norm + 0.6 * semantic_norm + 0.1 * ensemble_score + title_match_bonus
            
            doc['final_score'] = final_score
        
        # Sort by final score
        documents.sort(key=lambda x: x.get('final_score', 0), reverse=True)
        
        rerank_time = round(time.time() - start_time, 2)
        logger.info(f"Reranking pipeline complete: {len(documents)} documents in {rerank_time} sec")
        
        return documents


# Singleton instance
_reranking_pipeline: Optional[RerankingPipeline] = None


def get_reranking_pipeline() -> RerankingPipeline:
    """Get singleton reranking pipeline instance."""
    global _reranking_pipeline
    if _reranking_pipeline is None:
        _reranking_pipeline = RerankingPipeline()
    return _reranking_pipeline


def rerank(query: str, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convenience function to rerank documents."""
    return get_reranking_pipeline().rerank(query, documents)  
