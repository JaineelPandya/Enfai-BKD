"""
app/services/search/confidence_scoring.py

Confidence Scoring & Hallucination Prevention for enhanced semantic search.

This module provides:
1. Answer confidence scoring based on retrieval quality
2. Hallucination detection with multiple indicators
3. Source credibility assessment
4. "I don't know" response when confidence is low
"""

import re
import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class ConfidenceResult:
    """Result of confidence scoring."""
    confidence_score: float
    confidence_breakdown: Dict[str, float] = field(default_factory=dict)
    hallucination_detected: bool = False
    hallucination_indicators: List[str] = field(default_factory=list)
    source_credibility: float = 0.0
    retrieval_quality: float = 0.0
    answer_completeness: float = 0.0
    should_respond: bool = True
    response_type: str = "ANSWER"  # ANSWER, I_DONT_KNOW, LOW_CONFIDENCE


class SourceCredibilityAssessor:
    """
    Assess source credibility for retrieved documents.
    
    Factors:
    - Authority (SEBI/NSE/BSE/SAT)
    - Date (recent documents are more credible)
    - Department relevance
    - Document type (circular, order, notice)
    """
    
    def __init__(self):
        """Initialize the source credibility assessor."""
        # Authority weights
        self.authority_weights = {
            'sebi': 1.0,
            'NSE': 0.9,
            'BSE': 0.9,
            'SAT': 0.8,
            'inspection': 0.7,
        }
        
        # Department weights
        self.department_weights = {
            'mr': 0.9,  # Market Regulation
            'cf': 0.8,  # Corporate Finance
            'it': 0.8,  # Investor Protection
            'ps': 0.7,  # Public Surveillance
            'sd': 0.7,  # Securities Regulation
            'rd': 0.6,  # Research
        }
        
        logger.info("SourceCredibilityAssessor initialized")
    
    def assess(self, documents: List[Dict[str, Any]]) -> float:
        """
        Assess source credibility for a list of documents.
        
        Args:
            documents: List of document dictionaries
            
        Returns:
            Credibility score (0-1)
        """
        if not documents:
            return 0.0
        
        scores = []
        for doc in documents:
            score = self._assess_single_document(doc)
            scores.append(score)
        
        return sum(scores) / len(scores)
    
    def _assess_single_document(self, doc: Dict[str, Any]) -> float:
        """Assess credibility of a single document."""
        score = 0.0
        
        # Authority score
        authority = doc.get('authority', '').lower()
        authority_score = self.authority_weights.get(authority, 0.5)
        score += authority_score * 0.4
        
        # Date score
        published_date = doc.get('published_date', '')
        date_score = self._calculate_date_score(published_date)
        score += date_score * 0.3
        
        # Department score
        department = doc.get('department', '').lower()
        department_score = self.department_weights.get(department, 0.5)
        score += department_score * 0.3
        
        return min(1.0, score)
    
    def _calculate_date_score(self, published_date: str) -> float:
        """Calculate date proximity score."""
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


class HallucinationDetector:
    """
    Detect potential hallucinations in answers.
    
    Indicators:
    - Common hallucination phrases
    - Answer completeness
    - Source coverage
    - Answer length
    """
    
    # Common hallucination phrases
    HALLUCINATION_PHRASES = [
        "based on my knowledge",
        "I believe",
        "I think",
        "possibly",
        "likely",
        "probably",
        "may be",
        "seems like",
        "appears to be",
        "according to external sources",
        "outside information",
        "general knowledge",
        "common practice",
        "industry standard",
        "in my opinion",
        "from what I understand",
        "I recall",
        "I remember",
        "I was told",
        "I was informed",
        "I was advised",
        "I was instructed",
        "I was directed",
        "I was ordered",
        "I was commanded",
        "I was requested",
        "I was asked",
        "I was told that",
        "I was informed that",
        "I was advised that",
        "I was instructed that",
        "I was directed that",
        "I was ordered that",
        "I was commanded that",
        "I was requested that",
        "I was asked that",
    ]
    
    def __init__(self):
        """Initialize the hallucination detector."""
        self.compiled_phrases = [re.compile(p, re.IGNORECASE) for p in self.HALLUCINATION_PHRASES]
        
        logger.info("HallucinationDetector initialized")
    
    def detect(self, answer: str, documents: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
        """
        Detect potential hallucinations in an answer.
        
        Args:
            answer: Generated answer
            documents: Retrieved documents
            
        Returns:
            Tuple of (hallucination_detected, indicators)
        """
        indicators = []
        
        if not answer:
            return True, ["Empty answer"]
        
        answer_lower = answer.lower()
        
        # Check for common hallucination phrases
        for i, pattern in enumerate(self.compiled_phrases):
            if pattern.search(answer_lower):
                indicators.append(self.HALLUCINATION_PHRASES[i])
        
        # Check answer length
        word_count = len(answer.split())
        if word_count < 10:
            indicators.append(f"Very short answer ({word_count} words)")
        
        # Check if answer mentions specific details not in documents
        if documents:
            chunk_texts = " ".join([
                doc.get('summary', '') + " " + 
                doc.get('title', '') + " " + 
                doc.get('circular_no', '')
                for doc in documents
            ])
            chunk_words = set(chunk_texts.lower().split())
            answer_words = set(answer_lower.split())
            
            # If answer contains many words not in documents, it may be hallucinating
            new_words = answer_words - chunk_words
            if len(answer_words) > 0:
                new_word_ratio = len(new_words) / len(answer_words)
                if new_word_ratio > 0.6:
                    indicators.append(f"High new word ratio ({new_word_ratio:.2%})")
        
        # Check if answer is too generic
        generic_phrases = [
            "as per the regulations",
            "as per the guidelines",
            "as per the rules",
            "as per the instructions",
            "as per the directions",
            "as per the orders",
            "as per the circulars",
            "as per the notices",
            "as per the documents",
            "as per the records",
            "as per the files",
            "as per the data",
            "as per the information",
            "as per the details",
            "as per the facts",
            "as per the evidence",
            "as per the proof",
            "as per the proof",
        ]
        
        for phrase in generic_phrases:
            if phrase in answer_lower:
                indicators.append(f"Generic phrase: '{phrase}'")
                break
        
        hallucination_detected = len(indicators) > 0
        
        return hallucination_detected, indicators


class AnswerCompletenessAssessor:
    """
    Assess answer completeness.
    
    Factors:
    - Answer length
    - Key points coverage
    - Answer structure
    """
    
    def __init__(self):
        """Initialize the answer completeness assessor."""
        # Key phrases that indicate completeness
        self.completeness_indicators = [
            "firstly",
            "secondly",
            "thirdly",
            "finally",
            "in conclusion",
            "to summarize",
            "to conclude",
            "in summary",
            "in brief",
            "in short",
            "in essence",
            "in short",
            "in brief",
            "in summary",
            "to summarize",
            "to conclude",
            "in conclusion",
            "first of all",
            "next",
            "then",
            "after that",
            "finally",
            "in the end",
            "in conclusion",
            "to sum up",
            "in summary",
            "in brief",
            "in short",
            "in essence",
            "in short",
            "in brief",
            "in summary",
            "to summarize",
            "to conclude",
            "in conclusion",
        ]
        
        logger.info("AnswerCompletenessAssessor initialized")
    
    def assess(self, answer: str, documents: List[Dict[str, Any]]) -> float:
        """
        Assess answer completeness.
        
        Args:
            answer: Generated answer
            documents: Retrieved documents
            
        Returns:
            Completeness score (0-1)
        """
        if not answer:
            return 0.0
        
        score = 0.0
        
        # Length score
        word_count = len(answer.split())
        if word_count >= 50:
            score += 0.4
        elif word_count >= 30:
            score += 0.3
        elif word_count >= 10:
            score += 0.2
        elif word_count >= 5:
            score += 0.1
        
        # Structure score
        structure_score = sum(1 for indicator in self.completeness_indicators 
                             if indicator in answer.lower())
        structure_score = min(1.0, structure_score / 3) * 0.3
        score += structure_score
        
        # Coverage score
        if documents:
            chunk_texts = " ".join([
                doc.get('summary', '') + " " + 
                doc.get('title', '') + " " + 
                doc.get('circular_no', '')
                for doc in documents
            ])
            chunk_words = set(chunk_texts.lower().split())
            answer_words = set(answer.lower().split())
            
            # Calculate coverage
            if len(answer_words) > 0:
                coverage = len(answer_words & chunk_words) / len(answer_words)
                score += coverage * 0.3
        
        return min(1.0, score)


class ConfidenceScorer:
    """
    Main confidence scorer.
    
    Combines:
    - Source credibility
    - Retrieval quality
    - Answer completeness
    - Hallucination detection
    """
    
    def __init__(self):
        """Initialize the confidence scorer."""
        self.source_credibility = SourceCredibilityAssessor()
        self.hallucination_detector = HallucinationDetector()
        self.answer_completeness = AnswerCompletenessAssessor()
        
        # Weights for confidence calculation
        self.weights = {
            'retrieval_quality': 0.4,
            'source_credibility': 0.3,
            'answer_completeness': 0.2,
            'hallucination_penalty': 0.1,
        }
        
        logger.info("ConfidenceScorer initialized")
    
    def score(self, answer: str, documents: List[Dict[str, Any]]) -> ConfidenceResult:
        """
        Score answer confidence.
        
        Args:
            answer: Generated answer
            documents: Retrieved documents
            
        Returns:
            ConfidenceResult with scores and indicators
        """
        result = ConfidenceResult(confidence_score=0.0)
        
        if not documents:
            result.should_respond = False
            result.response_type = "I_DONT_KNOW"
            return result
        
        # Calculate scores
        retrieval_quality = self._calculate_retrieval_quality(documents)
        source_credibility = self.source_credibility.assess(documents)
        answer_completeness = self.answer_completeness.assess(answer, documents)
        
        # Detect hallucinations
        hallucination_detected, indicators = self.hallucination_detector.detect(answer, documents)
        
        # Calculate confidence score
        hallucination_penalty = 0.5 if hallucination_detected else 1.0
        
        confidence_score = (
            self.weights['retrieval_quality'] * retrieval_quality +
            self.weights['source_credibility'] * source_credibility +
            self.weights['answer_completeness'] * answer_completeness +
            self.weights['hallucination_penalty'] * hallucination_penalty
        )
        
        # Adjust confidence if hallucination detected
        if hallucination_detected:
            confidence_score *= 0.7
        
        result.confidence_score = round(confidence_score, 2)
        result.confidence_breakdown = {
            'retrieval_quality': round(retrieval_quality, 2),
            'source_credibility': round(source_credibility, 2),
            'answer_completeness': round(answer_completeness, 2),
            'hallucination_penalty': round(hallucination_penalty, 2),
        }
        result.hallucination_detected = hallucination_detected
        result.hallucination_indicators = indicators
        result.source_credibility = round(source_credibility, 2)
        result.retrieval_quality = round(retrieval_quality, 2)
        result.answer_completeness = round(answer_completeness, 2)
        
        # Determine if we should respond
        if confidence_score < 0.4:
            result.should_respond = False
            result.response_type = "LOW_CONFIDENCE"
        elif hallucination_detected:
            result.should_respond = False
            result.response_type = "HALLUCINATION"
        else:
            result.should_respond = True
            result.response_type = "ANSWER"
        
        logger.info(f"Confidence scoring complete: {result.confidence_score}")
        
        return result
    
    def _calculate_retrieval_quality(self, documents: List[Dict[str, Any]]) -> float:
        """Calculate retrieval quality score."""
        if not documents:
            return 0.0
        
        # Average semantic score
        semantic_scores = [doc.get('semantic_score', 0) for doc in documents]
        avg_semantic = sum(semantic_scores) / len(semantic_scores) if semantic_scores else 0
        
        # Average RRF score
        rrf_scores = [doc.get('rrf_score', 0) for doc in documents]
        avg_rrf = sum(rrf_scores) / len(rrf_scores) if rrf_scores else 0
        
        # High quality ratio
        high_quality_count = sum(1 for s in semantic_scores if s >= 0.6)
        high_quality_ratio = high_quality_count / len(semantic_scores) if semantic_scores else 0
        
        # Combine scores
        quality = (
            0.4 * avg_semantic +
            0.3 * avg_rrf +
            0.3 * high_quality_ratio
        )
        
        return min(1.0, quality)


# Singleton instance
_confidence_scorer: Optional[ConfidenceScorer] = None


def get_confidence_scorer() -> ConfidenceScorer:
    """Get singleton confidence scorer instance."""
    global _confidence_scorer
    if _confidence_scorer is None:
        _confidence_scorer = ConfidenceScorer()
    return _confidence_scorer


def score_confidence(answer: str, documents: List[Dict[str, Any]]) -> ConfidenceResult:
    """Convenience function to score answer confidence."""
    return get_confidence_scorer().score(answer, documents)