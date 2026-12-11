"""
app/services/search/__init__.py

Search module exports for enhanced semantic search with RRF fusion.
"""

from services.search.rrf_fusion import ReciprocalRankFusion


from services.search.query_analyzer import (
    QueryAnalyzer,
    analyze_query,
    get_search_queries,
    get_query_analyzer,
)
from services.search.query_expansion import (
    QueryExpansionService,
    expand_query,
    get_query_expansion_service,
    RegulatoryThesaurus,
    EntityRecognizer,
    QueryIntentClassifier,
    QueryClassification,
    QueryExpansionResult,
)
from services.search.reranking_pipeline import (
    RerankingPipeline,
    get_reranking_pipeline,
    CrossEncoderReranker,
    LearningToRankReranker,
    FieldWeightedReranker,
    EnsembleReranker,
    RerankResult,
)
from services.search.confidence_scoring import (
    ConfidenceScorer,
    get_confidence_scorer,
    SourceCredibilityAssessor,
    HallucinationDetector,
    AnswerCompletenessAssessor,
    ConfidenceResult,
)
from services.search.enhanced_search_service import EnhancedSearchService
from services.search.search_service import SearchService
from services.search.rag_service import RAGService
from services.search.summary_service import SummaryService
from services.search.prompt_service import PromptService
from services.search.llm_service import LLMService

__all__ = [
    # RRF Fusion
    "ReciprocalRankFusion",
    # Query Analyzer
    "QueryAnalyzer",
    "analyze_query",
    "get_search_queries",
    "get_query_analyzer",
    # Query Expansion
    "QueryExpansionService",
    "expand_query",
    "get_query_expansion_service",
    "RegulatoryThesaurus",
    "EntityRecognizer",
    "QueryIntentClassifier",
    "QueryClassification",
    "QueryExpansionResult",
    # Reranking Pipeline
    "RerankingPipeline",
    "get_reranking_pipeline",
    "CrossEncoderReranker",
    "LearningToRankReranker",
    "FieldWeightedReranker",
    "EnsembleReranker",
    "RerankResult",
    # Confidence Scoring
    "ConfidenceScorer",
    "get_confidence_scorer",
    "SourceCredibilityAssessor",
    "HallucinationDetector",
    "AnswerCompletenessAssessor",
    "ConfidenceResult",
    # Search Services
    "EnhancedSearchService",
    "SearchService",
    # RAG Services
    "RAGService",
    "SummaryService",
    "PromptService",
    "LLMService",
]