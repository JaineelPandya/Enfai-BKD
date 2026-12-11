"""
app/services/search/query_analyzer.py

LLM-powered query understanding for enhanced semantic search.

This service uses LLM to:
1. Extract circular numbers from queries
2. Rewrite queries as standalone questions
3. Extract keywords and synonyms
4. Generate paraphrases for multi-vector search
"""

import re
import logging
from typing import Dict, Any, List, Optional

from config.settings import settings
from core.llm_client import HybridLLMClient

logger = logging.getLogger(__name__)


class QueryAnalyzer:
    """
    LLM-powered query analyzer for semantic search enhancement.
    
    Provides:
    - Circular number extraction
    - Query rewriting for self-contained questions
    - Keyword extraction with synonyms
    - Paraphrase generation for multi-vector search
    """
    
    def __init__(self):
        """Initialize the query analyzer with LLM client."""
        self.llm = HybridLLMClient()
        logger.info("QueryAnalyzer initialized with HybridLLMClient")
    
    def extract_circular_number(self, query: str) -> Optional[str]:
        """
        Extract circular number from query.
        
        Args:
            query: User query string
            
        Returns:
            Extracted circular number or None if not found
        """
        # SEBI circular patterns
        sebi_patterns = [
            r"(?i)\bSEBI\s*/\s*HO\s*/\s*(?:MRD|CFD|CFID|CDMRD|IMD|AFD|DDHS|DEPA|EAD|QJC|MIRSD|LAD|EFD|PSD|SSLD|RRD|OIAE|GSD|ITD|IVD|ISD|OCH|VD|HRD|IID|PACL|NISM|OIA|FPIC|FITTC|FII|SMD|SMDRP|DNPD|DMS|DSA|DOP|DP|SE|SU|PMD|DIL|MFD|RPM|DF1|DF2|CUST|IESD|MAPIN|SBD|RTA|RTAMB|DRA|DRMP|DMP)\s*[/\-_]\s*[A-Za-z0-9/&\-_().\s]+[0-9]+[A-Za-z0-9/&\-_().]*",
            r"(?i)\bHO\s*/\s*\d+\s*/\s*\d+\s*/\s*\d+(?:\(\d+\))?\d{4}[-_]\s*(?:MRD|CFD|CFID|CDMRD|IMD|AFD|DDHS|DEPA|EAD|QJC|MIRSD|LAD|EFD|PSD|SSLD|RRD|OIAE|GSD|ITD|IVD|ISD|OCH|VD|HRD|IID|PACL|NISM|OIA|FPIC|FITTC|FII|SMD|SMDRP|DNPD|DMS|DSA|DOP|DP|SE|SU|PMD|DIL|MFD|RPM|DF1|DF2|CUST|IESD|MAPIN|SBD|RTA|RTAMB|DRA|DRMP|DMP)\s*[-_]\s*POD\d?\s*/\s*I\s*/\s*\d+\s*/\s*\d+",
        ]
        
        for pattern in sebi_patterns:
            match = re.search(pattern, query)
            if match:
                return match.group(0)
        
        # NSE patterns
        nse_patterns = [
            r"(?i)\bNSE\s*/\s*CML\s*/\s*\d+",
            r"(?i)\bNCL\s*/\s*[A-Z]+\s*/\s*\d+",
        ]
        
        for pattern in nse_patterns:
            match = re.search(pattern, query)
            if match:
                return match.group(0)
        
        # BSE patterns
        bse_pattern = r"(?i)\bBSE\s*/\s*CIR\s*/\s*\d{4}\s*/\s*\d+"
        match = re.search(bse_pattern, query)
        if match:
            return match.group(0)
        
        # SAT appeal patterns
        sat_patterns = [
            r"(?i)\bSEBI\s*-\s*\d+\s*/\s*\d+",
            r"(?i)\bAL\s*/\s*\d+\s*/\s*\d+",
            r"(?i)\bAPPEAL\s*/\s*\d+\s*/\s*\d+",
        ]
        
        for pattern in sat_patterns:
            match = re.search(pattern, query)
            if match:
                return match.group(0)
        
        return None
    
    def normalize_circular_number(self, circular_no: str) -> str:
        """
        Normalize circular number for exact matching.
        
        Args:
            circular_no: Raw circular number
            
        Returns:
            Normalized circular number (uppercase, no spaces)
        """
        if not circular_no:
            return ""
        # Remove all whitespace and convert to uppercase
        return re.sub(r"\s+", "", circular_no).upper()
    
    def analyze_query(self, query: str) -> Dict[str, Any]:
        """
        Analyze query using LLM for comprehensive understanding.
        
        Args:
            query: User query string
            
        Returns:
            Dictionary with:
            - standalone: Rewritten self-contained question
            - keywords: Extracted keywords and synonyms
            - paraphrases: Alternative phrasings
            - circular_number: Extracted circular number (if any)
            - authority: Detected authority (NSE/BSE/SEBI/SAT)
        """
        result = {
            "standalone": query,
            "keywords": [],
            "paraphrases": [],
            "circular_number": None,
            "authority": None,
        }
        
        # Extract circular number first
        circular_no = self.extract_circular_number(query)
        if circular_no:
            result["circular_number"] = circular_no
            result["circular_number_normalized"] = self.normalize_circular_number(circular_no)
            logger.info(f"Extracted circular number: {circular_no}")
        
        # Detect authority
        authority = self._detect_authority(query)
        if authority:
            result["authority"] = authority
            logger.info(f"Detected authority: {authority}")
        
        # If circular number found, skip LLM analysis for efficiency
        if circular_no:
            # Generate simple paraphrase
            result["paraphrases"] = [
                f"Explain {circular_no}",
                f"What does {circular_no} say about",
            ]
            return result
        
        # Use LLM for comprehensive analysis
        try:
            prompt = self._build_analysis_prompt(query)
            response = self.llm.invoke(prompt)
            
            # Parse LLM response
            parsed = self._parse_analysis_response(response)
            result.update(parsed)
            
            logger.info(f"Query analysis complete: {result}")
            
        except Exception as e:
            logger.warning(f"Query analysis failed: {e}. Using fallback analysis.")
            # Fallback: simple keyword extraction
            result["keywords"] = self._extract_keywords_fallback(query)
            result["paraphrases"] = [query]
        
        return result
    
    def _detect_authority(self, query: str) -> Optional[str]:
        """
        Detect authority mentioned in query.
        
        Args:
            query: User query string
            
        Returns:
            Detected authority (NSE/BSE/SEBI/SAT) or None
        """
        query_lower = query.lower()
        
        if "sat" in query_lower or "sebi -" in query_lower:
            return "SAT"
        if "sebi" in query_lower:
            return "SEBI"
        if "bse" in query_lower:
            return "BSE"
        if "nse" in query_lower:
            return "NSE"
        
        return None
    
    def _extract_keywords_fallback(self, query: str) -> List[str]:
        """
        Fallback keyword extraction without LLM.
        
        Args:
            query: User query string
            
        Returns:
            List of extracted keywords
        """
        # Common domain keywords
        domain_keywords = [
            "insider trading", "front running", "misuse", "fraud",
            "manipulation", "pump and dump", "circular trading",
            "client funds", "broker", "depository", "kyc", "aml",
            "penalty", "suspension", "violation", "securities",
            "mutual fund", "derivative", "margin", "kyc",
        ]
        
        found = []
        for keyword in domain_keywords:
            if keyword in query.lower():
                found.append(keyword)
        
        return found
    
    def _build_analysis_prompt(self, query: str) -> str:
        """
        Build LLM analysis prompt.
        
        Args:
            query: User query string
            
        Returns:
            Prompt string for LLM
        """
        return f"""You are a regulatory document search assistant. Analyze the user's query and prepare it for semantic search.

User query: "{query}"

Return a JSON object with these keys:
- "standalone": Rewrite the question to be fully self-contained (resolve pronouns like 'it', 'that', 'they', 'the above' using context). Keep all key terms and numbers. If already self-contained, return unchanged.
- "keywords": 6-12 words or short phrases the answering passage likely contains. Include synonyms and related terms (e.g., 'misuse' -> 'fraud', 'embezzlement', 'misappropriation').
- "paraphrases": 2 alternative phrasings of the question, written the way a regulatory document might state it.

Do NOT answer the question. Return ONLY valid JSON.

Example output:
{{
  "standalone": "What are the rules for insider trading in India?",
  "keywords": ["insider trading", "securities", "misuse", "confidential information", "price sensitive", "unpublished price sensitive information", "upsi", "trading", "violation", "penalty"],
  "paraphrases": [
    "Explain the regulations regarding insider trading",
    "What constitutes insider trading under SEBI regulations"
  ]
}}

JSON output:"""
    
    def _parse_analysis_response(self, response: str) -> Dict[str, Any]:
        """
        Parse LLM analysis response.
        
        Args:
            response: LLM response string
            
        Returns:
            Parsed analysis dictionary
        """
        import json
        
        result = {
            "standalone": "",
            "keywords": [],
            "paraphrases": [],
        }
        
        try:
            # Try to extract JSON from response
            json_match = re.search(r"\{.*\}", response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(0))
                
                if isinstance(data.get("standalone"), str) and data["standalone"].strip():
                    result["standalone"] = data["standalone"].strip()
                
                if isinstance(data.get("keywords"), list):
                    result["keywords"] = [str(k)[:60] for k in data["keywords"] if isinstance(k, str) and k.strip()][:12]
                
                if isinstance(data.get("paraphrases"), list):
                    result["paraphrases"] = [str(p)[:300] for p in data["paraphrases"] if isinstance(p, str) and p.strip()][:2]
            
        except Exception as e:
            logger.warning(f"Failed to parse analysis response: {e}")
            result["standalone"] = ""
        
        return result
    
    def get_search_queries(self, query: str, analysis: Dict[str, Any] = None) -> List[str]:
        """
        Get list of search queries for multi-vector search.
        
        Args:
            query: Original user query
            analysis: Pre-computed analysis (optional)
            
        Returns:
            List of search queries to embed and search
        """
        if analysis is None:
            analysis = self.analyze_query(query)
        
        queries = [query]
        
        # Add standalone version if different
        if analysis.get("standalone") and analysis["standalone"].strip().lower() != query.strip().lower():
            queries.append(analysis["standalone"])
        
        # Add paraphrases
        for paraphrase in analysis.get("paraphrases", []):
            if paraphrase.strip().lower() != query.strip().lower():
                queries.append(paraphrase)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_queries = []
        for q in queries:
            q_lower = q.lower().strip()
            if q_lower not in seen:
                seen.add(q_lower)
                unique_queries.append(q)
        
        logger.info(f"Generated {len(unique_queries)} search queries: {unique_queries}")
        
        return unique_queries


# Singleton instance
_query_analyzer: Optional[QueryAnalyzer] = None


def get_query_analyzer() -> QueryAnalyzer:
    """Get singleton query analyzer instance."""
    global _query_analyzer
    if _query_analyzer is None:
        _query_analyzer = QueryAnalyzer()
    return _query_analyzer


def analyze_query(query: str) -> Dict[str, Any]:
    """Convenience function to analyze a query."""
    return get_query_analyzer().analyze_query(query)


def get_search_queries(query: str) -> List[str]:
    """Convenience function to get search queries for a user query."""
    return get_query_analyzer().get_search_queries(query)