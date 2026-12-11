"""
app/services/search/identifier_extractor.py

Identifier extraction and routing module for regulatory search.

This module provides:
1. SAT appeal number extraction with flexible spacing support
2. SEBI circular number extraction
3. NSE/BSE identifier extraction
4. Query intent routing based on detected identifiers

Usage:
    from services.search.identifier_extractor import IdentifierExtractor
    
    extractor = IdentifierExtractor()
    result = extractor.extract("Find SEBI - 0021/2026")
    # result.identifier_type == "SAT_APPEAL"
    # result.normalized_identifier == "SEBI-0021/2026"
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from config.settings import settings


# ============================================================================
# SAT Appeal Number Patterns
# ============================================================================

# Pattern: SEBI - 0021/2026 with flexible spacing around '-' and '/'
SAT_APPEAL_PATTERN = re.compile(
    r"\bSEBI\s*-\s*\d{1,6}\s*/\s*\d{4}\b",
    re.IGNORECASE,
)

# Pattern: AL/12345/2026 or APPEAL/12345/2026 format
SAT_APPEAL_AL_PATTERN = re.compile(
    r"\b(?:AL|APPEAL)\s*/\s*\d{1,6}\s*/\s*\d{4}\b",
    re.IGNORECASE,
)


# ============================================================================
# SEBI Circular Number Patterns
# ============================================================================

# SEBI department codes
_SEBI_DEPT_CODES = (
    r"(?:MRD|CFD|CFID|CDMRD|IMD|AFD|DDHS|DEPA|EAD|QJC|MIRSD|LAD|EFD|PSD|SSLD|RRD|"
    r"OIAE|GSD|ITD|IVD|ISD|OCH|VD|HRD|IID|PACL|NISM|OIA|FPIC|FITTC|FII|SMD|SMDRP|"
    r"DNPD|DMS|DSA|DOP|DP|SE|SU|PMD|DIL|MFD|RPM|DF1|DF2|CUST|IESD|MAPIN|SBD|RTA|RTAMB|DRA|DRMP|DMP)"
)

# SEBI circular format: SEBI/HO/DEPT/.../CIR/2023/12
SEBI_CIRCULAR_HO_PATTERN = re.compile(
    rf"(?i)\bSEBI\s*/\s*HO\s*/\s*{_SEBI_DEPT_CODES}\s*[/\-_]\s*[A-Za-z0-9/&\-_().\s]+[0-9]+[A-Za-z0-9/&\-_().]*",
)

# SEBI circular format: HO/47/17/12(55)2026-MRD/POD4/I/27007/2026
SEBI_CIRCULAR_INSPECTION_PATTERN = re.compile(
    r"\b(?:SEBI\s*/\s*)?HO\s*/\s*\d+\s*/\s*\d+\s*/\s*\d+(?:\(\d+\))?\d{4}"
    r"\s*[-_]\s*[A-Z][A-Z0-9]*\s*[-_/]\s*POD\d*\s*/\s*I\s*/\s*\d+\s*/\s*\d{4}\b",
    re.IGNORECASE,
)


# ============================================================================
# NSE/BSE Identifier Patterns
# ============================================================================

NSE_CIRCULAR_ISSUERS = ("NSE", "NCL", "NAL")

# Qualified identifiers include hyphenated departments and legacy codes
# such as NSE/CML53639/53639 in the published archive.
NSE_CIRCULAR_PATTERN = re.compile(
    rf"(?i)\b(?P<issuer>{'|'.join(NSE_CIRCULAR_ISSUERS)})\s*/\s*"
    r"(?P<department>[A-Z][A-Z0-9]*(?:\s*-\s*[A-Z][A-Z0-9]*)*)\s*/\s*"
    r"(?P<number>[0-9]+(?:\s*/\s*[0-9]+)*)(?!\w|\s*/\s*[0-9])",
)
NSE_CIRCULAR_COMPACT_PATTERN = re.compile(
    r"(?i)(?<![\w/])(?P<department>[A-Z]{2,}(?:-[A-Z]+)*)"
    r"(?P<separator>\s*[/ -]?\s*)"
    r"(?P<number>(?:[0-9]{4,}\s*/\s*[0-9]+|[0-9]{5,})(?:\s*/\s*[0-9]+)*)(?!\w|\s*/\s*[0-9])",
)


def parse_nse_circular_no(value: str) -> tuple[str | None, str, str] | None:
    """Parse the whole field using the same patterns as the query router."""
    normalized = re.sub(r"\s+", "", value).upper()
    match = NSE_CIRCULAR_PATTERN.fullmatch(normalized)
    if match:
        return match["issuer"], match["department"], match["number"]
    match = NSE_CIRCULAR_COMPACT_PATTERN.fullmatch(normalized)
    if match:
        return None, match["department"], match["number"]
    return None


# BSE circular format: BSE/CIR/2024/12
BSE_CIRCULAR_PATTERN = re.compile(
    r"(?i)\bBSE\s*/\s*CIR\s*/\s*\d{4}\s*/\s*\d+",
)

# BSE date-based circular format: YYYYMMDD-1 (e.g., 20260316-1)
BSE_DATE_BASED_CIRCULAR_PATTERN = re.compile(
    r"\b\d{8}-\d{1,4}\b",
)


# ============================================================================
# Data Models
# ============================================================================

@dataclass
class ExtractedIdentifier:
    """Represents an identifier extracted from a query."""
    identifier_type: str  # "SAT_APPEAL", "SEBI_CIRCULAR", "NSE_CIRCULAR", "BSE_CIRCULAR"
    raw_identifier: str   # Original text as found in query
    normalized_identifier: str  # Normalized form for exact matching
    source_index: str     # Elasticsearch index to query
    identifier_field: str  # Field name in Elasticsearch (e.g., "circular_no")
    confidence: float = 1.0  # Confidence score (0.0 - 1.0)


@dataclass
class QueryIntent:
    """Represents the routing decision for a query."""
    intent_type: str  # "EXACT_LOOKUP", "HYBRID_SEARCH"
    extracted_identifier: Optional[ExtractedIdentifier] = None
    fallback_to_hybrid: bool = False  # If True, skip exact lookup and go straight to hybrid


# ============================================================================
# Identifier Extractor
# ============================================================================

class IdentifierExtractor:
    """
    Extracts regulatory identifiers from queries and determines routing intent.
    
    Supports:
    - SAT appeal numbers: SEBI - 0021/2026, AL/12345/2026
    - SEBI circular numbers: SEBI/HO/MRD/.../CIR/2023/12
    - NSE circular numbers: NSE/CML/2024/12, NSE/INVG/27220, INVG27220
    - BSE circular numbers: BSE/CIR/2024/12, YYYYMMDD-1
    """
    
    def __init__(self):
        self._logger = None
        try:
            from utils.logger import get_logger
            self._logger = get_logger(__name__)
        except ImportError:
            pass
    
    def _log(self, level: str, message: str, **kwargs):
        """Log a message with optional context."""
        if self._logger:
            log_method = getattr(self._logger, level, self._logger.info)
            log_method(message, extra=kwargs)
    
    def extract(self, query: str) -> QueryIntent:
        """
        Extract identifier from query and determine routing intent.
        
        Parameters
        ----------
        query : str
            Raw user query
            
        Returns
        -------
        QueryIntent
            Routing decision with extracted identifier if found
        """
        self._log("info", "Extracting identifier from query", query=query)
        
        # Try SAT appeal numbers first (most specific pattern)
        sat_result = self._extract_sat_appeal(query)
        if sat_result:
            self._log("info", "Detected SAT appeal number", identifier=sat_result.raw_identifier)
            return QueryIntent(
                intent_type="EXACT_LOOKUP",
                extracted_identifier=sat_result,
                fallback_to_hybrid=False,
            )
        
        # Try SEBI circular numbers
        sebi_result = self._extract_sebi_circular(query)
        if sebi_result:
            self._log("info", "Detected SEBI circular number", identifier=sebi_result.raw_identifier)
            return QueryIntent(
                intent_type="EXACT_LOOKUP",
                extracted_identifier=sebi_result,
                fallback_to_hybrid=False,
            )
        
        # Try BSE identifiers (standard format first)
        bse_result = self._extract_bse_identifier(query)
        if bse_result:
            self._log("info", "Detected BSE identifier", identifier=bse_result.raw_identifier)
            return QueryIntent(
                intent_type="EXACT_LOOKUP",
                extracted_identifier=bse_result,
                fallback_to_hybrid=False,
            )
        
        # Try NSE identifiers
        nse_result = self._extract_nse_identifier(query)
        if nse_result:
            self._log("info", "Detected NSE identifier", identifier=nse_result.raw_identifier)
            return QueryIntent(
                intent_type="EXACT_LOOKUP",
                extracted_identifier=nse_result,
                fallback_to_hybrid=False,
            )
        
        # Try BSE date-based circular numbers (YYYYMMDD-1 format)
        bse_date_result = self._extract_bse_date_based_identifier(query)
        if bse_date_result:
            self._log("info", "Detected BSE date-based circular number", identifier=bse_date_result.raw_identifier)
            return QueryIntent(
                intent_type="EXACT_LOOKUP",
                extracted_identifier=bse_date_result,
                fallback_to_hybrid=False,
            )
        
        # No identifier detected - use hybrid search
        self._log("info", "No identifier detected, using hybrid search")
        return QueryIntent(
            intent_type="HYBRID_SEARCH",
            extracted_identifier=None,
            fallback_to_hybrid=False,
        )
    
    def _extract_sat_appeal(self, query: str) -> Optional[ExtractedIdentifier]:
        """Extract SAT appeal number in SEBI - XXXX/XXXX format."""
        # Try SEBI - XXXX/XXXX format first
        match = SAT_APPEAL_PATTERN.search(query)
        if match:
            raw = match.group(0)
            normalized = self._normalize_sat_appeal(raw)
            return ExtractedIdentifier(
                identifier_type="SAT_APPEAL",
                raw_identifier=raw,
                normalized_identifier=normalized,
                source_index=settings.elasticsearch_index_sat,
                identifier_field="circular_no",
            )
        
        # Try AL/XXXX/XXXX format
        match = SAT_APPEAL_AL_PATTERN.search(query)
        if match:
            raw = match.group(0)
            normalized = self._normalize_sat_appeal_al(raw)
            return ExtractedIdentifier(
                identifier_type="SAT_APPEAL",
                raw_identifier=raw,
                normalized_identifier=normalized,
                source_index=settings.elasticsearch_index_sat,
                identifier_field="circular_no",
            )
        
        return None
    
    def _extract_sebi_circular(self, query: str) -> Optional[ExtractedIdentifier]:
        """Extract SEBI circular number."""
        # Try SEBI/HO/DEPT/.../CIR format
        match = SEBI_CIRCULAR_HO_PATTERN.search(query)
        if match:
            raw = match.group(0)
            normalized = self._normalize_circular(raw)
            return ExtractedIdentifier(
                identifier_type="SEBI_CIRCULAR",
                raw_identifier=raw,
                normalized_identifier=normalized,
                source_index=settings.elasticsearch_index_sebi,
                identifier_field="circular_no",
            )
        
        # Try HO/.../I/... format (inspection-style circulars)
        match = SEBI_CIRCULAR_INSPECTION_PATTERN.search(query)
        if match:
            raw = match.group(0)
            normalized = self._normalize_circular(raw)
            return ExtractedIdentifier(
                identifier_type="SEBI_CIRCULAR",
                raw_identifier=raw,
                normalized_identifier=normalized,
                source_index=settings.elasticsearch_index_sebi,
                identifier_field="circular_no",
            )
        
        return None
    
    def _extract_nse_identifier(self, query: str) -> Optional[ExtractedIdentifier]:
        """Extract NSE circular identifier."""
        match = NSE_CIRCULAR_PATTERN.search(query)
        if not match:
            match = NSE_CIRCULAR_COMPACT_PATTERN.fullmatch(query.strip())
        if not match:
            # Avoid treating prose such as "in 202601" as an identifier.
            match = next(
                (candidate for candidate in NSE_CIRCULAR_COMPACT_PATTERN.finditer(query)
                 if not candidate["separator"].isspace()
                 or candidate["department"].upper() in {"CML", "CIR"}),
                None,
            )
        if not match:
            return None

        raw = match.group(0)
        return ExtractedIdentifier(
            identifier_type="NSE_CIRCULAR",
            raw_identifier=raw,
            normalized_identifier=self._normalize_circular(raw),
            source_index=settings.elasticsearch_index_nse,
            identifier_field="circular_no",
        )

    def _extract_bse_identifier(self, query: str) -> Optional[ExtractedIdentifier]:
        """Extract BSE circular identifier."""
        match = BSE_CIRCULAR_PATTERN.search(query)
        if match:
            raw = match.group(0)
            normalized = self._normalize_circular(raw)
            return ExtractedIdentifier(
                identifier_type="BSE_CIRCULAR",
                raw_identifier=raw,
                normalized_identifier=normalized,
                source_index="bse_circulars",
                identifier_field="circular_no",
            )
        
        return None
    
    def _extract_bse_date_based_identifier(self, query: str) -> Optional[ExtractedIdentifier]:
        """Extract BSE date-based circular identifier (YYYYMMDD-1 format)."""
        match = BSE_DATE_BASED_CIRCULAR_PATTERN.search(query)
        if match:
            raw = match.group(0)
            normalized = self._normalize_bse_date_based(raw)
            return ExtractedIdentifier(
                identifier_type="BSE_DATE_BASED_CIRCULAR",
                raw_identifier=raw,
                normalized_identifier=normalized,
                source_index="bse_circulars",
                identifier_field="circular_no",
            )
        
        return None
    
    def _normalize_sat_appeal(self, identifier: str) -> str:
        """
        Normalize SAT appeal number for exact matching.
        
        Removes all whitespace and converts to uppercase.
        E.g., "SEBI - 0021 / 2026" -> "SEBI-0021/2026"
        """
        return re.sub(r"\s+", "", identifier).upper()
    
    def _normalize_sat_appeal_al(self, identifier: str) -> str:
        """
        Normalize AL/XXXX/XXXX format for exact matching.
        
        E.g., "AL / 12345 / 2026" -> "AL/12345/2026"
        """
        return re.sub(r"\s+", "", identifier).upper()
    
    def _normalize_circular(self, identifier: str) -> str:
        """
        Normalize circular number for exact matching.
        
        Removes all whitespace and converts to uppercase.
        """
        return re.sub(r"\s+", "", identifier).upper()
    
    def _normalize_bse_date_based(self, identifier: str) -> str:
        """
        Normalize BSE date-based circular number for exact matching.
        
        Removes all whitespace and converts to uppercase.
        E.g., "20260316-1" -> "20260316-1"
        """
        return re.sub(r"\s+", "", identifier).upper()
    
    def get_normalized_identifier(self, identifier: str, identifier_type: str) -> str:
        """
        Get normalized form of an identifier.
        
        Parameters
        ----------
        identifier : str
            Raw identifier
        identifier_type : str
            Type of identifier ("SAT_APPEAL", "SEBI_CIRCULAR", etc.)
            
        Returns
        -------
        str
            Normalized identifier
        """
        if identifier_type == "SAT_APPEAL":
            return self._normalize_sat_appeal(identifier)
        elif identifier_type in ("SEBI_CIRCULAR", "NSE_CIRCULAR", "BSE_CIRCULAR", "BSE_DATE_BASED_CIRCULAR"):
            return self._normalize_circular(identifier)
        else:
            return re.sub(r"\s+", "", identifier).upper()


# ============================================================================
# Module-level convenience functions
# ============================================================================

def extract_identifier(query: str) -> QueryIntent:
    """
    Convenience function to extract identifier from query.
    
    Parameters
    ----------
    query : str
        Raw user query
        
    Returns
    -------
    QueryIntent
        Routing decision with extracted identifier if found
    """
    extractor = IdentifierExtractor()
    return extractor.extract(query)


def normalize_identifier(identifier: str, identifier_type: str) -> str:
    """
    Convenience function to normalize an identifier.
    
    Parameters
    ----------
    identifier : str
        Raw identifier
    identifier_type : str
        Type of identifier
        
    Returns
    -------
    str
        Normalized identifier
    """
    extractor = IdentifierExtractor()
    return extractor.get_normalized_identifier(identifier, identifier_type)
