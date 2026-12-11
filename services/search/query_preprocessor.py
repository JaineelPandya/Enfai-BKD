# app/services/search/query_preprocessor.py
"""
Pre-processes a raw user search query before sending it to Elasticsearch
and Qdrant. Steps applied in order:

1. Circular-number detection -> finds identifiers such as NSE/CML/2024/12,
   SEBI/HO/MRD/.../CIR/2023/12 or "circular no. 62345" so the search layer can
   do an EXACT lookup instead of relying on BM25 / embeddings (neither of which
   can match identifiers reliably).
2. Phrase detection -> known multi-word domain phrases ("client funds") so ES
   can boost them as a phrase.
3. Stop-word removal -> keeps only intent-bearing tokens for the keyword engine.
   Negations / relations (no, not, against, between ...) are NOT removed, because
   they change the meaning of a query.
4. Synonym expansion -> WHOLE-WORD matching only (the old substring matching made
   "nse" fire on "response" and "bse" on "absence").

Usage:
    pq = QueryPreprocessor().process("explain circular NSE/CML/2024/12")
    pq.circular_no          # "NSE/CML/2024/12"
    pq.is_circular_lookup   # True  (query is essentially just the number)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
# ---------------------------------------------------------------------------
# Stop words
# NOTE: negations and relational words (no, not, nor, against, between, before,
# after, during, until, above) were intentionally REMOVED from this list.
# ---------------------------------------------------------------------------
_STOP_WORDS: set[str] = {
    # generic
    "a", "an", "the", "and", "or", "but",
    "of", "with", "by", "from", "as", "is", "was", "are", "were",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can",
    "so", "yet", "both", "either", "neither", "each",
    "about", "into", "through", "among", "throughout", "whether",
    # domain filler
    "in", "on", "at", "to", "for", "be",
    "cases", "case", "regarding", "related", "relating", "concerning",
    "pertaining", "involving", "matter", "matters", "issue", "issues",
    "information", "details", "please", "provide", "show",
    "find", "search", "get", "fetch", "list", "give", "tell", "what",
    "which", "how", "when", "where", "who", "whose", "all", "any",
    "some", "such", "more", "most", "also", "other", "others",
}

# Words that carry no meaning once a circular number has been identified.
_LOOKUP_FILLER: set[str] = {
    "circular", "circulars", "notice", "notices", "number", "no", "num", "ref",
    "reference", "dated", "date", "me", "need", "want", "explain", "summary",
    "summarise", "summarize", "content", "text", "pdf", "document", "copy",
    "link", "download", "open", "view", "read", "latest", "details", "detail",
}

# ---------------------------------------------------------------------------
# Domain synonym map (whole-word matching). Generic expansions such as
# nse/bse/sebi/order/client/investor were removed: they add noise, not recall.
# ---------------------------------------------------------------------------
_SYNONYM_MAP: Dict[str, List[str]] = {
    # Misconduct / offence types
    "misuse": ["misappropriation", "fraud", "embezzlement", "diversion", "misutilisation"],
    "misappropriation": ["misuse", "fraud", "embezzlement", "diversion"],
    "fraud": ["misappropriation", "misuse", "cheating", "deceit", "misrepresentation"],
    "manipulation": ["front running", "pump and dump", "circular trading", "price rigging"],
    "insider trading": ["insider information", "upsi", "price sensitive information"],
    "front running": ["front-running", "pre-emptive trading"],

    # Client / investor
    "client funds": ["client money", "investor funds", "customer assets", "client securities", "client assets"],
    "client money": ["client funds", "investor money", "customer money"],

    # Entities
    "broker": ["sub-broker", "trading member", "stock broker", "intermediary"],
    "sub-broker": ["broker", "authorised person"],
    "depository": ["depository participant", "cdsl", "nsdl"],
    "registrar": ["rta", "transfer agent", "registrar and transfer agent"],

    # Regulatory actions
    "penalty": ["fine", "adjudication", "sanction", "monetary penalty"],
    "suspension": ["ban", "debarment", "prohibition", "cancellation of registration"],
    "violation": ["breach", "contravention", "non-compliance", "default"],
    "non-compliance": ["violation", "breach", "contravention", "default", "failure to comply"],

    # Financial products
    "securities": ["stocks", "shares", "equity", "bonds", "debentures"],
    "mutual fund": ["mf", "amc", "asset management company", "scheme"],
    "derivative": ["futures", "options", "f&o", "fno", "index futures"],
    "margin": ["margin trading", "margin funding", "exposure margin"],

    # Operational
    "kyc": ["know your customer", "client identification", "due diligence"],
    "aml": ["anti money laundering", "pmla", "money laundering"],
}

# Multi-word phrases detected as units (longest first so greedy match wins)
_DOMAIN_PHRASES: List[str] = sorted(
    [
        "client funds", "client money", "client securities", "client assets",
        "insider trading", "front running", "pump and dump", "circular trading",
        "price rigging", "price sensitive information", "unpublished price sensitive information",
        "mutual fund", "asset management company", "depository participant",
        "show cause notice", "adjudication order", "monetary penalty",
        "anti money laundering", "know your customer",
        "trading member", "stock broker", "sub broker", "authorised person",
        "margin trading", "margin funding", "index futures",
        "national stock exchange", "bombay stock exchange",
        "securities and exchange board",
    ],
    key=len,
    reverse=True,
)

# ---------------------------------------------------------------------------
# Circular-number patterns.
# ADJUST these to the numbering formats that really exist in your data.
# ---------------------------------------------------------------------------
# Circular numbers typically have specific patterns:
# - NSE: CML27218, CIR2024123, NSE/CML/2024/12, NCL/CMPT/52058
# - SEBI: SEBI/HO/MIRSD/.../CIR/2023/12, HO/47/14/12(1)2026-MRD-POD2/I/4229/2026
# - BSE: BSE/CIR/2024/12
# - And many other historical formats from pdf_circular_extractor.py
#
# Inspection case IDs have a different pattern:
# - They are typically standalone case references without CIR/CML in the path
# - They often contain "case" or "inspection" as separate words in the query

# SEBI department codes (from pdf_circular_extractor.py)
_DEPT_CODES = (
    r"(?:MRD|CFD|CFID|CDMRD|IMD|AFD|DDHS|DEPA|EAD|QJC|MIRSD|LAD|EFD|PSD|SSLD|RRD|"
    r"OIAE|GSD|ITD|IVD|ISD|OCH|VD|HRD|IID|PACL|NISM|OIA|FPIC|FITTC|FII|SMD|SMDRP|"
    r"DNPD|DMS|DSA|DOP|DP|SE|SU|PMD|DIL|MFD|RPM|DF1|DF2|CUST|IESD|MAPIN|SBD|RTA|RTAMB|DRA|DRMP|DMP)"
)

# Pattern 1: SEBI/HO/DEPT/.../CIR/2024/123 format
_SEBI_CIR_HO_RE = re.compile(
    rf"(?i)\b(SEBI\s*/\s*HO\s*/\s*{_DEPT_CODES}\s*[/\-_]\s*[A-Za-z0-9/&\-_().\s]+[0-9]+[A-Za-z0-9/&\-_().]*)",
)

# Pattern 2: HO/47/16/13(4)2026-MRD-POD1/I/14266/2026 format (inspection case style)
_SEBI_HO_INSPECTION_RE = re.compile(
    rf"(?i)\b(HO\s*/\s*\d+\s*/\s*\d+\s*/\s*\d+(?:\(\d+\))?\d{{4}}[-_]\s*{_DEPT_CODES}[-_]\s*POD\d?\s*/\s*I\s*/\s*\d+\s*/\s*\d+)",
)

# Pattern 3: CIR/DEPT/.../2015 format (older format)
_CIR_DEPT_RE = re.compile(
    rf"(?i)\b(CIR\s*/\s*{_DEPT_CODES}\s*[/\-_]\s*[A-Za-z0-9/&\-_().\s]+)",
)

# Pattern 4: DEPT/DoP/SE/Cir-11/2008 format (department with division)
_DEPT_DIV_RE = re.compile(
    rf"(?i)\b({_DEPT_CODES}\s*/\s*[A-Za-z]+(?:\s*-\s*[A-Za-z]+)?\s*/\s*[A-Za-z]+\s*-\s*\d+\s*/\s*\d+)",
)

# Pattern 5: SEBI/DNPD/Cir-52/2010 format (SEBI prefix with department)
_SEBI_DEPT_CIR_RE = re.compile(
    rf"(?i)\b(SEBI\s*/\s*[A-Za-z]+(?:\s*-\s*[A-Za-z]+)?\s*/\s*Cir\s*-\s*\d+\s*/\s*\d+)",
)

# Pattern 6: SEBI/HO/DMS/CIR/P/2017/15 format (with P suffix)
_SEBI_HO_CIR_P_RE = re.compile(
    rf"(?i)\b(SEBI\s*/\s*HO\s*/\s*{_DEPT_CODES}\s*/\s*CIR\s*/\s*P\s*/\s*\d+\s*/\s*\d+)",
)

# Pattern 7: IMD/HO/FPIC/CIR/P/2017/003 format (department with HO)
_DEPT_HO_CIR_RE = re.compile(
    rf"(?i)\b({_DEPT_CODES}\s*/\s*HO\s*/\s*{_DEPT_CODES}\s*/\s*CIR\s*/\s*P\s*/\s*\d+\s*/\s*\d+)",
)

# Pattern 8: MFD/CIR No. 22/2311/03 format (with "No." in name)
_MFD_CIR_RE = re.compile(
    rf"(?i)\b({_DEPT_CODES}\s*/\s*CIR\s*No\.\s*\d+\s*/\s*\d+)",
)

# Pattern 9: SMD/POLICY/Cir-3/03 format (policy department)
_SMD_POLICY_RE = re.compile(
    rf"(?i)\b(SMD(?:RP)?\s*/\s*POLICY\s*/\s*Cir\s*-\s*\d+\s*/\s*\d+)",
)

# Pattern 10: SEBI/RPM CIRCULAR NO.2 (2002-2003) format (RPM circular)
_SEBI_RPM_RE = re.compile(
    rf"(?i)\b(SEBI\s*/\s*RPM\s+CIRCULAR\s+NO\.\s*\d+\s*\(\s*\d+\s*-\s*\d+\s*\))",
)

# Pattern 11: SEBI/IMD/CIR No.9/6016/2004 format (IMD with CIR No.)
_SEBI_IMD_CIR_RE = re.compile(
    rf"(?i)\b(SEBI\s*/\s*IMD\s*/\s*CIR\s*No\.\s*\d+\s*/\s*\d+)",
)

# Pattern 12: FITTC/FII/02/2002 format (FITTC with FII)
_FITTC_FII_RE = re.compile(
    rf"(?i)\b(FITTC\s*/\s*FII\s*/\s*\d+\s*/\s*\d+)",
)

# Pattern 13: MAPIN/Cir-01/2004 format (MAPIN with Cir)
_MAPIN_CIR_RE = re.compile(
    rf"(?i)\b(MAPIN\s*/\s*Cir\s*-\s*\d+\s*/\s*\d+)",
)

# Pattern 14: Bracketed prefix like (201)2026-DDHS-POD1 I/10421/2026
_BRACKETED_PREFIX_RE = re.compile(
    rf"(?i)\b(\(\s*\d+\s*\)\s*\d{{4}}[-_]\s*{_DEPT_CODES}[-_]\s*POD\d?\s*I\s*/\s*\d+\s*/\s*\d+)",
)

# Pattern 15: Generic SEBI/HO/DEPT/.../CIR/... format (fallback)
_SEBI_GENERIC_RE = re.compile(
    rf"(?i)\b(SEBI\s*/\s*HO\s*/\s*{_DEPT_CODES}\s*[/\-_]\s*[A-Za-z0-9/&\-_().\s]+)",
)

# Combined pattern for coded numbers - matches all SEBI circular formats
_CODED_NO_RE = re.compile(
    rf"(?i)\b((?:SEBI\s*/\s*HO\s*/\s*{_DEPT_CODES}\s*[/\-_]\s*[A-Za-z0-9/&\-_().\s]+[0-9]+[A-Za-z0-9/&\-_().]*|"
    rf"HO\s*/\s*\d+\s*/\s*\d+\s*/\s*\d+(?:\(\d+\))?\d{{4}}[-_]\s*{_DEPT_CODES}[-_]\s*POD\d?\s*/\s*I\s*/\s*\d+\s*/\s*\d+|"
    rf"CIR\s*/\s*{_DEPT_CODES}\s*[/\-_]\s*[A-Za-z0-9/&\-_().\s]+|"
    rf"{_DEPT_CODES}\s*/\s*[A-Za-z]+(?:\s*-\s*[A-Za-z]+)?\s*/\s*[A-Za-z]+\s*-\s*\d+\s*/\s*\d+|"
    rf"SEBI\s*/\s*[A-Za-z]+(?:\s*-\s*[A-Za-z]+)?\s*/\s*Cir\s*-\s*\d+\s*/\s*\d+|"
    rf"SEBI\s*/\s*HO\s*/\s*{_DEPT_CODES}\s*/\s*CIR\s*/\s*P\s*/\s*\d+\s*/\s*\d+|"
    rf"{_DEPT_CODES}\s*/\s*HO\s*/\s*{_DEPT_CODES}\s*/\s*CIR\s*/\s*P\s*/\s*\d+\s*/\s*\d+|"
    rf"{_DEPT_CODES}\s*/\s*CIR\s*No\.\s*\d+\s*/\s*\d+|"
    rf"SMD(?:RP)?\s*/\s*POLICY\s*/\s*Cir\s*-\s*\d+\s*/\s*\d+|"
    rf"SEBI\s*/\s*RPM\s+CIRCULAR\s+NO\.\s*\d+\s*\(\s*\d+\s*-\s*\d+\s*\)|"
    rf"SEBI\s*/\s*IMD\s*/\s*CIR\s*No\.\s*\d+\s*/\s*\d+|"
    rf"FITTC\s*/\s*FII\s*/\s*\d+\s*/\s*\d+|"
    rf"MAPIN\s*/\s*Cir\s*-\s*\d+\s*/\s*\d+|"
    rf"\(\s*\d+\s*\)\s*\d{{4}}[-_]\s*{_DEPT_CODES}[-_]\s*POD\d?\s*I\s*/\s*\d+\s*/\s*\d+|"
    rf"SEBI\s*/\s*HO\s*/\s*{_DEPT_CODES}\s*[/\-_]\s*[A-Za-z0-9/&\-_().\s]+))",
)
_NSE_CML_RE = re.compile(rf"(?i)\b(NSE\s*/\s*CML\s*/\s*\d+)",)

# Pattern 19: SAT appeal number formats (AL/APPEAL)
_SAT_APPEAL_RE = re.compile(
    rf"(?i)\b(AL\s*/\s*\d+\s*/\s*\d+|\bAPPEAL\s*/\s*\d+\s*/\s*\d+)",
)

# Pattern 20: SAT appeal number with "No:" label
_SAT_APPEAL_LABELLED_RE = re.compile(
    rf"(?i)\b(?:APPEAL\s+NO\s*[:.]?\s*|\bAL\s+NO\s*[:.]?\s*)(\d+\s*/\s*\d+)",
)

# Pattern 21: SAT appeal number with "SEBI -" prefix (SEBI - XXXX/XXXX)
# Fixed to handle spaces around hyphen and leading zeros in numbers
_SAT_APPEAL_SEBI_RE = re.compile(
    rf"(?i)\b(SEBI\s*-\s*\d+\s*/\s*\d+)",
)

# SAT appeal number: SEBI - 0021/2026
# Supports optional spaces around '-' and '/'
SAT_APPEAL_PATTERN = re.compile(
    r"\bSEBI\s*-\s*\d{1,6}\s*/\s*\d{4}\b",
    re.IGNORECASE,
)


def extract_sat_appeal_numbers(query: str) -> list[str]:
    """Extract SAT appeal numbers while preserving original formatting."""
    return list(dict.fromkeys(
        match.group(0)
        for match in SAT_APPEAL_PATTERN.finditer(query)
    ))


def normalize_sat_appeal_number(number: str) -> str:
    """Normalize whitespace for exact identifier matching."""
    return re.sub(r"\s+", "", number).upper()



# Pattern 16: NSE-style circular like NCL/CMPT/52058
_NSE_CIRCULAR_RE = re.compile(
    rf"(?i)\b(NCL\s*/\s*[A-Z]+\s*/\s*\d+)",
)

# Pattern 17: NSE-style circular like NSE/CML/76804 (with NSE prefix)
_NSE_CML_RE = re.compile(
    rf"(?i)\b(NSE\s*/\s*CML\s*/\s*\d+)",
)

# Pattern 18: Generic NSE-style circular like NSE/DEPT/NNNNN
_NSE_GENERIC_RE = re.compile(
    rf"(?i)\b(NSE\s*/\s*[A-Z]+\s*/\s*\d+)",
)

_DATE_SERIAL_RE = re.compile(r"\b\d{8}-\d{1,4}\b")  # BSE style 20240101-12
_LABELLED_NO_RE = re.compile(
    r"\b(?:circular|notice|ref(?:erence)?)\s*(?:no\.?|number|num\.?|#)\s*[:\-]?\s*"
    r"([a-z0-9][a-z0-9/\-_.]*[a-z0-9])",
    re.IGNORECASE,
)  # "circular no. 62345", "notice number 20240101-12"
_PLAIN_NUMBER_RE = re.compile(
    r"\b(\d{4,10})\b", re.IGNORECASE
)  # Plain numeric identifiers like "33276", "12345678"
# CML-style identifiers without separators (e.g., "CML27218", "CIR2024123")
_PRE_STYLE_RE = re.compile(
    r"\b([A-Z]{2,6}\d{4,10})\b", re.IGNORECASE
)  # CML27218, CIR2024123, NSE20241234


@dataclass
class ProcessedQuery:
    original_query: str
    cleaned_query: str          # stop-words removed
    embedding_query: str        # sent to vector model (= cleaned)
    phrases: List[str] = field(default_factory=list)
    synonyms: Dict[str, List[str]] = field(default_factory=dict)
    synonym_terms: List[str] = field(default_factory=list)
    circular_no: Optional[str] = None       # normalised, e.g. "NSE/CML/2024/12"
    circular_no_raw: Optional[str] = None   # as matched in the query
    is_circular_lookup: bool = False        # query is basically only the number
    query_type: Optional[str] = None        # e.g., "circular_lookup", "inspection_lookup", "general"
    detected_authorities: List[str] = field(default_factory=list)  # detected authorities like NSE, BSE, SEBI, SAT


class QueryPreprocessor:
    """Stateless query pre-processor for the Enforcement AI search pipeline."""

    def process(self, raw_query: str) -> ProcessedQuery:
        normalised = self._normalise(raw_query)

        match_text, circ_no = self._extract_circular_no(normalised)
        phrases = self._detect_phrases(normalised)
        cleaned = self._remove_stop_words(normalised, protect=match_text)
        synonyms = self._build_synonyms(normalised)
        flat_syns = [s for syns in synonyms.values() for s in syns]

        is_lookup = bool(circ_no) and self._is_pure_lookup(normalised, match_text)
        query_type = self._determine_query_type(normalised, circ_no, match_text)
        detected_authorities = self._detect_authorities(normalised)

        return ProcessedQuery(
            original_query=raw_query,
            cleaned_query=cleaned,
            embedding_query=cleaned,
            phrases=phrases,
            synonyms=synonyms,
            synonym_terms=sorted(set(flat_syns)),
            circular_no=circ_no,
            circular_no_raw=match_text,
            is_circular_lookup=is_lookup,
            query_type=query_type,
            detected_authorities=detected_authorities,
        )

    # ------------------------------------------------------------------
    # Authority detection
    # ------------------------------------------------------------------
    # Relationship query keywords
    _RELATIONSHIP_KEYWORDS = {
        "amend", "amendment", "modify", "modification", "supersede", "superseded",
        "replace", "replacement", "change", "changed", "update", "updated",
        "revise", "revision", "cancel", "cancellation", "withdraw", "withdrawal",
        "earlier", "previous", "prior", "preceding", "subsequent", "later",
        "follow", "following", "successor", "successive",
    }

    @staticmethod
    def _determine_query_type(normalised: str, circ_no: Optional[str], match_text: Optional[str]) -> Optional[str]:
        """Determine the type of query based on content."""
        # Check for relationship query first (amendments, modifications, superseded)
        if QueryPreprocessor._is_relationship_query(normalised):
            return "relationship_query"
        if circ_no and match_text:
            if match_text.lower().startswith(("circular", "notice")):
                return "circular_lookup"
            return "circular_lookup"
        if "inspection" in normalised or "case" in normalised:
            return "inspection_lookup"
        return "general"

    @classmethod
    def _is_relationship_query(cls, normalised: str) -> bool:
        """Check if query is about relationships (amendments, modifications, etc.)."""
        # Check for relationship keywords
        for keyword in cls._RELATIONSHIP_KEYWORDS:
            if re.search(rf"(?<!\w){re.escape(keyword)}(?!\w)", normalised):
                return True
        return False

    @staticmethod
    def _detect_authorities(normalised: str) -> List[str]:
        """Detect authorities mentioned in the query."""
        authorities = []
        authority_keywords = {
            "nse": ["nse", "national stock exchange"],
            "bse": ["bse", "bombay stock exchange"],
            "sebi": ["sebi", "securities and exchange board"],
            "sat": ["sat", "securities appellate tribunal"],
        }
        
        for auth, keywords in authority_keywords.items():
            for keyword in keywords:
                if keyword in normalised:
                    if auth.upper() not in authorities:
                        authorities.append(auth.upper())
                    break
        
        # Detect SAT from "SEBI - XXXX/XXXX" format (SAT appeal number pattern)
        # This pattern is specific to SAT appeal numbers
        if re.search(r'\bsebi\s*-\s*\d+\s*/\s*\d+\b', normalised):
            if "SAT" not in authorities:
                authorities.append("SAT")
        
        return authorities

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------
    @staticmethod
    def normalise_circular_no(value: str) -> str:
        """Canonical form used for exact matching: upper-case, no whitespace,
        no leading/trailing punctuation. Store the same form in ES as
        `circular_no_norm` at ingestion time."""
        # Remove common labels like "Appeal No:", "AL No:", "circular", etc.
        # that might be included in the value
        cleaned = str(value)
        # Remove "No:" and similar labels
        cleaned = re.sub(r"\b(?:APPEAL\s+NO|AL\s+NO|NO|NUMBER|NUM|REF|REFERENCE)\s*[:.]?\s*", "", cleaned, flags=re.IGNORECASE)
        # Remove "circular" label
        cleaned = re.sub(r"\bCIRCULAR\s+", "", cleaned, flags=re.IGNORECASE)
        # Remove leading/trailing punctuation and whitespace
        cleaned = re.sub(r"\s+", "", cleaned.upper()).strip(".,;:()[]\"'")
        return cleaned

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _normalise(text: str) -> str:
        """Lower-case and collapse whitespace."""
        return re.sub(r"\s+", " ", (text or "").lower().strip())
        

    @classmethod
    def _extract_circular_no(cls, text: str) -> Tuple[Optional[str], Optional[str]]:
        """Return (matched_text_to_remove, normalised_number) or (None, None).
        
        This method uses multiple regex patterns to extract circular numbers from the query.
        The patterns are ordered by specificity - more specific patterns are checked first.
        """
        # First check for SAT appeal number formats (AL/APPEAL and SEBI - XXXX/XXXX)
        # These are specific to SAT and should be checked before general SEBI circulars
        for rx in (_SAT_APPEAL_RE, _SAT_APPEAL_SEBI_RE, _SAT_APPEAL_LABELLED_RE):
            for m in rx.finditer(text):
                candidate = m.group(0)
                if any(ch.isdigit() for ch in candidate):
                    # SAT appeal numbers should not be filtered out as inspection case IDs
                    if cls._is_sat_appeal_number(candidate):
                        return candidate, cls.normalise_circular_no(candidate)
        
        # Then check for SEBI circular format (HO/.../I/.../.../2026)
        # This is the most specific pattern and should be checked first
        for rx in (_CODED_NO_RE, _DATE_SERIAL_RE, _NSE_CIRCULAR_RE, _NSE_CML_RE, _NSE_GENERIC_RE):
            for m in rx.finditer(text):
                candidate = m.group(0)
                if any(ch.isdigit() for ch in candidate):
                    # Exclude inspection case IDs that don't contain CIR/CML or SEBI circular format
                    # SEBI circulars like HO/47/14/12(1)2026-MRD-POD2/I/4229/2026 are valid circulars
                    # Pure inspection case IDs don't have CIR/CML or SEBI circular format
                    if cls._is_inspection_case_id(candidate) and not (cls._contains_circular_marker(candidate) or cls._is_sebi_circular_format(candidate) or cls._is_sat_appeal_number(candidate)):
                        continue
                    return candidate, cls.normalise_circular_no(candidate)

        # Check for labelled SAT appeal numbers (Appeal No: 12345/2026, AL No: 12345/2026)
        m = _SAT_APPEAL_LABELLED_RE.search(text)
        if m and any(ch.isdigit() for ch in m.group(1)):
            candidate = m.group(1)
            # SAT appeal numbers should not be filtered out
            return candidate, cls.normalise_circular_no(candidate)

        m = _LABELLED_NO_RE.search(text)
        if m and any(ch.isdigit() for ch in m.group(1)):
            candidate = m.group(0)
            # Exclude inspection case IDs that don't contain CIR/CML or SEBI circular format
            # SAT appeal numbers should not be filtered out
            if cls._is_inspection_case_id(candidate) and not (cls._contains_circular_marker(candidate) or cls._is_sebi_circular_format(candidate) or cls._is_sat_appeal_number(candidate)):
                return None, None
            return candidate, cls.normalise_circular_no(m.group(1))

        # Check for CML-style identifiers without separators (e.g., "CML27218")
        m = _PRE_STYLE_RE.search(text)
        if m:
            candidate = m.group(1)
            # Verify it has both letters and digits
            if any(ch.isalpha() for ch in candidate) and any(ch.isdigit() for ch in candidate):
                return candidate, cls.normalise_circular_no(candidate)

        # Check for plain numeric identifiers (e.g., "33276")
        # Only match if it's a standalone number (4-10 digits)
        m = _PLAIN_NUMBER_RE.search(text)
        if m:
            candidate = m.group(1)
            # Verify it's purely numeric
            if candidate.isdigit() and len(candidate) >= 4:
                # Check if the query contains an inspection case ID pattern
                # Inspection case IDs have patterns like HO/47/14/12(1)2026-MRD-POD2/I/4229/2026
                # Also check if the candidate itself is part of an inspection case ID pattern
                if cls._contains_inspection_case_id_pattern(text) or cls._is_inspection_case_id(text):
                    return None, None
                
                # Check if the number is part of a date pattern (e.g., "March 17", "March 17, 2026")
                # If the number appears after a month name, it's a date, not a circular
                # Pattern 1: Month Day (e.g., "March 17")
                date_pattern1 = r'\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}\b'
                # Pattern 2: Month Day, Year (e.g., "March 17, 2026")
                date_pattern2 = r'\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s*' + re.escape(candidate)
                
                if re.search(date_pattern1, text, re.IGNORECASE) or re.search(date_pattern2, text, re.IGNORECASE):
                    return None, None
                
                return candidate, cls.normalise_circular_no(candidate)

        return None, None

    @staticmethod
    def _contains_circular_marker(text: str) -> bool:
        """Check if text contains CIR/CML marker OR SEBI circular format (HO/.../I/.../.../2026).
        
        SEBI circulars can have two formats:
        1. With CIR/CML marker: SEBI/HO/MRD/.../CIR/2023/12
        2. Without CIR/CML marker: HO/47/14/12(1)2026-MRD-POD2/I/4229/2026
        
        Pure inspection case IDs don't have either pattern.
        """
        # Check for CIR/CML marker
        if 'cir' in text.lower() or 'cml' in text.lower():
            return True
        # Check for SEBI circular format: HO/.../I/.../.../2026
        # Pattern: HO/XX/YY/ZZ(1)YYYY-DEPT-POD/I/NNNN/YYYY
        # More flexible pattern to match various circular formats
        if re.match(r'^ho/\d+/\d+/\d+\(\d+\)\d{4}[-_][a-z0-9]+[-_][a-z0-9]+\d?\s*/\s*i\s*/\s*\d+\s*/\s*\d+$', text.lower()):
            return True
        # Check for alternative SEBI circular format: HO/47/11/11(3)2025-MRD-POD2/I/23843/2026
        if re.match(r'^ho/\d+/\d+/\d+\(\d+\)\d{4}[-_][a-z0-9]+[-_][a-z0-9]+\d?\s*/\s*i\s*/\s*\d+\s*/\s*\d+$', text.lower()):
            return True
        return False

    @staticmethod
    def _is_sebi_circular_format(candidate: str) -> bool:
        """Check if candidate matches SEBI circular format HO/.../I/.../.../2026.
        
        SEBI circulars use format: HO/47/14/12(1)2026-MRD-POD2/I/4229/2026
        Key characteristics:
        - Starts with HO/
        - Contains parenthesized number like (1), (2) after year
        - Contains year in middle (like 2026)
        - Contains /I/ before case number
        - May contain MRD, POD, or other department codes
        
        The key differentiator from inspection case IDs is the pattern:
        HO/XX/YY/ZZ(1)YYYY-DEPT-POD/I/NNNN/YYYY
        """
        if not candidate.startswith('ho/'):
            return False
        # Check for year pattern (4 digits)
        if not re.search(r'\d{4}', candidate):
            return False
        # Check for parenthesized number like (1), (2) - typical in circular format
        if not re.search(r'\(\d+\)', candidate):
            return False
        # Check for /I/ pattern - case insensitive
        if '/i/' not in candidate.lower():
            return False
        # Check for department code pattern (MRD, POD, etc.) after year
        # Pattern: YYYY-DEPT-POD/I/NNNN/YYYY - more flexible with alphanumeric
        if not re.search(r'\d{4}[-_][a-z0-9]+[-_][a-z0-9]+\d?\s*/\s*i\s*/\s*\d+\s*/\s*\d+', candidate.lower()):
            return False
        return True
    
    @staticmethod
    def _is_sebi_circular_format_v2(candidate: str) -> bool:
        """Check if candidate matches SEBI circular format HO/.../I/.../.../2026 (v2).
        
        This is an alternative check for SEBI circulars that don't have CIR/CML markers.
        Format: HO/47/11/11(3)2025-MRD-POD2/I/23843/2026
        
        Key characteristics:
        - Starts with HO/
        - Contains parenthesized number like (3) after year
        - Contains year in middle (like 2025)
        - Contains /I/ before case number
        - Contains department code (MRD) and POD code after year
        """
        if not candidate.startswith('ho/'):
            return False
        # Check for year pattern (4 digits)
        if not re.search(r'\d{4}', candidate):
            return False
        # Check for parenthesized number like (1), (2), (3) - typical in circular format
        if not re.search(r'\(\d+\)', candidate):
            return False
        # Check for /I/ pattern - case insensitive
        if '/i/' not in candidate.lower():
            return False
        # Check for department code pattern (MRD, POD, etc.) after year
        # Pattern: YYYY-DEPT-POD/I/NNNN/YYYY
        if not re.search(r'\d{4}[-_][a-z0-9]+[-_][a-z0-9]+\d?\s*/\s*i\s*/\s*\d+\s*/\s*\d+', candidate.lower()):
            return False
        return True

    @staticmethod
    def _is_sat_appeal_number(candidate: str) -> bool:
        """Check if candidate matches SAT appeal number format (AL/.../... or APPEAL/.../...)."""
        # SAT appeal numbers have formats like: AL/12345/2026 or APPEAL/12345/2026
        # They should not be filtered out as inspection case IDs
        if re.match(r'^(al|appeal)\s*/\s*\d+\s*/\s*\d+$', candidate.lower()):
            return True
        # Also check for "SEBI - XXXX/XXXX" format (with flexible spacing)
        # Pattern: SEBI - 0021/2021 or SEBI-0021/2021
        if re.match(r'^sebi\s*-\s*\d+\s*/\s*\d+$', candidate.lower()):
            return True
        return False

    @staticmethod
    def _is_inspection_case_id(candidate: str) -> bool:
        """Check if candidate is an inspection case ID (not a circular number).

        Inspection case IDs have these patterns:
        - They are standalone case references WITHOUT CIR/CML markers
        - They typically have "I/" before the case number but NOT as part of a circular format
        - SEBI circulars use format like HO/47/14/12(1)2026-MRD-POD2/I/4229/2026 which contain CIR
        - SAT appeal numbers should NOT be treated as inspection case IDs
        - Pure inspection case IDs like "I/4229/2026" should be filtered out
        """
        # First check if it's a SAT appeal number
        if QueryPreprocessor._is_sat_appeal_number(candidate):
            return False

        # First check if it's a circular number (contains CIR/CML marker)
        if QueryPreprocessor._contains_circular_marker(candidate):
            return False

        # Check for SEBI circular format (HO/.../I/.../.../2026)
        if QueryPreprocessor._is_sebi_circular_format(candidate):
            return False

        # Pattern 1: Pure inspection case ID format - just "I/NNNN/YYYY" without HO prefix
        # This is a common inspection case ID pattern that should be filtered out
        if re.match(r'^i\s*/\s*\d+\s*/\s*\d+$', candidate.lower()):
            return True

        # Pattern 2: Contains "I/" pattern (inspection case identifier) - check both cases
        # But exclude cases where this is part of a circular number format
        if '/I/' in candidate or '/i/' in candidate or candidate.startswith('i/'):
            # Additional check: if it has MRD/POD after year, it's likely a circular
            # SEBI circulars: HO/47/14/12(1)2026-MRD-POD2/I/4229/2026
            # Inspection cases: HO/47/14/12/2026-MRD-POD2/I/4229 (no year after POD)
            if re.search(r'\d{4}[-_][A-Z]+[-_][A-Z]+\d?\s*/\s*I\s*/', candidate, re.IGNORECASE):
                # This looks like a circular format with year followed by department code
                return False
            return True
        # Pattern 3: Contains "POD" or "MRD" (typical in inspection case IDs)
        if 'pod' in candidate.lower() or 'mrd' in candidate.lower():
            # If it has the circular pattern (year followed by department code), it's a circular
            if re.search(r'\d{4}[-_][A-Z]+[-_][A-Z]+\d?\s*/\s*I\s*/', candidate, re.IGNORECASE):
                return False
            return True
        # Pattern 4: Contains "HO/" at start (Head Office)
        if candidate.startswith('ho/') or candidate.startswith('ho-'):
            # If it has the circular pattern, it's a circular
            if re.search(r'\d{4}[-_][A-Z]+[-_][A-Z]+\d?\s*/\s*I\s*/', candidate, re.IGNORECASE):
                return False
            return True
        return False

    @staticmethod
    def _contains_inspection_case_id_pattern(text: str) -> bool:
        """Check if text contains an inspection case ID pattern.
        
        Inspection case IDs have these patterns:
        - HO/47/14/12(1)2026-MRD-POD2/I/4229/2026 (contains (1), (2), etc. after year)
        - Contains "I/" before the case number
        - Contains "POD" or "MRD" (typical in inspection case IDs)
        - Contains "HO/" at start (Head Office)
        - Does NOT contain CIR/CML (which would indicate it's a circular)
        """
        # Pattern 1: Contains parenthesized number like (1), (2), etc.
        if re.search(r'\(\d+\)', text):
            return True
        # Pattern 2: Contains "I/" pattern (inspection case identifier)
        if '/I/' in text or '/i/' in text:
            return True
        # Pattern 3: Contains "POD" or "MRD" (typical in inspection case IDs)
        if 'pod' in text.lower() or 'mrd' in text.lower():
            return True
        # Pattern 4: Contains "HO/" at start (Head Office)
        if text.startswith('ho/') or text.startswith('ho-'):
            return True
        return False

    @staticmethod
    def _is_pure_lookup(text: str, match_text: Optional[str]) -> bool:
        """True when nothing meaningful is left once the number and filler
        words ("explain circular ... pdf") are removed."""
        if not match_text:
            return False
        residual = text.replace(match_text, " ")
        tokens = re.findall(r"[a-z0-9]+", residual)
        content = [t for t in tokens if t not in _LOOKUP_FILLER and t not in _STOP_WORDS]
        return not content

    @staticmethod
    def _detect_phrases(text: str) -> List[str]:
        """Return all domain phrases found in text (whole-word, longest-first)."""
        found: List[str] = []
        for phrase in _DOMAIN_PHRASES:
            if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text):
                found.append(phrase)
        return found

    @staticmethod
    def _remove_stop_words(text: str, protect: Optional[str] = None) -> str:
        """Remove stop words. Domain phrases and the circular number are
        protected so they are never partially stripped."""
        protected = text
        placeholders: Dict[str, str] = {}

        if protect and protect in protected:
            ph = "__CIRCNO__"
            placeholders[ph] = protect
            protected = protected.replace(protect, ph)

        for i, phrase in enumerate(_DOMAIN_PHRASES):
            pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"
            if re.search(pattern, protected):
                ph = f"__PHRASE{i}__"
                placeholders[ph] = phrase
                protected = re.sub(pattern, ph, protected)

        tokens = protected.split()
        kept = [t for t in tokens if t.strip(".,;:?!\"'()") not in _STOP_WORDS]
        result = " ".join(kept)

        for ph, original in placeholders.items():
            result = result.replace(ph, original)

        return result.strip() or text  # fall back to original if everything stripped

    @staticmethod
    def _build_synonyms(text: str) -> Dict[str, List[str]]:
        """Terms found in text (whole-word match) -> synonym lists."""
        found: Dict[str, List[str]] = {}
        for term, syns in _SYNONYM_MAP.items():
            if re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", text):
                found[term] = syns
        return found
   
