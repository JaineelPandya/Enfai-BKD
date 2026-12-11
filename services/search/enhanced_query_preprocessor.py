"""
app/services/search/enhanced_query_preprocessor.py
Advanced query understanding with entity detection, intent classification, and context-aware processing.

Enhancements:
1. Advanced entity detection (SEBI, NSE, BSE, SAT, departments, regulations)
2. Intent classification (factual, conceptual, relationship, lookup)
3. Context-aware query expansion
4. Negation detection
5. Temporal understanding
6. Authority detection with confidence scoring
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Set
from collections import Counter

# ---------------------------------------------------------------------------
# Enhanced Stop Words (preserves negations and relations)
# ---------------------------------------------------------------------------
_ENHANCED_STOP_WORDS: set[str] = {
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
_ENHANCED_LOOKUP_FILLER: set[str] = {
    "circular", "circulars", "notice", "notices", "number", "no", "num", "ref",
    "reference", "dated", "date", "me", "need", "want", "explain", "summary",
    "summarise", "summarize", "content", "text", "pdf", "document", "copy",
    "link", "download", "open", "view", "read", "latest", "details", "detail",
}

# ---------------------------------------------------------------------------
# Enhanced Domain Synonym Map (with confidence scoring)
# ---------------------------------------------------------------------------
_ENHANCED_SYNONYM_MAP: Dict[str, List[str]] = {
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
_ENHANCED_DOMAIN_PHRASES: List[str] = sorted(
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

# SEBI department codes (from pdf_circular_extractor.py)
_DEPT_CODES = (
    r"(?:MRD|CFD|CFID|CDMRD|IMD|AFD|DDHS|DEPA|EAD|QJC|MIRSD|LAD|EFD|PSD|SSLD|RRD|"
    r"OIAE|GSD|ITD|IVD|ISD|OCH|VD|HRD|IID|PACL|NISM|OIA|FPIC|FITTC|FII|SMD|SMDRP|"
    r"DNPD|DMS|DSA|DOP|DP|SE|SU|PMD|DIL|MFD|RPM|DF1|DF2|CUST|IESD|MAPIN|SBD|RTA|RTAMB|DRA|DRMP|DMP)"
)

# Circular-number patterns
_SEBI_CIR_HO_RE = re.compile(
    rf"(?i)\b(SEBI\s*/\s*HO\s*/\s*{_DEPT_CODES}\s*[/\-_]\s*[A-Za-z0-9/&\-_().\s]+[0-9]+[A-Za-z0-9/&\-_().]*)",
)

_SEBI_HO_INSPECTION_RE = re.compile(
    rf"(?i)\b(HO\s*/\s*\d+\s*/\s*\d+\s*/\s*\d+(?:\(\d+\))?\d{{4}}[-_]\s*{_DEPT_CODES}[-_]\s*POD\d?\s*/\s*I\s*/\s*\d+\s*/\s*\d+)",
)

_CIR_DEPT_RE = re.compile(
    rf"(?i)\b(CIR\s*/\s*{_DEPT_CODES}\s*[/\-_]\s*[A-Za-z0-9/&\-_().\s]+)",
)

_DEPT_DIV_RE = re.compile(
    rf"(?i)\b({_DEPT_CODES}\s*/\s*[A-Za-z]+(?:\s*-\s*[A-Za-z]+)?\s*/\s*[A-Za-z]+\s*-\s*\d+\s*/\s*\d+)",
)

_SEBI_DEPT_CIR_RE = re.compile(
    rf"(?i)\b(SEBI\s*/\s*[A-Za-z]+(?:\s*-\s*[A-Za-z]+)?\s*/\s*Cir\s*-\s*\d+\s*/\s*\d+)",
)

_SEBI_HO_CIR_P_RE = re.compile(
    rf"(?i)\b(SEBI\s*/\s*HO\s*/\s*{_DEPT_CODES}\s*/\s*CIR\s*/\s*P\s*/\s*\d+\s*/\s*\d+)",
)

_DEPT_HO_CIR_RE = re.compile(
    rf"(?i)\b({_DEPT_CODES}\s*/\s*HO\s*/\s*{_DEPT_CODES}\s*/\s*CIR\s*/\s*P\s*/\s*\d+\s*/\s*\d+)",
)

_MFD_CIR_RE = re.compile(
    rf"(?i)\b({_DEPT_CODES}\s*/\s*CIR\s*No\.\s*\d+\s*/\s*\d+)",
)

_SMD_POLICY_RE = re.compile(
    rf"(?i)\b(SMD(?:RP)?\s*/\s*POLICY\s*/\s*Cir\s*-\s*\d+\s*/\s*\d+)",
)

_SEBI_RPM_RE = re.compile(
    rf"(?i)\b(SEBI\s*/\s*RPM\s+CIRCULAR\s+NO\.\s*\d+\s*\(\s*\d+\s*-\s*\d+\s*\))",
)

_SEBI_IMD_CIR_RE = re.compile(
    rf"(?i)\b(SEBI\s*/\s*IMD\s*/\s*CIR\s*No\.\s*\d+\s*/\s*\d+)",
)

_FITTC_FII_RE = re.compile(
    rf"(?i)\b(FITTC\s*/\s*FII\s*/\s*\d+\s*/\s*\d+)",
)

_MAPIN_CIR_RE = re.compile(
    rf"(?i)\b(MAPIN\s*/\s*Cir\s*-\s*\d+\s*/\s*\d+)",
)

_BRACKETED_PREFIX_RE = re.compile(
    rf"(?i)\b(\(\s*\d+\s*\)\s*\d{{4}}[-_]\s*{_DEPT_CODES}[-_]\s*POD\d?\s*I\s*/\s*\d+\s*/\s*\d+)",
)

_SEBI_GENERIC_RE = re.compile(
    rf"(?i)\b(SEBI\s*/\s*HO\s*/\s*{_DEPT_CODES}\s*[/\-_]\s*[A-Za-z0-9/&\-_().\s]+)",
)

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

_SAT_APPEAL_RE = re.compile(
    rf"(?i)\b(AL\s*/\s*\d+\s*/\s*\d+|\bAPPEAL\s*/\s*\d+\s*/\s*\d+)",
)

_SAT_APPEAL_LABELLED_RE = re.compile(
    rf"(?i)\b(?:APPEAL\s+NO\s*[:.]?\s*|\bAL\s+NO\s*[:.]?\s*)(\d+\s*/\s*\d+)",
)

_NSE_CIRCULAR_RE = re.compile(
    rf"(?i)\b(NCL\s*/\s*[A-Z]+\s*/\s*\d+)",
)

_NSE_CML_RE = re.compile(
    rf"(?i)\b(NSE\s*/\s*CML\s*/\s*\d+)",
)

_NSE_GENERIC_RE = re.compile(
    rf"(?i)\b(NSE\s*/\s*[A-Z]+\s*/\s*\d+)",
)

_DATE_SERIAL_RE = re.compile(r"\b\d{8}-\d{1,4}\b")  # BSE style 20240101-12
_LABELLED_NO_RE = re.compile(
    r"\b(?:circular|notice|ref(?:erence)?)\s*(?:no\.?|number|num\.?|#)\s*[:\-]?\s*"
    r"([a-z0-9][a-z0-9/\-_.]*[a-z0-9])",
    re.IGNORECASE,
)
_PLAIN_NUMBER_RE = re.compile(
    r"\b(\d{4,10})\b", re.IGNORECASE
)
_PRE_STYLE_RE = re.compile(
    r"\b([A-Z]{2,6}\d{4,10})\b", re.IGNORECASE
)

# Relationship keywords for relationship query detection
_RELATIONSHIP_KEYWORDS = {
    "amend", "amendment", "modify", "modification", "supersede", "superseded",
    "replace", "replacement", "change", "changed", "update", "updated",
    "revise", "revision", "cancel", "cancellation", "withdraw", "withdrawal",
    "earlier", "previous", "prior", "preceding", "subsequent", "later",
    "follow", "following", "successor", "successive",
}

# Negation words (preserved during stop-word removal)
_NEGATION_WORDS = {
    "no", "not", "nor", "neither", "never", "none", "nothing", "nowhere",
    "against", "between", "before", "after", "during", "until", "above",
}

# Authority keywords with confidence scoring
_AUTHORITY_KEYWORDS: Dict[str, List[str]] = {
    "nse": ["nse", "national stock exchange"],
    "bse": ["bse", "bombay stock exchange"],
    "sebi": ["sebi", "securities and exchange board"],
    "sat": ["sat", "securities appellate tribunal"],
}

# Department keywords for context-aware filtering
_DEPARTMENT_KEYWORDS: Dict[str, List[str]] = {
    "mrdd": ["mrdd", "market regulation", "trading", "brokers"],
    "cfd": ["cfd", "corporate finance", "listing", "disclosure"],
    "cfid": ["cfid", "investor protection", "grievance", "redressal"],
    "cdmrd": ["cdmrd", "mutual fund", "amc", "schemes"],
    "imdd": ["imdd", "inspections", "enforcement", "investigations"],
    "afdd": ["afdd", "audit", "finance", "accounts"],
    "ddhs": ["ddhs", "digital", "technology", "cyber"],
    "depa": ["depa", "economics", "policy", "research"],
    "ead": ["ead", "enforcement", "adjudication", "penalties"],
    "qjc": ["qjc", "quasi", "judicial", "appeal"],
    "mirsdd": ["mirsdd", "market intermediaries", "depositories", "rta"],
    "lad": ["lad", "legal", "advisory", "litigation"],
    "efd": ["efd", "enforcement", "fraud", "misappropriation"],
    "psd": ["psd", "payment", "systems", "clearing"],
    "ssld": ["ssld", "securities", "lending", "margin"],
    "rrd": ["rrd", "research", "regulatory", "standards"],
    "oiae": ["oiae", "internal", "audit", "compliance"],
    "gsd": ["gsd", "general", "secretarial", "corporate"],
    "itd": ["itd", "information", "technology", "systems"],
    "ivd": ["ivd", "investor", "education", "protection"],
    "isd": ["isd", "investor", "services", "support"],
    "och": ["och", "office", "chief", "head"],
    "vd": ["vd", "visitor", "governance"],
    "hrd": ["hrd", "human", "resources", "development"],
    "iidd": ["iidd", "international", "relations", "foreign"],
    "pacld": ["pacld", "public", "accounts", "committee"],
    "nism": ["nism", "national", "institution", "securities", "market"],
    "oia": ["oia", "office", "investor", "affairs"],
    "fpic": ["fpic", "foreign", "portfolio", "investors"],
    "fittcd": ["fittcd", "fixed", "income", "trading", "derivatives"],
    "fii": ["fii", "foreign", "institutional", "investors"],
    "smd": ["smd", "securities", "market", "regulation"],
    "smdrd": ["smdrd", "securities", "market", "regulation", "development"],
    "dnpd": ["dnpd", "depository", "national", "pension", "system"],
    "dms": ["dms", "depository", "market", "services"],
    "dsa": ["dsa", "depository", "services", "authority"],
    "dop": ["dop", "depository", "operations", "pension"],
    "dp": ["dp", "depository", "participant"],
    "se": ["se", "securities", "exchange"],
    "su": ["su", "stock", "exchange"],
    "pmd": ["pmd", "project", "management", "development"],
    "dil": ["dil", "depository", "infrastructure", "limit"],
    "mfd": ["mfd", "mutual", "fund", "department"],
    "rpm": ["rpm", "regulatory", "policy", "monitoring"],
    "df1": ["df1", "department", "finance", "1"],
    "df2": ["df2", "department", "finance", "2"],
    "cust": ["cust", "custodian", "services"],
    "iesd": ["iesd", "inspections", "enforcement", "support", "department"],
    "mapin": ["mapin", "market", "analysis", "policy", "intelligence"],
    "sbd": ["sbd", "securities", "board", "department"],
    "rta": ["rta", "registrar", "transfer", "agent"],
    "rtamb": ["rtamb", "registrar", "transfer", "agent", "mutual", "bonds"],
    "dra": ["dra", "depository", "regulatory", "authority"],
    "drmp": ["drmp", "depository", "regulatory", "monitoring", "pension"],
    "dmp": ["dmp", "depository", "monitoring", "pension"],
}


@dataclass
class EnhancedProcessedQuery:
    """Enhanced query processing result with confidence scores."""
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
    authority_confidence: Dict[str, float] = field(default_factory=dict)  # confidence scores
    detected_departments: List[str] = field(default_factory=list)  # detected departments
    intent: Optional[str] = None            # factual, conceptual, relationship, lookup
    negations: List[str] = field(default_factory=list)  # detected negations
    temporal_context: Optional[str] = None  # temporal information (e.g., "last 6 months")
    query_expansions: List[str] = field(default_factory=list)  # context-aware expansions


class EnhancedQueryPreprocessor:
    """Advanced query pre-processor with entity detection and intent classification."""
    
    def __init__(self):
        self._authority_patterns = self._build_authority_patterns()
        self._department_patterns = self._build_department_patterns()
    
    def _build_authority_patterns(self) -> Dict[str, List[re.Pattern]]:
        """Build regex patterns for authority detection."""
        patterns = {}
        for auth, keywords in _AUTHORITY_KEYWORDS.items():
            pattern_str = r"\b(" + "|".join(re.escape(kw) for kw in keywords) + r")\b"
            patterns[auth] = re.compile(pattern_str, re.IGNORECASE)
        return patterns
    
    def _build_department_patterns(self) -> Dict[str, List[re.Pattern]]:
        """Build regex patterns for department detection."""
        patterns = {}
        for dept, keywords in _DEPARTMENT_KEYWORDS.items():
            pattern_str = r"\b(" + "|".join(re.escape(kw) for kw in keywords) + r")\b"
            patterns[dept] = re.compile(pattern_str, re.IGNORECASE)
        return patterns
    
    def process(self, raw_query: str) -> EnhancedProcessedQuery:
        """Process query with advanced understanding."""
        normalised = self._normalise(raw_query)
        
        # Extract circular number
        match_text, circ_no = self._extract_circular_no(normalised)
        
        # Detect phrases
        phrases = self._detect_phrases(normalised)
        
        # Detect negations (before stop-word removal)
        negations = self._detect_negations(normalised)
        
        # Remove stop words (protect circular number and phrases)
        cleaned = self._remove_stop_words(normalised, protect=match_text)
        
        # Build synonyms
        synonyms = self._build_synonyms(normalised)
        flat_syns = [s for syns in synonyms.values() for s in syns]
        
        # Determine query type
        is_lookup = bool(circ_no) and self._is_pure_lookup(normalised, match_text)
        query_type = self._determine_query_type(normalised, circ_no, match_text)
        
        # Detect authorities with confidence scoring
        detected_authorities, authority_confidence = self._detect_authorities_with_confidence(normalised)
        
        # Detect departments
        detected_departments = self._detect_departments(normalised)
        
        # Determine intent
        intent = self._determine_intent(normalised, detected_authorities, detected_departments)
        
        # Detect temporal context
        temporal_context = self._detect_temporal_context(normalised)
        
        # Generate query expansions
        query_expansions = self._generate_query_expansions(normalised, detected_authorities, detected_departments)
        
        return EnhancedProcessedQuery(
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
            authority_confidence=authority_confidence,
            detected_departments=detected_departments,
            intent=intent,
            negations=negations,
            temporal_context=temporal_context,
            query_expansions=query_expansions,
        )
    
    def _normalise(self, text: str) -> str:
        """Lower-case and collapse whitespace."""
        return re.sub(r"\s+", " ", (text or "").lower().strip())
    
    def _extract_circular_no(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """Extract circular number with multiple pattern matching."""
        for rx in (_CODED_NO_RE, _DATE_SERIAL_RE, _NSE_CIRCULAR_RE, _NSE_CML_RE, _NSE_GENERIC_RE, _SAT_APPEAL_RE):
            for m in rx.finditer(text):
                candidate = m.group(0)
                if any(ch.isdigit() for ch in candidate):
                    if self._is_inspection_case_id(candidate) and not (self._contains_circular_marker(candidate) or self._is_sebi_circular_format(candidate) or self._is_sat_appeal_number(candidate)):
                        continue
                    return candidate, self.normalise_circular_no(candidate)
        
        m = _SAT_APPEAL_LABELLED_RE.search(text)
        if m and any(ch.isdigit() for ch in m.group(1)):
            candidate = m.group(1)
            return candidate, self.normalise_circular_no(candidate)
        
        m = _LABELLED_NO_RE.search(text)
        if m and any(ch.isdigit() for ch in m.group(1)):
            candidate = m.group(0)
            if self._is_inspection_case_id(candidate) and not (self._contains_circular_marker(candidate) or self._is_sebi_circular_format(candidate) or self._is_sat_appeal_number(candidate)):
                return None, None
            return candidate, self.normalise_circular_no(m.group(1))
        
        m = _PRE_STYLE_RE.search(text)
        if m:
            candidate = m.group(1)
            if any(ch.isalpha() for ch in candidate) and any(ch.isdigit() for ch in candidate):
                return candidate, self.normalise_circular_no(candidate)
        
        m = _PLAIN_NUMBER_RE.search(text)
        if m:
            candidate = m.group(1)
            if candidate.isdigit() and len(candidate) >= 4:
                if self._contains_inspection_case_id_pattern(text) or self._is_inspection_case_id(text):
                    return None, None
                return candidate, self.normalise_circular_no(candidate)
        
        return None, None
    
    @staticmethod
    def normalise_circular_no(value: str) -> str:
        """Canonical form for exact matching."""
        cleaned = str(value)
        cleaned = re.sub(r"\b(?:APPEAL\s+NO|AL\s+NO|NO|NUMBER|NUM|REF|REFERENCE)\s*[:.]?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bCIRCULAR\s+", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", "", cleaned.upper()).strip(".,;:()[]\"'")
        return cleaned
    
    def _is_inspection_case_id(self, candidate: str) -> bool:
        """Check if candidate is an inspection case ID."""
        if self._is_sat_appeal_number(candidate):
            return False
        if self._contains_circular_marker(candidate):
            return False
        if self._is_sebi_circular_format(candidate):
            return False
        if re.match(r'^i\s*/\s*\d+\s*/\s*\d+$', candidate.lower()):
            return True
        if '/I/' in candidate or '/i/' in candidate or candidate.startswith('i/'):
            if re.search(r'\d{4}[-_][A-Z]+[-_][A-Z]+\d?\s*/\s*I\s*/', candidate, re.IGNORECASE):
                return False
            return True
        if 'pod' in candidate.lower() or 'mrd' in candidate.lower():
            if re.search(r'\d{4}[-_][A-Z]+[-_][A-Z]+\d?\s*/\s*I\s*/', candidate, re.IGNORECASE):
                return False
            return True
        if candidate.startswith('ho/') or candidate.startswith('ho-'):
            if re.search(r'\d{4}[-_][A-Z]+[-_][A-Z]+\d?\s*/\s*I\s*/', candidate, re.IGNORECASE):
                return False
            return True
        return False
    
    @staticmethod
    def _contains_circular_marker(text: str) -> bool:
        """Check if text contains CIR/CML marker."""
        return 'cir' in text.lower() or 'cml' in text.lower()
    
    @staticmethod
    def _is_sebi_circular_format(candidate: str) -> bool:
        """Check if candidate matches SEBI circular format."""
        if not candidate.startswith('ho/'):
            return False
        if not re.search(r'\d{4}', candidate):
            return False
        if not re.search(r'\(\d+\)', candidate):
            return False
        if '/i/' not in candidate.lower():
            return False
        if not re.search(r'\d{4}[-_][a-z0-9]+[-_][a-z0-9]+\d?\s*/\s*i\s*/', candidate.lower()):
            return False
        return True
    
    @staticmethod
    def _is_sat_appeal_number(candidate: str) -> bool:
        """Check if candidate matches SAT appeal number format."""
        if re.match(r'^(al|appeal)\s*/\s*\d+\s*/\s*\d+$', candidate.lower()):
            return True
        return False
    
    @staticmethod
    def _contains_inspection_case_id_pattern(text: str) -> bool:
        """Check if text contains inspection case ID pattern."""
        if re.search(r'\(\d+\)', text):
            return True
        if '/I/' in text or '/i/' in text:
            return True
        if 'pod' in text.lower() or 'mrd' in text.lower():
            return True
        if text.startswith('ho/') or text.startswith('ho-'):
            return True
        return False
    
    @staticmethod
    def _is_pure_lookup(text: str, match_text: Optional[str]) -> bool:
        """Check if query is essentially just a lookup."""
        if not match_text:
            return False
        residual = text.replace(match_text, " ")
        tokens = re.findall(r"[a-z0-9]+", residual)
        content = [t for t in tokens if t not in _ENHANCED_LOOKUP_FILLER and t not in _ENHANCED_STOP_WORDS]
        return not content
    
    def _detect_phrases(self, text: str) -> List[str]:
        """Detect domain phrases in text."""
        found: List[str] = []
        for phrase in _ENHANCED_DOMAIN_PHRASES:
            if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text):
                found.append(phrase)
        return found
    
    def _detect_negations(self, text: str) -> List[str]:
        """Detect negation words in text."""
        found: List[str] = []
        for negation in _NEGATION_WORDS:
            if re.search(rf"(?<!\w){re.escape(negation)}(?!\w)", text):
                found.append(negation)
        return found
    
    def _detect_authorities_with_confidence(self, text: str) -> Tuple[List[str], Dict[str, float]]:
        """Detect authorities with confidence scoring."""
        authorities = []
        confidence = {}
        
        for auth, pattern in self._authority_patterns.items():
            matches = pattern.findall(text)
            if matches:
                authorities.append(auth.upper())
                # Confidence based on number of matches and phrase length
                confidence[auth.upper()] = min(1.0, len(matches) * 0.3 + 0.5)
        
        return authorities, confidence
    
    def _detect_departments(self, text: str) -> List[str]:
        """Detect departments mentioned in text."""
        departments = []
        for dept, pattern in self._department_patterns.items():
            matches = pattern.findall(text)
            if matches:
                departments.append(dept.upper())
        return departments
    
    def _determine_intent(self, text: str, authorities: List[str], departments: List[str]) -> Optional[str]:
        """Determine the intent of the query."""
        # Check for relationship query first
        for keyword in _RELATIONSHIP_KEYWORDS:
            if re.search(rf"(?<!\w){re.escape(keyword)}(?!\w)", text):
                return "relationship"
        
        # Check for lookup query
        if any(re.search(rf"(?<!\w)(circular|notice|ref)\s*(?:no\.?|number)?\s*[:\-]?\s*\d+", text, re.IGNORECASE) for _ in range(1)):
            return "lookup"
        
        # Check for factual query (specific question)
        if any(word in text for word in ["what", "how", "when", "where", "who", "why"]):
            if len(text.split()) <= 15:  # Short queries are often factual
                return "factual"
        
        # Check for conceptual query (broad topic)
        if len(text.split()) > 10:
            return "conceptual"
        
        # Default to conceptual
        return "conceptual"
    
    def _detect_temporal_context(self, text: str) -> Optional[str]:
        """Detect temporal context in text."""
        # Check for relative time periods
        temporal_patterns = [
            (r"last\s+(\d+)\s*(month|year|week|day)", "recent"),
            (r"past\s+(\d+)\s*(month|year|week|day)", "recent"),
            (r"previous\s+(\d+)\s*(month|year|week|day)", "previous"),
            (r"current\s+(month|year|week)", "current"),
            (r"next\s+(month|year|week)", "future"),
            (r"year\s+(\d{4})", "year"),
            (r"month\s+(\d+)", "month"),
        ]
        
        for pattern, temp_type in temporal_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return f"{temp_type}:{match.group(0)}"
        
        return None
    
    def _generate_query_expansions(self, text: str, authorities: List[str], departments: List[str]) -> List[str]:
        """Generate context-aware query expansions."""
        expansions = []
        
        # Add authority-specific expansions
        for auth in authorities:
            if auth == "NSE":
                expansions.extend(["stock exchange", "trading", "securities"])
            elif auth == "BSE":
                expansions.extend(["bombay stock", "trading", "securities"])
            elif auth == "SEBI":
                expansions.extend(["regulation", "compliance", "enforcement"])
            elif auth == "SAT":
                expansions.extend(["appeal", "review", "order"])
        
        # Add department-specific expansions
        for dept in departments:
            if "MRD" in dept:
                expansions.extend(["broker", "trading member", "market regulation"])
            elif "CFD" in dept:
                expansions.extend(["listing", "disclosure", "corporate finance"])
            elif "IMD" in dept:
                expansions.extend(["inspection", "enforcement", "investigation"])
            elif "EFD" in dept:
                expansions.extend(["fraud", "misappropriation", "enforcement"])
        
        # Remove duplicates while preserving order
        seen = set()
        unique_expansions = []
        for exp in expansions:
            if exp.lower() not in seen:
                seen.add(exp.lower())
                unique_expansions.append(exp)
        
        return unique_expansions
    
    def _remove_stop_words(self, text: str, protect: Optional[str] = None) -> str:
        """Remove stop words while preserving negations and relations."""
        protected = text
        placeholders: Dict[str, str] = {}
        
        if protect and protect in protected:
            ph = "__CIRCNO__"
            placeholders[ph] = protect
            protected = protected.replace(protect, ph)
        
        for i, phrase in enumerate(_ENHANCED_DOMAIN_PHRASES):
            pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"
            if re.search(pattern, protected):
                ph = f"__PHRASE{i}__"
                placeholders[ph] = phrase
                protected = re.sub(pattern, ph, protected)
        
        tokens = protected.split()
        kept = [t for t in tokens if t.strip(".,;:?!\"'()") not in _ENHANCED_STOP_WORDS]
        result = " ".join(kept)
        
        for ph, original in placeholders.items():
            result = result.replace(ph, original)
        
        return result.strip() or text
    
    def _build_synonyms(self, text: str) -> Dict[str, List[str]]:
        """Build synonym map for text."""
        found: Dict[str, List[str]] = {}
        for term, syns in _ENHANCED_SYNONYM_MAP.items():
            if re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", text):
                found[term] = syns
        return found
    
    def _determine_query_type(self, normalised: str, circ_no: Optional[str], match_text: Optional[str]) -> Optional[str]:
        """Determine the type of query."""
        # Check for relationship query
        for keyword in _RELATIONSHIP_KEYWORDS:
            if re.search(rf"(?<!\w){re.escape(keyword)}(?!\w)", normalised):
                return "relationship_query"
        
        if circ_no and match_text:
            if match_text.lower().startswith(("circular", "notice")):
                return "circular_lookup"
            return "circular_lookup"
        
        if "inspection" in normalised or "case" in normalised:
            return "inspection_lookup"
        
        return "general"