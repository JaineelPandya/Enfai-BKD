"""
app/services/search/query_expansion.py

Context-Aware Query Expansion for enhanced semantic search.

This module provides domain-specific query expansion with:
1. Regulatory thesaurus for SEBI/NSE/BSE/SAT terms
2. Entity recognition for companies, people, regulations
3. Query expansion with related concepts
4. Intent classification for better query understanding
"""

import re
import logging
from typing import Dict, Any, List, Optional, Set
from dataclasses import dataclass, field

from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class QueryExpansionResult:
    """Result of query expansion."""
    original_query: str
    expanded_queries: List[str] = field(default_factory=list)
    entities: Dict[str, Any] = field(default_factory=dict)
    intent: str = "UNKNOWN"
    classification: str = "GENERAL"
    keywords: List[str] = field(default_factory=list)


class RegulatoryThesaurus:
    """
    Domain-specific thesaurus for regulatory terms.
    
    Maps regulatory terms to their synonyms, related concepts, and
    expanded variations for better search recall.
    """
    
    # SEBI-related terms and their expansions
    SEBI_TERMS = {
        "sebi": ["sebi", "sebi ho", "sebi mrd", "sebi cfd", "sebi cfid", "sebi cdmrd", 
                 "sebi imd", "sebi afd", "sebi ddhs", "sebi depa", "sebi ead", "sebi qjc",
                 "sebi mirsd", "sebi lad", "sebi efd", "sebi psd", "sebi ssld", "sebi rrd",
                 "sebi oiae", "sebi gsd", "sebi itd", "sebi ivd", "sebi isd", "sebi och",
                 "sebi vd", "sebi hrd", "sebi iid", "sebi pacl", "sebi nism", "sebi oia",
                 "sebi fpic", "sebi fittc", "sebi fii", "sebi smd", "sebi smdrp", "sebi dnpd",
                 "sebi dms", "sebi dsa", "sebi dop", "sebi dp", "sebi se", "sebi su", "sebi pmd",
                 "sebi dil", "sebi mfd", "sebi rpm", "sebi df1", "sebi df2", "sebi cust",
                 "sebi iesd", "sebi mapin", "sebi sbd", "sebi rta", "sebi rtamb", "sebi dra",
                 "sebi drmp", "sebi dmp", "sebi -", "sebi_"],
        
        "insider trading": ["insider trading", "insider trading violation", "insider trading case",
                           "securities fraud", "market manipulation", "unpublished price sensitive information",
                           "upsi", "price sensitive information", "insider", "trading while in possession",
                           "tipper-tippee", "insider trading regulations"],
        
        "front running": ["front running", "front running violation", "front running case",
                         "pre-ordering", "front order", "front trade", "front execution",
                         "broker front running", "dealer front running"],
        
        "misuse": ["misuse", "misappropriation", "embezzlement", "fraud", "fraudulent",
                  "abuse", "misconduct", "unauthorized use", "improper use", "illegal use",
                  "corruption", "bribery", "kickback", "gratuity"],
        
        "manipulation": ["manipulation", "market manipulation", "price manipulation",
                        "artificial price", "false market", "deceptive practice",
                        "pump and dump", "poop and dump", "cornering the market",
                        "wash trade", "matched order", "pre-arranged trade"],
        
        "pump and dump": ["pump and dump", "poop and dump", "artificial inflation",
                         "price inflation", "false promotion", "misleading statement",
                         "false advertisement", "deceptive marketing"],
        
        "circular trading": ["circular trading", "round trip trade", "self-trade",
                            "pre-arranged trade", "matched order", "artificial volume",
                            "false trading", "deceptive trading"],
        
        "client funds": ["client funds", "client money", "client account", "client segregated funds",
                        "client trust funds", "client deposit", "client collateral"],
        
        "broker": ["broker", "broker-dealer", "securities broker", "stock broker", "trading broker",
                  "investment broker", "clearing broker", "executing broker", "introducing broker"],
        
        "depository": ["depository", "depository participant", "dp", "nsdl", "cdsl",
                      "central depository", "stock depository", "securities depository"],
        
        "kyc": ["kyc", "know your customer", "customer due diligence", "cdd", "aml",
               "anti-money laundering", "beneficial ownership", "identity verification",
               "address proof", "identity proof"],
        
        "aml": ["aml", "anti-money laundering", "money laundering", "combating financing of terrorism",
               "cft", "financial intelligence", "suspicious transaction report", "str",
               "currency transaction report", "ctr", "know your customer", "kyc"],
        
        "penalty": ["penalty", "monetary penalty", "fine", "sanction", "disciplinary action",
                   "cease and desist", "suspension", "revocation", "cancellation", "withholding",
                   "disqualification", "debarment", "reprimand", "censure"],
        
        "violation": ["violation", "breach", "non-compliance", "default", "offence", "offense",
                     "infraction", "transgression", "infringement", "contravention", "breach of",
                     "violation of", "non-adherence", "non-observance"],
        
        "securities": ["securities", "securities act", "securities law", "securities regulations",
                      "equity shares", "debentures", "bonds", "derivatives", "mutual funds",
                      "exchange traded funds", "reit", "invit", "american depositary receipt",
                      "global depositary receipt", "equity", "debt", "hybrid"],
        
        "mutual fund": ["mutual fund", "mutual funds", "scheme", "fund", "asset management company",
                       "amc", "trustee", "board of trustees", "fund manager", "portfolio manager",
                       "schem", "mutual fund scheme", "open ended scheme", "close ended scheme"],
        
        "derivative": ["derivative", "derivatives", "futures", "options", "forward", "swap",
                      "currency derivative", "stock derivative", "commodity derivative",
                      "interest rate derivative", "credit derivative", "derivative contract"],
        
        "margin": ["margin", "margin requirement", "margin call", "initial margin", "maintenance margin",
                  "variation margin", "collateral", "securities margin", "cash margin", "margin trading"],
        
        "kyc": ["kyc", "know your customer", "customer due diligence", "cdd", "aml",
               "anti-money laundering", "beneficial ownership", "identity verification",
               "address proof", "identity proof"],
        
        "sebi act": ["sebi act", "sebi act 1992", "securities and exchange board of india act",
                    "sebi legislation", "sebi regulations", "sebi byelaws"],
        
        "substantial acquisition": ["substantial acquisition", "substantial acquisition of shares",
                                   "sast", "takeover", "open offer", "acquisition", "control",
                                   "substantial control", "control under sebi (sast) regulations"],
        
        "sast": ["sast", "substantial acquisition of shares", "takeover", "open offer",
                "acquisition", "control", "substantial control", "sebi (sast) regulations"],
        
        "takeover": ["takeover", "substantial acquisition", "sast", "open offer", "acquisition",
                    "control", "substantial control", "sebi (sast) regulations"],
        
        "open offer": ["open offer", "substantial acquisition", "sast", "takeover", "acquisition",
                      "control", "substantial control", "sebi (sast) regulations"],
        
        "ipo": ["ipo", "initial public offer", "initial public offering", "public issue",
               "public offering", "equity issue", "debt issue", "preferential issue",
               "qualified institutional placement", "qip", "rights issue", "bonus issue"],
        
        "fpo": ["fpo", "follow-on public offer", "follow-on public offering", "public issue",
               "public offering", "equity issue", "debt issue"],
        
        "privatization": ["privatization", "privatisation", "government company", "public sector",
                         "central government", "state government", "government ownership"],
        
        "listing": ["listing", "list", "listed", "unlisted", "stock exchange", "equity listing",
                   "debt listing", "continuous listing", "suspension of listing", "delisting",
                   "voluntary delisting", "compulsory delisting", "listing agreement"],
        
        "delisting": ["delisting", "delist", "delisted", "voluntary delisting", "compulsory delisting",
                     "suspension of listing", "removal from list", "unlisted"],
        
        "corporate action": ["corporate action", "corporate actions", "bonus issue", "split",
                            "merger", "amalgamation", "acquisition", "demerger", "spin-off",
                            "equity restructuring", "debt restructuring", "corporate restructuring"],
        
        "dividend": ["dividend", "dividends", "interim dividend", "final dividend", "special dividend",
                    "ordinary dividend", "cash dividend", "stock dividend", "dividend payout",
                    "dividend declaration", "dividend payment"],
        
        "board meeting": ["board meeting", "board meeting minutes", "board resolution", "board",
                         "board of directors", "bod", "directors", "board meeting notice",
                         "board meeting agenda", "board meeting resolution"],
        
        "shareholder": ["shareholder", "shareholders", "member", "members", "equity holder",
                       "equity holders", "stockholder", "stockholders", "investor", "investors"],
        
        "agm": ["agm", "annual general meeting", "annual general meeting notice", "annual general meeting minutes",
               "annual general meeting resolution", "annual meeting", "yearly meeting"],
        
        "egm": ["egm", "extraordinary general meeting", "extraordinary general meeting notice",
               "extraordinary general meeting minutes", "extraordinary general meeting resolution",
               "special meeting", "ad hoc meeting"],
        
        "audit": ["audit", "auditor", "auditors", "audit committee", "internal auditor",
                 "external auditor", "statutory auditor", "audit report", "audit findings",
                 "audit opinion", "qualified opinion", "adverse opinion", "disclaimer opinion"],
        
        "financial statement": ["financial statement", "financial statements", "balance sheet",
                               "profit and loss", "cash flow", "statement of comprehensive income",
                               "statement of changes in equity", "notes to accounts", "financials"],
        
        "compliance": ["compliance", "comply", "complied", "compliance officer", "compliance department",
                      "regulatory compliance", "legal compliance", "statutory compliance",
                      "non-compliance", "non-comply", "non-compliance"],
        
        "secretary": ["secretary", "company secretary", "cs", "secretarial", "secretarial audit",
                     "secretarial compliance", "secretarial report", "secretary in whole time capacity",
                     "key managerial personnel", "kmp"],
        
        "disclosure": ["disclosure", "disclose", "disclosed", "disclosure requirements",
                      "disclosure norms", "disclosure policy", "continuous disclosure",
                      "periodic disclosure", "immediate disclosure", "material information"],
        
        "material information": ["material information", "material fact", "material event",
                                "material change", "material development", "price sensitive information",
                                "unpublished price sensitive information", "upsi"],
        
        " insider": [" insider", " insider trading", " insider violation", " insider case",
                    "securities fraud", "market manipulation", "unpublished price sensitive information",
                    "upsi", "price sensitive information", "trading while in possession",
                    "tipper-tippee", "insider trading regulations"],
        
        "promoter": ["promoter", "promoters", "promoter group", "promoter shareholding",
                    "promoter contribution", "promoter transfer", "promoter pledge",
                    "promoter pledge of shares", "promoter entity"],
        
        "director": ["director", "directors", "board of directors", "bod", "independent director",
                    "independent directors", "non-executive director", "non-executive directors",
                    "executive director", "executive directors", "whole time director",
                    "whole time directors", "managing director", "managing directors"],
        
        "audit committee": ["audit committee", "audit committee members", "audit committee report",
                           "audit committee meeting", "audit committee resolution", "board audit committee",
                           "bac", "audit committee functions", "audit committee responsibilities"],
        
        "nomination and remuneration committee": ["nomination and remuneration committee", "nrc",
                                                  "nomination committee", "remuneration committee",
                                                  "nomination and remuneration committee members",
                                                  "board nomination committee"],
        
        "stakeholder relationship committee": ["stakeholder relationship committee", "src",
                                              "shareholder relationship committee", "stakeholder relationship committee members"],
        
        "corporate social responsibility": ["corporate social responsibility", "csr", "csr policy",
                                           "csr activities", "csr spending", "corporate social responsibility report"],
        
        "risk management committee": ["risk management committee", "rmc", "risk committee",
                                     "risk management committee members", "board risk committee"],
        
        "internal auditor": ["internal auditor", "internal auditors", "internal audit",
                            "internal audit report", "internal audit findings", "internal audit opinion"],
        
        "secretarial audit": ["secretarial audit", "secretarial auditor", "secretarial audit report",
                             "secretarial compliance", "secretarial audit opinion"],
        
        "whistleblower": ["whistleblower", "whistleblower mechanism", "whistleblower policy",
                         "whistleblower complaint", "whistleblower channel", "whistleblower system",
                         "vigilante mechanism", "vigilante system"],
        
        "code of conduct": ["code of conduct", "code of ethics", "code of behavior", "ethics policy",
                           "conduct policy", "behavior policy", "ethics code", "conduct code"],
        
        "code of fair disclosure": ["code of fair disclosure", "code of disclosure", "fair disclosure policy",
                                   "disclosure policy", "continuous disclosure policy"],
        
        "insider list": ["insider list", "insider register", "insider register", "insider list",
                        "insider trading list", "insider trading register", "insider trading list"],
        
        "sebi ( Insider Trading ) regulations": ["sebi (insider trading) regulations", "sebi (it) regulations",
                                                "insider trading regulations", "sebi insider trading regulations",
                                                "sebi (insider trading) regulations 1992"],
        
        "sebi (sast) regulations": ["sebi (sast) regulations", "sebi (substantial acquisition of shares) regulations",
                                   "sast regulations", "sebi sast regulations", "sebi (sast) regulations 2011"],
        
        "sebi (mtia) regulations": ["sebi (mtia) regulations", "sebi (market manipulation) regulations",
                                   "mtia regulations", "sebi mtia regulations", "market manipulation regulations"],
        
        "sebi (fd) regulations": ["sebi (fd) regulations", "sebi (fraud) regulations", "fd regulations",
                                 "sebi fd regulations", "fraud regulations", "sebi (fraud) regulations 2015"],
        
        "sebi (cmt) regulations": ["sebi (cmt) regulations", "sebi (collateral management) regulations",
                                  "cmt regulations", "sebi cmt regulations", "collateral management regulations"],
        
        "sebi (csm) regulations": ["sebi (csm) regulations", "sebi (clearing and settlement) regulations",
                                  "csm regulations", "sebi csm regulations", "clearing and settlement regulations"],
        
        "sebi (cml) regulations": ["sebi (cml) regulations", "sebi (custodian of securities) regulations",
                                  "cml regulations", "sebi cml regulations", "custodian of securities regulations"],
        
        "sebi (cdsl) regulations": ["sebi (cdsl) regulations", "sebi (central depository) regulations",
                                   "cdsl regulations", "sebi cdsl regulations", "central depository regulations"],
        
        "sebi (nsdl) regulations": ["sebi (nsdl) regulations", "sebi (national depository) regulations",
                                   "nsdl regulations", "sebi nsdl regulations", "national depository regulations"],
        
        "sebi (reit) regulations": ["sebi (reit) regulations", "sebi (real estate investment trust) regulations",
                                   "reit regulations", "sebi reit regulations", "real estate investment trust regulations"],
        
        "sebi (invit) regulations": ["sebi (invit) regulations", "sebi (infrastructure investment trust) regulations",
                                    "invit regulations", "sebi invit regulations", "infrastructure investment trust regulations"],
        
        "sebi (mutual fund) regulations": ["sebi (mutual fund) regulations", "sebi (mf) regulations",
                                          "mutual fund regulations", "sebi mutual fund regulations",
                                          "sebi (mutual fund) regulations 1996"],
        
        "sebi (portfolio manager) regulations": ["sebi (portfolio manager) regulations", "sebi (pm) regulations",
                                                "portfolio manager regulations", "sebi portfolio manager regulations",
                                                "sebi (portfolio manager) regulations 1993"],
        
        "sebi (stock broker) regulations": ["sebi (stock broker) regulations", "sebi (sb) regulations",
                                           "stock broker regulations", "sebi stock broker regulations",
                                           "sebi (stock broker) regulations 1992"],
        
        "sebi (sub-broker) regulations": ["sebi (sub-broker) regulations", "sebi (sb) regulations",
                                         "sub-broker regulations", "sebi sub-broker regulations",
                                         "sebi (sub-broker) regulations 1992"],
        
        "sebi (depository) regulations": ["sebi (depository) regulations", "sebi (dp) regulations",
                                         "depository regulations", "sebi depository regulations",
                                         "sebi (depository) regulations 1996"],
        
        "sebi (kyc) regulations": ["sebi (kyc) regulations", "sebi (kyc) regulations 2016",
                                  "kyc regulations", "sebi kyc regulations", "know your customer regulations"],
        
        "sebi (aml) regulations": ["sebi (aml) regulations", "sebi (aml) regulations 2016",
                                  "aml regulations", "sebi aml regulations", "anti-money laundering regulations"],
        
        "sebi (ipo) regulations": ["sebi (ipo) regulations", "sebi (ip) regulations", "ipo regulations",
                                  "sebi ipo regulations", "initial public offering regulations"],
        
        "sebi (fpo) regulations": ["sebi (fpo) regulations", "sebi (fp) regulations", "fpo regulations",
                                  "sebi fpo regulations", "follow-on public offering regulations"],
        
        "sebi (delisting) regulations": ["sebi (delisting) regulations", "sebi (dl) regulations",
                                        "delisting regulations", "sebi delisting regulations",
                                        "sebi (delisting) regulations 2003"],
        
        "sebi (circular) regulations": ["sebi (circular) regulations", "sebi (circular) regulations 2015",
                                       "circular regulations", "sebi circular regulations",
                                       "sebi circular regulations"],
        
        "sebi (byelaws)": ["sebi (byelaws)", "sebi byelaws", "byelaws", "sebi byelaws",
                          "sebi (byelaws) 2015"],
    }
    
    # NSE-related terms and their expansions
    NSE_TERMS = {
        "nse": ["nse", "nseindia", "nse india", "national stock exchange", "national stock exchange of india",
               "nse eq", "nse nf", "nse bn", "nse fn", "nse cm", "nse fo", "nse cd", "nse mx"],
        
        "bse": ["bse", "bseindia", "bse india", "bombay stock exchange", "bombay stock exchange of india",
               "bse sn", "bse cn", "bse fn", "bse cm", "bse fo", "bse cd", "bse mx", "bse 500", "bse sensex"],
        
        "equity": ["equity", "equities", "share", "shares", "stock", "stocks", "common stock", "ordinary shares",
                  "preferred shares", "preferred stock", "common shares", "equity share", "equity shares"],
        
        "derivative": ["derivative", "derivatives", "futures", "options", "forward", "swap",
                      "currency derivative", "stock derivative", "commodity derivative",
                      "interest rate derivative", "credit derivative", "derivative contract"],
        
        "futures": ["futures", "future", "futures contract", "futures trading", "futures market",
                   "futures contract", "futures trade", "futures instrument"],
        
        "options": ["options", "option", "options contract", "options trading", "options market",
                   "call option", "put option", "options contract", "options trade", "options instrument"],
        
        "spot": ["spot", "spot market", "spot trading", "spot contract", "spot instrument",
                "spot price", "spot rate", "spot transaction"],
        
        "margin": ["margin", "margin requirement", "margin call", "initial margin", "maintenance margin",
                  "variation margin", "collateral", "securities margin", "cash margin", "margin trading"],
        
        "clearing": ["clearing", "clearer", "clearing house", "clearing corporation", "clearing member",
                    "clearing bank", "clearing agency", "clearing system", "clearing process",
                    "clearing operation", "clearing instruction", "clearing trade"],
        
        "settlement": ["settlement", "settlement cycle", "settlement period", "settlement day",
                      "settlement instruction", "settlement trade", "settlement process",
                      "settlement system", "settlement agency", "settlement member"],
        
        "trading": ["trading", "trader", "trading member", "trading account", "trading platform",
                   "trading system", "trading interface", "trading terminal", "trading software",
                   "trading algorithm", "trading strategy", "trading instruction"],
        
        "listing": ["listing", "list", "listed", "unlisted", "stock exchange", "equity listing",
                   "debt listing", "continuous listing", "suspension of listing", "delisting",
                   "voluntary delisting", "compulsory delisting", "listing agreement"],
        
        "delisting": ["delisting", "delist", "delisted", "voluntary delisting", "compulsory delisting",
                     "suspension of listing", "removal from list", "unlisted"],
        
        "corporate action": ["corporate action", "corporate actions", "bonus issue", "split",
                            "merger", "amalgamation", "acquisition", "demerger", "spin-off",
                            "equity restructuring", "debt restructuring", "corporate restructuring"],
        
        "dividend": ["dividend", "dividends", "interim dividend", "final dividend", "special dividend",
                    "ordinary dividend", "cash dividend", "stock dividend", "dividend payout",
                    "dividend declaration", "dividend payment"],
        
        "board meeting": ["board meeting", "board meeting minutes", "board resolution", "board",
                         "board of directors", "bod", "directors", "board meeting notice",
                         "board meeting agenda", "board meeting resolution"],
        
        "shareholder": ["shareholder", "shareholders", "member", "members", "equity holder",
                       "equity holders", "stockholder", "stockholders", "investor", "investors"],
        
        "agm": ["agm", "annual general meeting", "annual general meeting notice", "annual general meeting minutes",
               "annual general meeting resolution", "annual meeting", "yearly meeting"],
        
        "egm": ["egm", "extraordinary general meeting", "extraordinary general meeting notice",
               "extraordinary general meeting minutes", "extraordinary general meeting resolution",
               "special meeting", "ad hoc meeting"],
        
        "audit": ["audit", "auditor", "auditors", "audit committee", "internal auditor",
                 "external auditor", "statutory auditor", "audit report", "audit findings",
                 "audit opinion", "qualified opinion", "adverse opinion", "disclaimer opinion"],
        
        "financial statement": ["financial statement", "financial statements", "balance sheet",
                               "profit and loss", "cash flow", "statement of comprehensive income",
                               "statement of changes in equity", "notes to accounts", "financials"],
        
        "compliance": ["compliance", "comply", "complied", "compliance officer", "compliance department",
                      "regulatory compliance", "legal compliance", "statutory compliance",
                      "non-compliance", "non-comply", "non-compliance"],
        
        "secretary": ["secretary", "company secretary", "cs", "secretarial", "secretarial audit",
                     "secretarial compliance", "secretarial report", "secretary in whole time capacity",
                     "key managerial personnel", "kmp"],
        
        "disclosure": ["disclosure", "disclose", "disclosed", "disclosure requirements",
                      "disclosure norms", "disclosure policy", "continuous disclosure",
                      "periodic disclosure", "immediate disclosure", "material information"],
        
        "material information": ["material information", "material fact", "material event",
                                "material change", "material development", "price sensitive information",
                                "unpublished price sensitive information", "upsi"],
        
        "promoter": ["promoter", "promoters", "promoter group", "promoter shareholding",
                    "promoter contribution", "promoter transfer", "promoter pledge",
                    "promoter pledge of shares", "promoter entity"],
        
        "director": ["director", "directors", "board of directors", "bod", "independent director",
                    "independent directors", "non-executive director", "non-executive directors",
                    "executive director", "executive directors", "whole time director",
                    "whole time directors", "managing director", "managing directors"],
        
        "audit committee": ["audit committee", "audit committee members", "audit committee report",
                           "audit committee meeting", "audit committee resolution", "board audit committee",
                           "bac", "audit committee functions", "audit committee responsibilities"],
        
        "nomination and remuneration committee": ["nomination and remuneration committee", "nrc",
                                                  "nomination committee", "remuneration committee",
                                                  "nomination and remuneration committee members",
                                                  "board nomination committee"],
        
        "stakeholder relationship committee": ["stakeholder relationship committee", "src",
                                              "shareholder relationship committee", "stakeholder relationship committee members"],
        
        "corporate social responsibility": ["corporate social responsibility", "csr", "csr policy",
                                           "csr activities", "csr spending", "corporate social responsibility report"],
        
        "risk management committee": ["risk management committee", "rmc", "risk committee",
                                     "risk management committee members", "board risk committee"],
        
        "internal auditor": ["internal auditor", "internal auditors", "internal audit",
                            "internal audit report", "internal audit findings", "internal audit opinion"],
        
        "secretarial audit": ["secretarial audit", "secretarial auditor", "secretarial audit report",
                             "secretarial compliance", "secretarial audit opinion"],
        
        "whistleblower": ["whistleblower", "whistleblower mechanism", "whistleblower policy",
                         "whistleblower complaint", "whistleblower channel", "whistleblower system",
                         "vigilante mechanism", "vigilante system"],
        
        "code of conduct": ["code of conduct", "code of ethics", "code of behavior", "ethics policy",
                           "conduct policy", "behavior policy", "ethics code", "conduct code"],
        
        "code of fair disclosure": ["code of fair disclosure", "code of disclosure", "fair disclosure policy",
                                   "disclosure policy", "continuous disclosure policy"],
        
        "insider list": ["insider list", "insider register", "insider register", "insider list",
                        "insider trading list", "insider trading register", "insider trading list"],
    }
    
    # SAT-related terms and their expansions
    SAT_TERMS = {
        "sat": ["sat", "sebi apt", "sebi appellate tribunal", "appellate tribunal",
               "sebi (apt)", "sebi appellate tribunal", "appellate tribunal for sebi",
               "sebi sat", "sat sebi", "sebi appeal", "sebi appeals"],
        
        "appeal": ["appeal", "appeals", "appellant", "appellee", "appeal order",
                  "appeal decision", "appeal ruling", "appeal judgment", "appeal verdict",
                  "appeal decision", "appeal order", "appeal judgment"],
        
        "order": ["order", "orders", "order dated", "order no", "order number",
                 "order date", "order issued", "order passed", "order made",
                 "order directed", "order commanded", "order instructed"],
        
        "penalty": ["penalty", "monetary penalty", "fine", "sanction", "disciplinary action",
                   "cease and desist", "suspension", "revocation", "cancellation", "withholding",
                   "disqualification", "debarment", "reprimand", "censure"],
        
        "violation": ["violation", "breach", "non-compliance", "default", "offence", "offense",
                     "infraction", "transgression", "infringement", "contravention", "breach of",
                     "violation of", "non-adherence", "non-observance"],
        
        "sebi": ["sebi", "sebi ho", "sebi mrd", "sebi cfd", "sebi cfid", "sebi cdmrd",
                 "sebi imd", "sebi afd", "sebi ddhs", "sebi depa", "sebi ead", "sebi qjc",
                 "sebi mirsd", "sebi lad", "sebi efd", "sebi psd", "sebi ssld", "sebi rrd",
                 "sebi oiae", "sebi gsd", "sebi itd", "sebi ivd", "sebi isd", "sebi och",
                 "sebi vd", "sebi hrd", "sebi iid", "sebi pacl", "sebi nism", "sebi oia",
                 "sebi fpic", "sebi fittc", "sebi fii", "sebi smd", "sebi smdrp", "sebi dnpd",
                 "sebi dms", "sebi dsa", "sebi dop", "sebi dp", "sebi se", "sebi su", "sebi pmd",
                 "sebi dil", "sebi mfd", "sebi rpm", "sebi df1", "sebi df2", "sebi cust",
                 "sebi iesd", "sebi mapin", "sebi sbd", "sebi rta", "sebi rtamb", "sebi dra",
                 "sebi drmp", "sebi dmp", "sebi -", "sebi_"],
    }
    
    def __init__(self):
        """Initialize the regulatory thesaurus."""
        self.all_terms = {}
        self.all_terms.update(self.SEBI_TERMS)
        self.all_terms.update(self.NSE_TERMS)
        self.all_terms.update(self.SAT_TERMS)
        
        # Build reverse lookup for faster matching
        self.term_to_category = {}
        for category, terms in self.all_terms.items():
            for term in terms:
                self.term_to_category[term.lower()] = category
        
        logger.info(f"RegulatoryThesaurus initialized with {len(self.all_terms)} categories")
    
    def get_expansions(self, term: str) -> List[str]:
        """
        Get all expansions for a given term.
        
        Args:
            term: Input term
            
        Returns:
            List of expanded terms including the original
        """
        term_lower = term.lower().strip()
        
        # Direct lookup
        if term_lower in self.term_to_category:
            category = self.term_to_category[term_lower]
            return self.all_terms.get(category, [term])
        
        # Partial match
        for category, terms in self.all_terms.items():
            for t in terms:
                if term_lower in t or t in term_lower:
                    return self.all_terms.get(category, [term])
        
        return [term]
    
    def expand_query(self, query: str) -> List[str]:
        """
        Expand a query using the thesaurus.
        
        Args:
            query: Input query
            
        Returns:
            List of expanded queries
        """
        words = query.split()
        expanded_queries = [query]
        
        # Try to find multi-word phrases first
        for i in range(len(words)):
            for j in range(i + 1, min(i + 4, len(words) + 1)):
                phrase = " ".join(words[i:j])
                expansions = self.get_expansions(phrase)
                
                if expansions != [phrase]:
                    # Replace the phrase with each expansion
                    for expansion in expansions:
                        if expansion != phrase:
                            new_query = query.replace(phrase, expansion)
                            if new_query not in expanded_queries:
                                expanded_queries.append(new_query)
        
        # Also expand single words
        for i, word in enumerate(words):
            expansions = self.get_expansions(word)
            
            if expansions != [word]:
                for expansion in expansions:
                    if expansion != word:
                        new_words = words.copy()
                        new_words[i] = expansion
                        new_query = " ".join(new_words)
                        if new_query not in expanded_queries:
                            expanded_queries.append(new_query)
        
        return expanded_queries[:10]  # Limit to 10 expanded queries


class EntityRecognizer:
    """
    Entity recognition for regulatory documents.
    
    Identifies and extracts:
    - Circular numbers
    - Company names
    - People names
    - Dates
    - Monetary amounts
    - Percentages
    """
    
    # Circular number patterns
    CIRCULAR_PATTERNS = [
        # SEBI patterns
        r"(?i)\bSEBI\s*/\s*HO\s*/\s*(?:MRD|CFD|CFID|CDMRD|IMD|AFD|DDHS|DEPA|EAD|QJC|MIRSD|LAD|EFD|PSD|SSLD|RRD|OIAE|GSD|ITD|IVD|ISD|OCH|VD|HRD|IID|PACL|NISM|OIA|FPIC|FITTC|FII|SMD|SMDRP|DNPD|DMS|DSA|DOP|DP|SE|SU|PMD|DIL|MFD|RPM|DF1|DF2|CUST|IESD|MAPIN|SBD|RTA|RTAMB|DRA|DRMP|DMP)\s*[/\-_]\s*[A-Za-z0-9/&\-_().\s]+[0-9]+[A-Za-z0-9/&\-_().]*",
        r"(?i)\bHO\s*/\s*\d+\s*/\s*\d+\s*/\s*\d+(?:\(\d+\))?\d{4}[-_]\s*(?:MRD|CFD|CFID|CDMRD|IMD|AFD|DDHS|DEPA|EAD|QJC|MIRSD|LAD|EFD|PSD|SSLD|RRD|OIAE|GSD|ITD|IVD|ISD|OCH|VD|HRD|IID|PACL|NISM|OIA|FPIC|FITTC|FII|SMD|SMDRP|DNPD|DMS|DSA|DOP|DP|SE|SU|PMD|DIL|MFD|RPM|DF1|DF2|CUST|IESD|MAPIN|SBD|RTA|RTAMB|DRA|DRMP|DMP)\s*[-_]\s*POD\d?\s*/\s*I\s*/\s*\d+\s*/\s*\d+",
        
        # NSE patterns
        r"(?i)\bNSE\s*/\s*CML\s*/\s*\d+",
        r"(?i)\bNCL\s*/\s*[A-Z]+\s*/\s*\d+",
        
        # BSE patterns
        r"(?i)\bBSE\s*/\s*CIR\s*/\s*\d{4}\s*/\s*\d+",
        
        # SAT patterns
        r"(?i)\bSEBI\s*-\s*\d+\s*/\s*\d+",
        r"(?i)\bAL\s*/\s*\d+\s*/\s*\d+",
        r"(?i)\bAPPEAL\s*/\s*\d+\s*/\s*\d+",
    ]
    
    # Date patterns
    DATE_PATTERNS = [
        r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}",
        r"\d{4}[-/]\d{1,2}[-/]\d{1,2}",
        r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}",
        r"\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}",
    ]
    
    # Monetary amount patterns
    MONETARY_PATTERNS = [
        r"Rs\.\s*\d+[,.\d]*",
        r"₹\s*\d+[,.\d]*",
        r"\$\s*\d+[,.\d]*",
        r"\d+[,.\d]+\s*(?:Rs|INR|USD|USD)",
        r"\d+[,.\d]+\s*(?:crore|lakh|thousand|million|billion)",
    ]
    
    # Percentage patterns
    PERCENTAGE_PATTERNS = [
        r"\d+\.?\d*\s*%",
        r"percent\s+\d+\.?\d*",
        r"percentage\s+\d+\.?\d*",
    ]
    
    def __init__(self):
        """Initialize the entity recognizer."""
        self.compiled_patterns = {}
        
        for name, patterns in [
            ("circular", self.CIRCULAR_PATTERNS),
            ("date", self.DATE_PATTERNS),
            ("monetary", self.MONETARY_PATTERNS),
            ("percentage", self.PERCENTAGE_PATTERNS),
        ]:
            self.compiled_patterns[name] = [re.compile(p) for p in patterns]
        
        logger.info("EntityRecognizer initialized")
    
    def recognize(self, text: str) -> Dict[str, Any]:
        """
        Recognize entities in text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with recognized entities
        """
        entities = {
            "circulars": [],
            "dates": [],
            "monetary": [],
            "percentages": [],
        }
        
        for name, patterns in self.compiled_patterns.items():
            for pattern in patterns:
                matches = pattern.findall(text)
                entities[name].extend(matches)
        
        # Remove duplicates while preserving order
        for key in entities:
            seen = set()
            unique = []
            for item in entities[key]:
                item_str = str(item)
                if item_str not in seen:
                    seen.add(item_str)
                    unique.append(item)
            entities[key] = unique
        
        return entities


class QueryIntentClassifier:
    """
    Classify query intent for better search routing.
    
    Intents:
    - INFO: General information seeking
    - COMPLIANCE: Compliance checking
    - CLARIFICATION: Clarification seeking
    - EXAMPLE: Example seeking
    """
    
    INTENT_PATTERNS = {
        "INFO": [
            r"what is",
            r"define",
            r"meaning",
            r"explain",
            r"describe",
            r"overview",
            r"summary",
            r"about",
        ],
        "COMPLIANCE": [
            r"comply",
            r"compliance",
            r"requirement",
            r"mandatory",
            r"shall",
            r"must",
            r"obligation",
            r"duty",
            r"liability",
            r"penalty",
            r"violation",
            r"breach",
        ],
        "CLARIFICATION": [
            r"clarify",
            r"clarification",
            r"meaning",
            r"interpret",
            r"interpretation",
            r"understand",
            r"understanding",
            r"whether",
            r"if",
            r"when",
            r"how",
            r"what",
        ],
        "EXAMPLE": [
            r"example",
            r"example of",
            r"case",
            r"case study",
            r"scenario",
            r"situation",
            r"instance",
            r"illustration",
        ],
    }
    
    def __init__(self):
        """Initialize the intent classifier."""
        self.compiled_patterns = {}
        for intent, patterns in self.INTENT_PATTERNS.items():
            self.compiled_patterns[intent] = [re.compile(p, re.IGNORECASE) for p in patterns]
        
        logger.info("QueryIntentClassifier initialized")
    
    def classify(self, query: str) -> str:
        """
        Classify query intent.
        
        Args:
            query: Input query
            
        Returns:
            Classified intent
        """
        query_lower = query.lower()
        
        # Score each intent
        scores = {}
        for intent, patterns in self.compiled_patterns.items():
            score = sum(1 for p in patterns if p.search(query_lower))
            scores[intent] = score
        
        # Return intent with highest score
        if scores:
            return max(scores, key=scores.get)
        
        return "INFO"


class QueryClassification:
    """
    Classify query type for better search routing.
    
    Classifications:
    - CIRCULAR_SPECIFIC: Query about a specific circular
    - TOPIC_GENERAL: General topic query
    - DATE_RANGE: Date range query
    - ENTITY_SPECIFIC: Query about a specific entity
    """
    
    CIRCULAR_INDICATORS = [
        r"sebi\s*/",
        r"ho\s*/",
        r"nse\s*/",
        r"bse\s*/",
        r"sat\s*/",
        r"appeal\s*/",
        r"order\s*/",
        r"circular\s*\d",
        r"no\.\s*\d",
        r"no\s*\d",
    ]
    
    DATE_INDICATORS = [
        r"from\s+\d",
        r"to\s+\d",
        r"between",
        r"during",
        r"in\s+\d{4}",
        r"year\s+\d",
        r"quarter\s+\d",
        r"month\s+\d",
        r"date\s+\d",
    ]
    
    ENTITY_INDICATORS = [
        r"company\s+\w",
        r"firm\s+\w",
        r"organization\s+\w",
        r"corporation\s+\w",
        r"inc\s*\.",
        r"ltd\s*\.",
        r"pvt\s*\.",
        r"private\s+\w",
        r"public\s+\w",
    ]
    
    def __init__(self):
        """Initialize the query classifier."""
        self.circular_patterns = [re.compile(p, re.IGNORECASE) for p in self.CIRCULAR_INDICATORS]
        self.date_patterns = [re.compile(p, re.IGNORECASE) for p in self.DATE_INDICATORS]
        self.entity_patterns = [re.compile(p, re.IGNORECASE) for p in self.ENTITY_INDICATORS]
        
        logger.info("QueryClassification initialized")
    
    def classify(self, query: str) -> str:
        """
        Classify query type.
        
        Args:
            query: Input query
            
        Returns:
            Classified query type
        """
        # Check for circular indicators
        if any(p.search(query) for p in self.circular_patterns):
            return "CIRCULAR_SPECIFIC"
        
        # Check for date indicators
        if any(p.search(query) for p in self.date_patterns):
            return "DATE_RANGE"
        
        # Check for entity indicators
        if any(p.search(query) for p in self.entity_patterns):
            return "ENTITY_SPECIFIC"
        
        return "TOPIC_GENERAL"


class QueryExpansionService:
    """
    Main query expansion service.
    
    Combines:
    - Regulatory thesaurus expansion
    - Entity recognition
    - Intent classification
    - Query classification
    """
    
    def __init__(self):
        """Initialize the query expansion service."""
        self.thesaurus = RegulatoryThesaurus()
        self.entity_recognizer = EntityRecognizer()
        self.intent_classifier = QueryIntentClassifier()
        self.query_classifier = QueryClassification()
        
        logger.info("QueryExpansionService initialized")
    
    def expand(self, query: str) -> QueryExpansionResult:
        """
        Expand a query with all available techniques.
        
        Args:
            query: Input query
            
        Returns:
            QueryExpansionResult with expanded queries and metadata
        """
        result = QueryExpansionResult(original_query=query)
        
        # Classify query
        result.intent = self.intent_classifier.classify(query)
        result.classification = self.query_classifier.classify(query)
        
        # Extract entities
        entities = self.entity_recognizer.recognize(query)
        result.entities = entities
        
        # Extract keywords
        words = query.split()
        result.keywords = [w.strip(",.;:!?") for w in words if len(w) > 2]
        
        # Expand using thesaurus
        expanded_queries = self.thesaurus.expand_query(query)
        result.expanded_queries = expanded_queries
        
        # Add original query to expanded queries if not present
        if query not in result.expanded_queries:
            result.expanded_queries.insert(0, query)
        
        logger.info(f"Query expansion complete: {result.expanded_queries}")
        
        return result


# Singleton instance
_query_expansion_service: Optional[QueryExpansionService] = None


def get_query_expansion_service() -> QueryExpansionService:
    """Get singleton query expansion service instance."""
    global _query_expansion_service
    if _query_expansion_service is None:
        _query_expansion_service = QueryExpansionService()
    return _query_expansion_service


def expand_query(query: str) -> QueryExpansionResult:
    """Convenience function to expand a query."""
    return get_query_expansion_service().expand(query)