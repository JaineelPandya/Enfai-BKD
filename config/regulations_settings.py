"""
app/config/regulations_settings.py — configuration for the byelaws + SEBI
"regulations" module.

Deliberately kept SEPARATE from app/config/settings.py (existing, shared
file — left untouched per this integration's constraint of not modifying
any existing file in python/). Reuses the existing `settings` object for
all shared infra (Oracle DSN, Qdrant host/port, Elasticsearch URL, Ollama
base URL) read-only, and defines only what's NEW for this module:
source-specific Qdrant collections / Elasticsearch indices (so this data
never mixes with nse_circulars / bse_circulars / inspection_cases), SEBI's
distinct embedding model, and crawl targets/date defaults for both sources.
"""
import os

from config.settings import settings  # noqa: F401  (re-exported for convenience)

# ── Qdrant collections (new, source-specific — never overlap with NSE/BSE/Inspection) ────────────────────────────
QDRANT_COLLECTION_BYELAWS = os.environ.get("QDRANT_COLLECTION_BYELAWS", "byelaws_regulations")
# QDRANT_COLLECTION_SEBI_MASTER = os.environ.get("QDRANT_COLLECTION_SEBI_MASTER", "enf_sebi_circulars")
# QDRANT_COLLECTION_SEBI_CIRCULARS = os.environ.get(
#     "QDRANT_COLLECTION_SEBI_CIRCULARS", "enf_sebi_normal_circular"
# )
QDRANT_COLLECTION_SEBI_MASTER = os.environ.get("QDRANT_COLLECTION_SEBI_MASTER", "sebi_circulars_161126")
QDRANT_COLLECTION_SEBI_CIRCULARS = os.environ.get(
    "QDRANT_COLLECTION_SEBI_CIRCULARS", "sebi_normal_circular_161126"
)

QDRANT_COLLECTION_NSE_REGULATIONS = os.environ.get("QDRANT_COLLECTION_NSE_REGULATIONS", "nse_regulations")
QDRANT_COLLECTION_SAT = os.environ.get("QDRANT_COLLECTION_SAT", "sat_cases")

# ── Elasticsearch indices (new, source-specific) ────────────────────────────
ELASTICSEARCH_INDEX_BYELAWS = os.environ.get("ELASTICSEARCH_INDEX_BYELAWS", "nse_regulations")
ELASTICSEARCH_INDEX_SEBI = os.environ.get("ELASTICSEARCH_INDEX_SEBI", "enf_sebi_circulars_161126")
ELASTICSEARCH_INDEX_NSE_REGULATIONS = os.environ.get("ELASTICSEARCH_INDEX_NSE_REGULATIONS", "nse_regulations")
ELASTICSEARCH_INDEX_SAT = os.environ.get("ELASTICSEARCH_INDEX_SAT", "sat_cases")

# ── Embedding models ─────────────────────────────────────────────────────────
# byelaws reuses the existing shared EmbeddingService (MiniLM, 384-dim) as-is
# — same dimension as the NSE/BSE circular collections. SEBI needs its own
# model (bge-m3, 1024-dim) since that doesn't match — see
# app/services/infra/sebi_embedding_service.py.
SEBI_EMBEDDING_MODEL_NAME = os.environ.get("SEBI_EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
SEBI_EMBEDDING_DIMENSION = 1024

# ── Byelaws crawl target ─────────────────────────────────────────────────────
NSE_BYELAWS_REGULATIONS_URL = os.environ.get(
    "NSE_BYELAWS_REGULATIONS_URL",
    "https://www.nseindia.com/static/regulations/exchange-market-regulations-rules-byelaws-nseil",
)
NSE_BYELAWS_HOMEPAGE_URL = "https://www.nseindia.com"

# ── SEBI crawl targets ────────────────────────────────────────────────────────
SEBI_BASE_URL = "https://www.sebi.gov.in"
SEBI_LISTING_URL = "https://www.sebi.gov.in/sebiweb/ajax/home/getnewslistinfo.jsp"
# DD-MM-YYYY, matching settings.nse_historical_from_date's format.
SEBI_MASTER_HISTORICAL_FROM_DATE = os.environ.get("SEBI_MASTER_HISTORICAL_FROM_DATE", "01-01-1992")
SEBI_CIRCULARS_HISTORICAL_FROM_DATE = os.environ.get(
    "SEBI_CIRCULARS_HISTORICAL_FROM_DATE", "01-01-2010"
)

# ── Ollama ────────────────────────────────────────────────────────────────────
# No override needed here — RegulationsRagService reuses the existing shared
# LLMService/OllamaChatClient as-is, so byelaws+SEBI RAG answers use the same
# model as NSE/BSE (settings.effective_model_answer).

# ── Crawler type toggles ──────────────────────────────────────────────────────
SEBI_CRAWLER_TYPE = os.environ.get("SEBI_CRAWLER_TYPE", "regtech").lower()
BYELAWS_CRAWLER_TYPE = os.environ.get("BYELAWS_CRAWLER_TYPE", "regtech").lower()

# ── SAT crawl targets ────────────────────────────────────────────────────────
SAT_BASE_URL = os.environ.get("SAT_BASE_URL", "https://satweb.sat.gov.in")
SAT_ORDERS_URL = os.environ.get("SAT_ORDERS_URL", "https://satweb.sat.gov.in/orders")
SAT_HISTORICAL_FROM_DATE = os.environ.get("SAT_HISTORICAL_FROM_DATE", "01-01-2010")  # DD-MM-YYYY
