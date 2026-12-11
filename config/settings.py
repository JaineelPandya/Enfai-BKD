"""
app/config/settings.py — Unified configuration for the SEBI Regulatory Search platform
(Inspection AI Search + NSE Circular Crawler + BSE Circular Crawler merged app).

Supports Windows (local dev) and Linux (server) deployments.

DEPLOYMENT TOGGLE:
  Set the INSP_ENV environment variable before starting the app:
    Windows:  set INSP_ENV=local
    Linux:    export INSP_ENV=server   (or leave unset — server is the default)

  Alternatively, hard-set _FORCE_ENV below during development.

FIXES APPLIED DURING MERGE (see PR notes):
  - BSE crawler previously imported `config.settings` which did not exist anywhere
    in the merged app (it only existed inside the orphaned standalone
    bse_circular_crawler/ project). All BSE-specific constants now live here.
  - NSE/BSE/Inspection each get their own Qdrant collection name and
    Elasticsearch index name instead of silently sharing "nse_circulars"
    (previous default parameter on ElasticsearchService/QdrantService).
  - Dead `crawler_oracle_*` / `ORACLE_CONFIG` settings removed — every
    repository in this app (crawler + inspection) shares ONE Oracle schema,
    reached via `settings.user_name` / `settings.password` / `settings.dsn`.
    The old crawler-oracle_* block was leftover from a never-merged standalone
    project and was not wired into any live code path.
"""
import os
import sys
import logging
from pathlib import Path
from urllib.parse import urlsplit
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ── Deployment detection ────────────────────────────────────────────────────
_FORCE_ENV: str = ""  # Hard-set to "local" or "server" to bypass auto-detect


def _resolve_env() -> str:
    if _FORCE_ENV:
        return _FORCE_ENV
    env_var = os.environ.get("INSP_ENV", "").lower()
    if env_var in ("local", "server"):
        return env_var
    return "local" if sys.platform.startswith("win") else "server"


DEPLOYMENT_ENV: str = _resolve_env()
IS_LOCAL: bool = DEPLOYMENT_ENV == "local"
IS_SERVER: bool = DEPLOYMENT_ENV == "server"
CORPORATE_PROXY_URL = "http://bcpuserproxy.nseroot.com:8080"


def _backend_proxy_url(variable: str, host: str | None) -> str:
    proxy = os.environ.get(variable, "").strip()
    if proxy:
        return proxy
    if IS_SERVER and host and host.casefold() not in {"localhost", "127.0.0.1", "::1", "[::1]"}:
        return CORPORATE_PROXY_URL
    return ""


class Settings:
    # ── Oracle (shared by crawler repositories + Inspection client) ────────
    user_name: str = os.environ.get("ORACLE_USER", "CP_DWH")
    password: str = os.environ.get("ORACLE_PASSWORD", "May#2022")
    dsn: str = os.environ.get(
        "ORACLE_DSN",
        "localhost:1522/freepdb1" if IS_LOCAL else "172.17.205.98:1541/nspcpdb1",
    )
    oracle_thick_mode: bool = os.environ.get("ORACLE_THICK_MODE", "false").lower() == "true"
    # Thick mode needs the instant-client libs. Supply the actual lib dir,
    # otherwise oracledb silently falls back to thin mode, which may reject
    # the DSN syntax used against the server DB.
    oracle_client_lib_dir: str = (
        r"C:\oracle\instantclient_21_21"
        if IS_LOCAL
        else os.environ.get("ORACLE_CLIENT_LIB_DIR", "/opt/oracle/instantclient_21_9")
    )

    # ── Qdrant ───────────────────────────────────────────────────────────
    qdrant_host: str = os.environ.get("QDRANT_HOST", "localhost")
    qdrant_port: int = int(os.environ.get("QDRANT_PORT", "6333"))
    qdrant_proxy_url: str = _backend_proxy_url("QDRANT_PROXY_URL", qdrant_host)

    # Each ingestion pipeline gets its own collection so NSE / BSE / Inspection
    # data never bleeds into one another (previously all three defaulted to
    # the single hardcoded name "nse_circulars").
    qdrant_collection_nse: str = os.environ.get("QDRANT_COLLECTION_NSE", "nse_circulars")
    qdrant_collection_bse: str = os.environ.get("QDRANT_COLLECTION_BSE", "bse_circulars")
    qdrant_collection_sat: str = os.environ.get("QDRANT_COLLECTION_SAT", "sat_orders")
    qdrant_collection: str = os.environ.get("QDRANT_COLLECTION_INSPECTION", "inspection_cases")
    qdrant_collection_nse_regulations: str = os.environ.get("QDRANT_COLLECTION_NSE_REGULATIONS", "nse_regulations")
    # qdrant_collection_sebi_master: str = os.environ.get("QDRANT_COLLECTION_SEBI_MASTER", "sebi_circulars")
    qdrant_collection_sebi_master: str = os.environ.get("QDRANT_COLLECTION_SEBI_MASTER", "sebi_circulars_161126")
    # qdrant_collection_sebi_circulars: str = os.environ.get("QDRANT_COLLECTION_SEBI_CIRCULARS", "sebi_normal_circular")
    qdrant_collection_sebi_circulars: str = os.environ.get("QDRANT_COLLECTION_SEBI_CIRCULARS", "sebi_normal_circular_161126")

    @property
    def qdrant_url(self) -> str:
        return f"http://{self.qdrant_host}:{self.qdrant_port}"

    # ── Elasticsearch ────────────────────────────────────────────────────
    elasticsearch_url: str = os.environ.get(
        "ELASTICSEARCH_URL",
        "http://localhost:9200" if IS_LOCAL else "https://172.17.180.86:9200",
    )
    elasticsearch_proxy_url: str = _backend_proxy_url(
        "ELASTICSEARCH_PROXY_URL", urlsplit(elasticsearch_url).hostname,
    )
    elasticsearch_username: str = os.environ.get("ELASTICSEARCH_USERNAME", "elastic")
    elasticsearch_password: str = os.environ.get("ELASTICSEARCH_PASSWORD", "zy0jWuxjy2QpP-aE8J6M")

    elasticsearch_index_nse: str = os.environ.get("ELASTICSEARCH_INDEX_NSE", "enf_nse_circulars")
    elasticsearch_index_bse: str = os.environ.get("ELASTICSEARCH_INDEX_BSE", "bse_circulars")
    elasticsearch_index: str = os.environ.get("ELASTICSEARCH_INDEX_INSPECTION", "inspection_non_compliance")
    elasticsearch_index_sat: str = os.environ.get("ELASTICSEARCH_INDEX_SAT", "sat_order")
    elasticsearch_index_nse_regulations: str = os.environ.get("ELASTICSEARCH_INDEX_NSE_REGULATIONS", "nse_regulations")
    # elasticsearch_index_sebi: str = os.environ.get("ELASTICSEARCH_INDEX_SEBI", "enf_sebi_circulars")
    elasticsearch_index_sebi: str = os.environ.get("ELASTICSEARCH_INDEX_SEBI", "enf_sebi_circulars_161126")

    # SSL certificate verification settings for Elasticsearch
    # For self-signed certificates in development/testing, set verify_certs to False
    # For production with proper CA certificates, set verify_certs to True and provide ca_certs path
    elasticsearch_verify_certs: bool = True  # Enable for production with proper CA certificates
    elasticsearch_ca_certs: str = os.environ.get("ELASTICSEARCH_CA_CERTS", "/tmp/elasticsearch-ca.crt")

    # ── Ollama / LLM ─────────────────────────────────────────────────────
    # Server Ollama on https with a self-signed cert needs verify=False on the
    # underlying httpx client. ChatOllama accepts client_kwargs for this.
    ollama_base_url: str = os.environ.get(
        "OLLAMA_BASE_URL", "http://localhost:11434" if IS_LOCAL else "https://172.17.136.240:11434"
    )
    ollama_verify_ssl: bool = IS_LOCAL  # False on server (self-signed cert)
    ollama_model: str = os.environ.get("OLLAMA_MODEL", "llama3.2:1b")
    # Changed from 1024 to 8192. The old value of 1024 was too small and caused the summarizer's 4000-char truncation bug.
    ollama_num_ctx: int = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
    ollama_temperature: float = float(os.environ.get("OLLAMA_TEMPERATURE", "0.6"))
    ollama_prompt_chunk_limit: int = int(os.environ.get("OLLAMA_PROMPT_CHUNK_LIMIT", "7"))
    use_answer_generation: bool = os.environ.get("USE_ANSWER_GENERATION", "true").lower() in (
        "1",
        "true",
        "yes",
    )

    # ── Apex LLM ─────────────────────────────────────────────────────────
    apex_vision_base_url: str = os.environ.get("APEX_VISION_BASE_URL", "http://devapexllm.nse.co.in:8000")
    apex_vision_api_key: str = os.environ.get("APEX_VISION_API_KEY", "")
    apex_vision_model: str = os.environ.get("APEX_VISION_MODEL", "apex-farm-reasoning-1")
    apex_vision_endpoint: str = os.environ.get("APEX_VISION_ENDPOINT", "/chat/completions")
    apex_vision_timeout: int = int(os.environ.get("APEX_VISION_TIMEOUT", "180"))
    apex_vision_verify_ssl: bool = os.environ.get("APEX_VISION_VERIFY_SSL", "false").lower() == "true"
    apex_coder_max_base_url: str = os.environ.get("APEX_CODER_MAX_BASE_URL", "http://devapexllm.nse.co.in:8000")
    apex_coder_max_api_key: str = os.environ.get("APEX_CODER_MAX_API_KEY", "")
    apex_coder_max_model: str = os.environ.get("APEX_CODER_MAX_MODEL", "apex-farm-reasoning-1")
    apex_coder_max_endpoint: str = os.environ.get("APEX_CODER_MAX_ENDPOINT", "/chat/completions")
    apex_coder_max_timeout: int = int(os.environ.get("APEX_CODER_MAX_TIMEOUT", "300"))
    apex_coder_max_verify_ssl: bool = os.environ.get("APEX_CODER_MAX_VERIFY_SSL", "false").lower() == "true"
    @property
    def effective_model_answer(self) -> str:
        return self.ollama_model

    @property
    def effective_temperature_answer(self) -> float:
        return self.ollama_temperature

    # ── Embeddings ───────────────────────────────────────────────────────
    # Inspection semantic search uses the larger, more accurate bge-large
    # model (1024-dim). NSE/BSE circular ingestion historically used a
    # lighter MiniLM model (384-dim) baked into EmbeddingService. Both are
    # kept intentionally distinct — collections were built with different
    # dimensionality, so unified search must embed each query once per
    # embedding model and route it to the matching collection(s).
    embedding_model_name: str = os.environ.get("EMBEDDING_MODEL_NAME", "BAAI/bge-large-en-v1.5")
    embedding_model_path: Path = Path(
        os.environ.get(
            "EMBEDDING_MODEL_PATH",
            str(Path("/mnt/Models/HF_bge_large") if IS_SERVER else Path.cwd() / "data" / "models" / "bge-large-en-v1.5"),
        )
    )
    embedding_dimension: int = 1024
    embedding_batch_size: int = 32

    # Lightweight embedding model used for NSE/BSE circular chunk ingestion.
    circular_embedding_model_name: str = os.environ.get(
        "CIRCULAR_EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"
    )
    circular_embedding_model_path: Path = Path(
        os.environ.get(
            "CIRCULAR_EMBEDDING_MODEL_PATH",
            str(Path.cwd() / "data" / "models" / "all-MiniLM-L6-v2"),
        )
    )
    circular_embedding_dimension: int = 384

    # ── Reranker ─────────────────────────────────────────────────────────
    reranker_model_name: str = os.environ.get("RERANKER_MODEL_NAME", "")

    # ── Unified Search (app/orchestrator/) ──────────────────────────────
    enable_sebi: bool = os.environ.get("ENABLE_SEBI", "true").lower() == "true"
    enable_byelaws: bool = os.environ.get("ENABLE_BYELAWS", "true").lower() == "true"
    enable_bse: bool = os.environ.get("ENABLE_BSE", "true").lower() == "true"
    enable_nse: bool = os.environ.get("ENABLE_NSE", "true").lower() == "true"
    unified_search_default_top_k: int = int(os.environ.get("UNIFIED_SEARCH_DEFAULT_TOP_K", "20"))

    # ── Chunking ─────────────────────────────────────────────────────────
    chunk_size: int = int(os.environ.get("CHUNK_SIZE", "512"))
    chunk_overlap: int = int(os.environ.get("CHUNK_OVERLAP", "100"))

    # ── API server ───────────────────────────────────────────────────────
    api_host: str = os.environ.get("API_HOST", "0.0.0.0")
    api_port: int = int(os.environ.get("API_PORT", "8089" if IS_SERVER else "8000"))
    api_reload: bool = IS_LOCAL

    # ── CORS ─────────────────────────────────────────────────────────────
    _cors_raw: str = os.environ.get("CORS_ORIGINS", "*")
    cors_origins: list[str] = ["*"] if _cors_raw == "*" else [o.strip() for o in _cors_raw.split(",") if o.strip()]

    # ── Logging ──────────────────────────────────────────────────────────
    log_level: str = os.environ.get("LOG_LEVEL", "INFO")
    log_dir: str = os.environ.get("LOG_DIR", "logs")

    # ── Concurrency ──────────────────────────────────────────────────────
    llm_concurrency_limit: int = int(os.environ.get("LLM_CONCURRENCY_LIMIT", "5"))

    # ── Cache ────────────────────────────────────────────────────────────
    enable_memory_cache: bool = os.environ.get("ENABLE_MEMORY_CACHE", "true").lower() in ("1", "true", "yes")
    cache_max_size: int = int(os.environ.get("CACHE_MAX_SIZE", "1000"))
    cache_ttl_seconds: int = int(os.environ.get("CACHE_TTL_SECONDS", "3600"))

    # ── Shared crawler HTTP settings ────────────────────────────────────
    request_timeout: int = int(os.environ.get("REQUEST_TIMEOUT", "60"))
    user_agent: str = os.environ.get(
        "USER_AGENT",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/137.0 Safari/537.36",
    )
    download_dir: str = os.environ.get("DOWNLOAD_DIR", "downloads")

    # ── SAT crawler specific network settings ────────────────────────────
    # Network timeout for SAT requests (in seconds)
    sat_request_timeout: int = int(os.environ.get("SAT_REQUEST_TIMEOUT", "120"))
    # Maximum number of retries for failed SAT requests
    sat_max_retries: int = int(os.environ.get("SAT_MAX_RETRIES", "3"))
    # Initial delay between retries (in seconds), multiplied by retry count
    sat_retry_delay: int = int(os.environ.get("SAT_RETRY_DELAY", "5"))
    # Historical start date for SAT ingestion (DD-MM-YYYY format)
    # Aligned with NSE historical start date for consistency
    sat_historical_from_date: str = os.environ.get("SAT_HISTORICAL_FROM_DATE", "01-01-2006")

    # ── NSE crawler specific ────────────────────────────────────────────
    nse_historical_from_date: str = os.environ.get("NSE_HISTORICAL_FROM_DATE", "01-01-1992")  # DD-MM-YYYY

    # ── BSE crawler specific ────────────────────────────────────────────
    # BUG FIX: these constants did not exist anywhere in the merged app.
    # crawlers/bse_crawler.py and services/bse_ingestion_service.py imported
    # them from a `config.settings` module that only existed in the orphaned
    # standalone bse_circular_crawler/ project — an ImportError at runtime.
    bse_home_url: str = os.environ.get("BSE_HOME_URL", "https://www.bseindia.com")
    bse_base_url: str = os.environ.get(
        "BSE_BASE_URL", "https://api.bseindia.com/BseIndiaAPI/api/getDataAdvance_New/w"
    )
    crawl_page_delay: float = float(os.environ.get("CRAWL_PAGE_DELAY", "1.5"))  # polite delay between batches, seconds
    bse_historical_from_date: str = os.environ.get("BSE_HISTORICAL_FROM_DATE", "20180101")  # YYYYMMDD
    
    
    # ── SAT crawler specific ─────────────────────────────────────────────
    # Historical start date for SatIngestionService.load_historical_data().
    sat_historical_from_date: str = os.environ.get("SAT_HISTORICAL_FROM_DATE", "01-01-2005")  # DD-MM-YYYY
    # Months per date-range chunk (site has no pagination for date-wise search).
    sat_crawl_chunk_months: int = int(os.environ.get("SAT_CRAWL_CHUNK_MONTHS", "3"))
    # Safety cap on chunk count per crawl run (40 x 3 months = 10 years).
    sat_crawl_max_chunks: int = int(os.environ.get("SAT_CRAWL_MAX_CHUNKS", "40"))
    # Base politeness delay (seconds, jittered 1x-2x) between requests.
    sat_crawl_request_delay_seconds: float = float(os.environ.get("SAT_CRAWL_REQUEST_DELAY_SECONDS", "0.8"))
    # Per-request timeout (seconds).
    sat_crawl_timeout_seconds: int = int(os.environ.get("SAT_CRAWL_TIMEOUT_SECONDS", "30"))

    # ── RegTech / RegSignal API ──────────────────────────────────────────
    # The RegSignal service (regtech_sample2) is a normalising proxy in front
    # of the NSE and BSE upstream APIs.  Both NSEIngestionService and
    # BSEIngestionService use it by default; set *_CRAWLER_TYPE=direct to
    # fall back to direct exchange crawling.
    regtech_api_base_url: str = os.environ.get(
        "REGTECH_API_BASE_URL", "https://reg.nseindia.com"
    )
    # Bearer token that RegSignal validates on every /api/regsignal/* call.
    # Leave empty (or unset SERVICE_TOKEN in RegSignal's .env) to disable auth.
    regtech_api_token: str = os.environ.get("REGTECH_API_TOKEN", "")
    regtech_api_timeout: int = int(os.environ.get("REGTECH_API_TIMEOUT", "1800"))

    # ── Proxy for RegTech API requests ──────────────────────────────────
    # Provide a single URL (used for both http + https) or per-scheme URLs.
    # If both are set, per-scheme values take precedence over the single URL.
    #   REGTECH_API_PROXY=http://proxy.corp.example.com:3128
    #   REGTECH_API_PROXY_HTTP=http://proxy.corp.example.com:3128
    #   REGTECH_API_PROXY_HTTPS=http://proxy.corp.example.com:3128
    regtech_api_proxy: str = os.environ.get("REGTECH_API_PROXY", "")
    regtech_api_proxy_http: str = os.environ.get("REGTECH_API_PROXY_HTTP", "")
    regtech_api_proxy_https: str = os.environ.get("REGTECH_API_PROXY_HTTPS", "")
    # Bypass proxy for RegTech API to avoid Zscaler blocking
    # Note: For RegTech API, we want to use the corporate proxy, not bypass it
    # So this is intentionally empty by default
    regtech_no_proxy: str = os.environ.get("REGTECH_NO_PROXY", "")
    # SSL certificate verification for proxy connections
    # Set to False to disable SSL verification (not recommended for production)
    # Set to path of CA certificate bundle to use specific certificates
    regtech_proxy_verify_ssl: bool = os.environ.get("REGTECH_PROXY_VERIFY_SSL", "true").lower() == "true"
    regtech_proxy_ca_certs: str = os.environ.get("REGTECH_PROXY_CA_CERTS", "")

    def __post_init__(self):
        """
        Ensure regtech_no_proxy has a default value if not set or empty.
        This handles the case where REGTECH_NO_PROXY is set to an empty string in .env.
        Note: We want to use the corporate proxy for RegTech API, so we should NOT bypass it.
        """
        # DO NOT bypass proxy for RegTech API
        # The proxy should be used for all external requests including reg.nseindia.com
        # The automatic bypass was causing the proxy connection error
        pass

    @property
    def regtech_proxy_dict(self) -> dict:
        """
        Build a requests-compatible proxies dict from the configured env vars.
        Returns an empty dict when no proxy is configured (direct connection).
        Per-scheme entries override the single catch-all `regtech_api_proxy`.
        """
        proxies: dict = {}
        if self.regtech_api_proxy:
            proxies["http"] = self.regtech_api_proxy
            proxies["https"] = self.regtech_api_proxy
        if self.regtech_api_proxy_http:
            proxies["http"] = self.regtech_api_proxy_http
        if self.regtech_api_proxy_https:
            proxies["https"] = self.regtech_api_proxy_https
        return proxies

    def should_bypass_proxy(self, url: str) -> bool:
        """
        Check if a URL should bypass the proxy based on REGTECH_NO_PROXY setting.
        Supports:
        - Exact host matches
        - Domain suffix matches (e.g., ".nse.co.in" matches "www.nse.co.in")
        - IP address prefix matches
        - Wildcard (*) for all hosts
        """
        if not self.regtech_no_proxy:
            return False
        
        if self.regtech_no_proxy.strip() == "*":
            return True
        
        try:
            from urllib.parse import urlparse
            parsed = urlparse(url)
            host = parsed.hostname or ""
            
            for bypass_host in self.regtech_no_proxy.split(","):
                bypass_host = bypass_host.strip()
                if not bypass_host:
                    continue
                # Exact match
                if host == bypass_host:
                    return True
                # Domain suffix match (e.g., ".nse.co.in" matches "www.nse.co.in")
                if bypass_host.startswith(".") and host.endswith(bypass_host):
                    return True
                # IP prefix match (e.g., "172.17.180" matches "172.17.180.86")
                if host.startswith(bypass_host):
                    return True
                # Full IP match
                if host == bypass_host.split("/")[0]:
                    return True
        except Exception:
            pass
        
        return False

    # ── Crawler type toggles ─────────────────────────────────────────────
    # "regtech"  → use RegTechNSECrawler / RegTechBSECrawler (default)
    # "direct"   → use the original NSECrawler / BSECrawler
    nse_crawler_type: str = os.environ.get("NSE_CRAWLER_TYPE", "regtech").lower()
    bse_crawler_type: str = os.environ.get("BSE_CRAWLER_TYPE", "regtech").lower()
    sebi_crawler_type: str = os.environ.get("SEBI_CRAWLER_TYPE", "regtech").lower()
    byelaws_crawler_type: str = os.environ.get("BYELAWS_CRAWLER_TYPE", "regtech").lower()
    sat_crawler_type: str = os.environ.get("SAT_CRAWLER_TYPE", "regtech").lower()

    # ── Auth & Users ────────────────────────────────────────────────────
    DB_USER: str = os.environ.get("DB_USER", os.environ.get("ORACLE_USER", "CP_DWH"))
    DB_PASSWORD: str = os.environ.get("DB_PASSWORD", os.environ.get("ORACLE_PASSWORD", "May#2022"))
    DB_DSN: str = os.environ.get("DB_DSN", os.environ.get("ORACLE_DSN", "localhost:1522/freepdb1" if IS_LOCAL else "172.17.205.98:1541/nspcpdb1"))
    SECRET_KEY: str = os.environ.get("JWT_SECRET_KEY", "your_secret_key_here")
    ALGORITHM: str = os.environ.get("JWT_ALGORITHM", "HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.environ.get("JWT_EXPIRY_MINUTES", "30"))

    # ── Auth & Users ────────────────────────────────────────────────────
    DB_USER: str = os.environ.get("DB_USER", os.environ.get("ORACLE_USER", "CP_DWH"))
    DB_PASSWORD: str = os.environ.get("DB_PASSWORD", os.environ.get("ORACLE_PASSWORD", "May#2022"))
    DB_DSN: str = os.environ.get("DB_DSN", os.environ.get("ORACLE_DSN", "localhost:1522/freepdb1" if IS_LOCAL else "172.17.205.98:1541/nspcpdb1"))
    SECRET_KEY: str = os.environ.get("JWT_SECRET_KEY", "your_secret_key_here")
    ALGORITHM: str = os.environ.get("JWT_ALGORITHM", "HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.environ.get("JWT_EXPIRY_MINUTES", "30"))

    # ── Helpers ──────────────────────────────────────────────────────────
    def check_oracle(self) -> bool:
        return all([self.user_name, self.password, self.dsn])

    def ensure_log_dir(self) -> None:
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_log_dir()

if not settings.check_oracle():
    logger.warning("[config] Oracle credentials not fully set")

logger.info(
    "[config] Loaded — env=%s  ES=%s  Qdrant=%s  Port=%d",
    DEPLOYMENT_ENV,
    settings.elasticsearch_url,
    settings.qdrant_url,
    settings.api_port,
)
