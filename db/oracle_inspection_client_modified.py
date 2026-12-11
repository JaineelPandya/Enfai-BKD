"""
app/db/oracle_inspection_client.py

On Linux/server: connects to the real Oracle DB via oracledb (thick mode).
On Windows/local: connects to a local Docker Oracle DB (thin), falling back
to a CSV-backed mock (insp_data_raw_40.csv) if that connection fails.

All three clients expose the same interface so ingestion and router code
never has to branch on deployment environment.
"""
import csv
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import oracledb

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_ORACLE_DATE_FMTS = [
    "%d-%m-%Y %H.%M.%S.%f %p",  # "27-10-2022 12.00.00.000000000 AM" (nanoseconds stripped below)
    "%d-%m-%Y %H.%M.%S %p",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
]

def _parse_oracle_date(raw: str) -> str:
    """Normalise any Oracle date string to YYYY-MM-DD HH:MM:SS."""
    if not raw:
        return ""
    raw_clean = re.sub(r"(\d{2}\.\d{2}\.\d{2})\.\d{6,9}", r"\1.000", raw.strip())
    for fmt in _ORACLE_DATE_FMTS:
        try:
            return datetime.strptime(raw_clean, fmt).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
    logger.debug("[oracle] Could not parse date: %s", raw)
    return raw  # return as-is rather than crash

# ---------------------------------------------------------------------------
# Mock client backed by the CSV (last-resort fallback)
# ---------------------------------------------------------------------------

class _MockOracleClient:
    """
    Reads data/insp_data_raw_40.csv and presents the same interface as the
    real client. Columns: INS_ID, INS_CASE_ID, INS_MEM_CD, INS_MEM_NM,
    ICK_ENF_VLTN_TXT, ICK_QRY, STAT_VALUE, ICK_MAP_ID, ICK_CRTD_DT, ICK_UPDT_DT
    """

    # Resolve CSV path relative to the project root so it works from any cwd.
    _CSV_PATH: Path = Path(__file__).resolve().parents[2] / "insp_data_raw_40_extracted.csv"

    def __init__(self) -> None:
        logger.info("[MockOracle] Initialised — reading %s", self._CSV_PATH)
        self._rows: List[Dict[str, Any]] = self._load()

    def _load(self) -> List[Dict[str, Any]]:
        if not self._CSV_PATH.exists():
            logger.warning("[MockOracle] CSV not found at %s — returning empty dataset", self._CSV_PATH)
            return []
        rows: List[Dict[str, Any]] = []
        with open(self._CSV_PATH, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                rows.append({
                    "ins_id":           r.get("INS_ID", "").strip(),
                    "ins_case_id":      r.get("INS_CASE_ID", "").strip(),
                    "ins_mem_cd":       r.get("INS_MEM_CD", "").strip(),
                    "ins_mem_nm":       r.get("INS_MEM_NM", "").strip(),
                    "ick_enf_vltn_txt": r.get("VLTN_TXT", "").strip(),
                    "ick_qry":          r.get("ICK_QRY", "").strip(),
                    "stat_value":       r.get("STAT_VALUE", "").strip(),
                    "ick_map_id":       r.get("ICK_MAP_ID", "").strip(),
                    "ick_crtd_dt":      _parse_oracle_date(r.get("ICK_CRTD_DT", "")),
                    "ick_updt_dt":      _parse_oracle_date(r.get("ICK_UPDT_DT", "")),
                })
        logger.info("[MockOracle] Loaded %d rows from CSV", len(rows))
        return rows

    # ── Public interface (mirrors real client) ──────────────────────────
    def fetch_all_cases(self) -> List[Dict[str, Any]]:
        return list(self._rows)

    def fetch_all_map_ids(self) -> List[str]:
        """Return list of all active map_ids from Oracle."""
        map_ids = list(set(str(r.get("ick_map_id", "")).strip() for r in self._rows if r.get("ick_map_id")))
        map_ids.sort()
        logger.info("[MockOracle] fetch_all_map_ids() → %d map_ids", len(map_ids))
        return map_ids

    def fetch_updated_cases(self, since_date: str) -> List[Dict[str, Any]]:
        """Return rows where ICK_UPDT_DT or ICK_CRTD_DT > since_date."""
        results = []
        for r in self._rows:
            dt_str = r.get("ick_updt_dt") or r.get("ick_crtd_dt") or ""
            if dt_str > since_date:
                results.append(r)
        logger.info("[MockOracle] fetch_updated_cases(since=%s) → %d rows", since_date, len(results))
        return results

    def fetch_case_by_id(self, case_id: str) -> List[Dict[str, Any]]:
        return [r for r in self._rows if r["ins_case_id"] == case_id]

    def fetch_cases_by_member(self, mem_nm: str) -> List[Dict[str, Any]]:
        needle = mem_nm.upper()
        return [r for r in self._rows if needle in r["ins_mem_nm"].upper()]

    def log_indexing_start(self, run_type: str, watermark: str) -> int:
        logger.info("[MockOracle] log_indexing_start: run_type=%s, watermark=%s", run_type, watermark)
        return 1

    def log_indexing_end(self, log_id: int, status: str, records: int, qdrant_pts: int, es_docs: int, err_msg: Optional[str], new_watermark: str) -> None:
        logger.info("[MockOracle] log_indexing_end: log_id=%d, status=%s, records=%d, qdrant_pts=%d, es_docs=%d, err_msg=%s, new_watermark=%s",
                    log_id, status, records, qdrant_pts, es_docs, err_msg, new_watermark)

    def close(self) -> None:
        pass

# ---------------------------------------------------------------------------
# Test client (uses TEST_INSPECTION_CASES table)
# ---------------------------------------------------------------------------
class _TestOracleClient:
    """Uses TEST_INSPECTION_CASES table for testing upsert logic."""

    _SQL_ALL = """
    SELECT
        INS_ID as ins_id,
        INS_CASE_ID as ins_case_id,
        INS_MEM_CD as ins_mem_cd,
        INS_MEM_NM as ins_mem_nm,
        ICK_ENF_VLTN_TXT as ick_enf_vltn_txt,
        ICK_QRY as ick_qry,
        STAT_VALUE as stat_value,
        ICK_MAP_ID as ick_map_id,
        ICK_CRTD_DT as ick_crtd_dt,
        ICK_UPDT_DT as ick_updt_dt
    FROM
        TEST_INSPECTION_CASES
    WHERE
        IS_ACTIVE = 1
    ORDER BY
        ICK_MAP_ID ASC
    """

    _SQL_ALL_MAP_IDS = """
    SELECT DISTINCT ICK_MAP_ID as ick_map_id
    FROM TEST_INSPECTION_CASES
    WHERE IS_ACTIVE = 1
    ORDER BY ICK_MAP_ID ASC
    """

    _SQL_INCREMENTAL = _SQL_ALL + """
    AND
    (ICK_UPDT_DT > TO_TIMESTAMP(:since_date, 'YYYY-MM-DD HH24:MI:SS')
    OR ICK_CRTD_DT > TO_TIMESTAMP(:since_date, 'YYYY-MM-DD HH24:MI:SS'))
    """

    _COLUMNS = [
        "ins_id", "ins_case_id", "ins_mem_cd", "ins_mem_nm",
        "ick_enf_vltn_txt", "ick_qry", "stat_value",
        "ick_map_id", "ick_crtd_dt", "ick_updt_dt",
    ]

    def __init__(self) -> None:
        from config.settings import settings

        if settings.oracle_thick_mode:
            lib_dir = settings.oracle_client_lib_dir or None
            oracledb.init_oracle_client(lib_dir=lib_dir)

        self._pool = oracledb.create_pool(
            user=settings.user_name,
            password=settings.password,
            dsn=settings.dsn,
            min=1,
            max=4,
            increment=1,
        )
        logger.info("[TestOracle] Connection pool created — DSN=%s", settings.dsn)

    def _run_query(self, sql: str, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        with self._pool.acquire() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()

        results = []
        for row in rows:
            row_dict = dict(zip(self._COLUMNS, row))
            vltn_raw = row_dict.get("ick_enf_vltn_txt")
            qry_raw = row_dict.get("ick_qry")
            row_dict["ick_enf_vltn_txt"] = str(vltn_raw.read() if hasattr(vltn_raw, "read") else vltn_raw or "").strip()
            row_dict["ick_qry"] = str(qry_raw.read() if hasattr(qry_raw, "read") else qry_raw or "").strip()
            results.append(row_dict)
        return results

    def fetch_all_cases(self) -> List[Dict[str, Any]]:
        return self._run_query(self._SQL_ALL, {})

    def fetch_all_map_ids(self) -> List[str]:
        """Return list of all active map_ids from Oracle."""
        results = self._run_query(self._SQL_ALL_MAP_IDS, {})
        return [str(r.get("ick_map_id", "")).strip() for r in results if r.get("ick_map_id")]

    def fetch_updated_cases(self, since_date: str) -> List[Dict[str, Any]]:
        return self._run_query(self._SQL_INCREMENTAL, {"since_date": since_date})

    def fetch_case_by_id(self, case_id: str) -> List[Dict[str, Any]]:
        sql = self._SQL_ALL + " AND INS_CASE_ID = :case_id"
        return self._run_query(sql, {"case_id": case_id})

    def fetch_cases_by_member(self, mem_nm: str) -> List[Dict[str, Any]]:
        sql = self._SQL_ALL + " AND UPPER(INS_MEM_NM) LIKE :pattern"
        return self._run_query(sql, {"pattern": f"%{mem_nm.upper()}%"})

    def log_indexing_start(self, run_type: str, watermark: str) -> int:
        logger.info("[TestOracle] log_indexing_start: run_type=%s, watermark=%s", run_type, watermark)
        return 1

    def log_indexing_end(self, log_id: int, status: str, records: int, qdrant_pts: int, es_docs: int, err_msg: Optional[str], new_watermark: str) -> None:
        logger.info("[TestOracle] log_indexing_end: log_id=%d, status=%s, records=%d, qdrant_pts=%d, es_docs=%d, err_msg=%s, new_watermark=%s",
                    log_id, status, records, qdrant_pts, es_docs, err_msg, new_watermark)

    def close(self) -> None:
        try:
            self._pool.close()
        except Exception:
            pass

# ---------------------------------------------------------------------------
# Real client (Linux / server, thick mode against the production schema)
# ---------------------------------------------------------------------------

class _RealOracleClient:
    """Thin wrapper around oracledb for the production Oracle DB."""

    _SQL_INCREMENTAL = """
SELECT INS_ID as ins_id,
INS_CASE_ID as ins_case_id,
INS_MEM_CD as ins_mem_cd,
INS_MEM_NM as ins_mem_nm,
ICK_ENF_VLTN_TXT as ick_enf_vltn_txt,
ICK_QRY as ick_qry,
STAT_VALUE as stat_value,
ICK_MAP_ID as ick_map_id,
TO_CHAR(ick_crtd_dt, 'YYYY-MM-DD HH24:MI:SS') AS ick_crtd_dt,
TO_CHAR(ick_updt_dt, 'YYYY-MM-DD HH24:MI:SS') AS ick_updt_dt
from INSPNRLV.inspection_dtls@INSPECTION_DB
inner join INSPNRLV.INSP_CHKLST_MAP@INSPECTION_DB on INS_ID=ICK_INSP_ID
inner join INSPNRLV.INSP_WRKFLW_DTLS@INSPECTION_DB on (INS_ID=IWD_MSTR_INSP_ID and IWD_NXT_STAT_ID is null)
left join INSPNRLV.status_mstr@INSPECTION_DB on (IWD_CUR_STAT_ID=STAT_ID)
WHERE
(INS_IS_DEL=0 and ICK_CMP_STAT = 'Not Complied')

"""

    _SQL_ALL_MAP_IDS = """
SELECT DISTINCT ICK_MAP_ID as ick_map_id
from INSPNRLV.inspection_dtls@INSPECTION_DB
inner join INSPNRLV.INSP_CHKLST_MAP@INSPECTION_DB on INS_ID=ICK_INSP_ID
inner join INSPNRLV.INSP_WRKFLW_DTLS@INSPECTION_DB on (INS_ID=IWD_MSTR_INSP_ID and IWD_NXT_STAT_ID is null)
left join INSPNRLV.status_mstr@INSPECTION_DB on (IWD_CUR_STAT_ID=STAT_ID)
WHERE
(INS_IS_DEL=0 and ICK_CMP_STAT = 'Not Complied')
ORDER BY ICK_MAP_ID ASC
"""

    _SQL_INCREMENTAL = _SQL_INCREMENTAL + """
AND
(ick_updt_dt > TO_TIMESTAMP(:since_date, 'YYYY-MM-DD HH24:MI:SS')
OR ick_crtd_dt > TO_TIMESTAMP(:since_date, 'YYYY-MM-DD HH24:MI:SS'))
ORDER BY ick_map_id ASC
"""

    _SQL_ALL = _SQL_INCREMENTAL.replace(
        "(ick_updt_dt > TO_TIMESTAMP(:since_date, 'YYYY-MM-DD HH24:MI:SS')\nOR ick_crtd_dt > TO_TIMESTAMP(:since_date, 'YYYY-MM-DD HH24:MI:SS'))",
        "1=1",
    )

    _COLUMNS = [
        "ins_id", "ins_case_id", "ins_mem_cd", "ins_mem_nm",
        "ick_enf_vltn_txt", "ick_qry", "stat_value",
        "ick_map_id", "ick_crtd_dt", "ick_updt_dt",
    ]

    def __init__(self) -> None:
        from config.settings import settings

        if settings.oracle_thick_mode:
            lib_dir = settings.oracle_client_lib_dir or None
            oracledb.init_oracle_client(lib_dir=lib_dir)

        self._pool = oracledb.create_pool(
            user=settings.user_name,
            password=settings.password,
            dsn=settings.dsn,
            min=1,
            max=4,
            increment=1,
        )
        logger.info("[RealOracle] Connection pool created — DSN=%s", settings.dsn)

    def _run_query(self, sql: str, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        with self._pool.acquire() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()

        results = []
        for row in rows:
            row_dict = dict(zip(self._COLUMNS, row))
            vltn_raw = row_dict.get("ick_enf_vltn_txt")
            qry_raw = row_dict.get("ick_qry")
            row_dict["ick_enf_vltn_txt"] = str(vltn_raw.read() if hasattr(vltn_raw, "read") else vltn_raw or "").strip()
            row_dict["ick_qry"] = str(qry_raw.read() if hasattr(qry_raw, "read") else qry_raw or "").strip()
            results.append(row_dict)
        return results

    def fetch_all_cases(self) -> List[Dict[str, Any]]:
        return self._run_query(self._SQL_ALL, {})

    def fetch_all_map_ids(self) -> List[str]:
        """Return list of all active map_ids from Oracle."""
        results = self._run_query(self._SQL_ALL_MAP_IDS, {})
        return [str(r.get("ick_map_id", "")).strip() for r in results if r.get("ick_map_id")]

    def fetch_updated_cases(self, since_date: str) -> List[Dict[str, Any]]:
        return self._run_query(self._SQL_INCREMENTAL, {"since_date": since_date})

    def fetch_case_by_id(self, case_id: str) -> List[Dict[str, Any]]:
        sql = self._SQL_ALL + " AND i.ins_case_id = :case_id"
        return self._run_query(sql, {"case_id": case_id})

    def fetch_cases_by_member(self, mem_nm: str) -> List[Dict[str, Any]]:
        sql = self._SQL_ALL + " AND UPPER(m.ins_mem_nm) LIKE :pattern"
        return self._run_query(sql, {"pattern": f"%{mem_nm.upper()}%"})

    def log_indexing_start(self, run_type: str, watermark: str) -> int:
        sql = """
            INSERT INTO INDEXING_LOGS (RUN_TYPE, START_TIME, STATUS, WATERMARK)
            VALUES (:run_type, CURRENT_TIMESTAMP, 'RUNNING', :watermark)
            RETURNING LOG_ID INTO :log_id
        """
        with self._pool.acquire() as conn:
            with conn.cursor() as cur:
                log_id_var = cur.var(int)
                cur.execute(sql, {"run_type": run_type, "watermark": watermark, "log_id": log_id_var})
                conn.commit()
                return int(log_id_var.getvalue()[0])

    def log_indexing_end(self, log_id: int, status: str, records: int, qdrant_pts: int, es_docs: int, err_msg: Optional[str], new_watermark: str) -> None:
        sql = """
            UPDATE INDEXING_LOGS
            SET END_TIME = CURRENT_TIMESTAMP,
                STATUS = :status,
                TOTAL_ROWS = :records,
                QDRANT_POINTS = :qdrant_pts,
                ES_DOCS = :es_docs,
                ERROR_MESSAGE = :err_msg,
                WATERMARK = :new_watermark
            WHERE LOG_ID = :log_id
        """
        with self._pool.acquire() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, {
                    "status": status,
                    "records": records,
                    "qdrant_pts": qdrant_pts,
                    "es_docs": es_docs,
                    "err_msg": err_msg or "",
                    "new_watermark": new_watermark,
                    "log_id": log_id
                })
                conn.commit()

    def close(self) -> None:
        try:
            self._pool.close()
        except Exception:
            pass

# ---------------------------------------------------------------------------
# Local Docker client (Windows, thin mode against INSPECTION_CASES_RAW)
# ---------------------------------------------------------------------------
class _LocalDockerOracleClient:
    """Connects to the local Docker Oracle DB and reads from INSPECTION_CASES_RAW."""

    _SQL_INCREMENTAL = """
        SELECT
            INS_ID as ins_id,
            INS_CASE_ID as ins_case_id,
            INS_MEM_CD as ins_mem_cd,
            INS_MEM_NM as ins_mem_nm,
            ICK_ENF_VLTN_TXT as ick_enf_vltn_txt,
            ICK_QRY as ick_qry,
            STAT_VALUE as stat_value,
            ICK_MAP_ID as ick_map_id,
            TO_CHAR(ICK_CRTD_DT, 'YYYY-MM-DD HH24:MI:SS') AS ick_crtd_dt,
            TO_CHAR(ICK_UPDT_DT, 'YYYY-MM-DD HH24:MI:SS') AS ick_updt_dt
        FROM
            INSPECTION_CASES_RAW
        WHERE
            (ICK_UPDT_DT > TO_TIMESTAMP(:since_date, 'YYYY-MM-DD HH24:MI:SS')
            OR ICK_CRTD_DT > TO_TIMESTAMP(:since_date, 'YYYY-MM-DD HH24:MI:SS'))
        ORDER BY
            ICK_MAP_ID ASC
    """

    _SQL_ALL_MAP_IDS = """
        SELECT DISTINCT ICK_MAP_ID as ick_map_id
        FROM INSPECTION_CASES_RAW
        WHERE ICK_MAP_ID IS NOT NULL
        ORDER BY ICK_MAP_ID ASC
    """

    _SQL_ALL = _SQL_INCREMENTAL.replace(
        "(ICK_UPDT_DT > TO_TIMESTAMP(:since_date, 'YYYY-MM-DD HH24:MI:SS')\n            OR ICK_CRTD_DT > TO_TIMESTAMP(:since_date, 'YYYY-MM-DD HH24:MI:SS'))",
        "1=1",
    )

    _COLUMNS = [
        "ins_id", "ins_case_id", "ins_mem_cd", "ins_mem_nm",
        "ick_enf_vltn_txt", "ick_qry", "stat_value",
        "ick_map_id", "ick_crtd_dt", "ick_updt_dt",
    ]

    def __init__(self) -> None:
        from config.settings import settings

        self._pool = oracledb.create_pool(
            user=settings.user_name,
            password=settings.password,
            dsn=settings.dsn,
            min=1,
            max=4,
            increment=1,
        )
        logger.info("[LocalDockerOracle] Connection pool created — DSN=%s", settings.dsn)

    def _run_query(self, sql: str, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        with self._pool.acquire() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()

        results = []
        for row in rows:
            row_dict = dict(zip(self._COLUMNS, row))
            vltn_raw = row_dict.get("ick_enf_vltn_txt")
            qry_raw = row_dict.get("ick_qry")
            row_dict["ick_enf_vltn_txt"] = str(vltn_raw.read() if hasattr(vltn_raw, "read") else vltn_raw or "").strip()
            row_dict["ick_qry"] = str(qry_raw.read() if hasattr(qry_raw, "read") else qry_raw or "").strip()
            results.append(row_dict)
        return results

    def fetch_all_cases(self) -> List[Dict[str, Any]]:
        return self._run_query(self._SQL_ALL, {})

    def fetch_all_map_ids(self) -> List[str]:
        """Return list of all active map_ids from Oracle."""
        results = self._run_query(self._SQL_ALL_MAP_IDS, {})
        return [str(r.get("ick_map_id", "")).strip() for r in results if r.get("ick_map_id")]

    def fetch_updated_cases(self, since_date: str) -> List[Dict[str, Any]]:
        return self._run_query(self._SQL_INCREMENTAL, {"since_date": since_date})

    def fetch_case_by_id(self, case_id: str) -> List[Dict[str, Any]]:
        sql = self._SQL_ALL + " AND INS_CASE_ID = :case_id"
        return self._run_query(sql, {"case_id": case_id})

    def fetch_cases_by_member(self, mem_nm: str) -> List[Dict[str, Any]]:
        sql = self._SQL_ALL + " AND UPPER(INS_MEM_NM) LIKE :pattern"
        return self._run_query(sql, {"pattern": f"%{mem_nm.upper()}%"})

    def log_indexing_start(self, run_type: str, watermark: str) -> int:
        sql = """
            INSERT INTO INDEXING_LOGS (RUN_TYPE, START_TIME, STATUS, WATERMARK)
            VALUES (:run_type, CURRENT_TIMESTAMP, 'RUNNING', :watermark)
            RETURNING LOG_ID INTO :log_id
        """
        with self._pool.acquire() as conn:
            with conn.cursor() as cur:
                log_id_var = cur.var(int)
                cur.execute(sql, {"run_type": run_type, "watermark": watermark, "log_id": log_id_var})
                conn.commit()
                return int(log_id_var.getvalue()[0])

    def log_indexing_end(self, log_id: int, status: str, records: int, qdrant_pts: int, es_docs: int, err_msg: Optional[str], new_watermark: str) -> None:
        sql = """
            UPDATE INDEXING_LOGS
            SET END_TIME = CURRENT_TIMESTAMP,
                STATUS = :status,
                TOTAL_ROWS = :records,
                QDRANT_POINTS = :qdrant_pts,
                ES_DOCS = :es_docs,
                ERROR_MESSAGE = :err_msg,
                WATERMARK = :new_watermark
            WHERE LOG_ID = :log_id
        """
        with self._pool.acquire() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, {
                    "status": status,
                    "records": records,
                    "qdrant_pts": qdrant_pts,
                    "es_docs": es_docs,
                    "err_msg": err_msg or "",
                    "new_watermark": new_watermark,
                    "log_id": log_id
                })
                conn.commit()

    def close(self) -> None:
        try:
            self._pool.close()
        except Exception:
            pass

# ---------------------------------------------------------------------------
# Factory / singleton
# ---------------------------------------------------------------------------
_client: Optional[Any] = None

def get_inspection_oracle_client():
    """Return the appropriate singleton client for the current deployment env."""
    global _client
    if _client is None:
        from config.settings import IS_LOCAL
        if IS_LOCAL:
            _client = _MockOracleClient()
        else:
            try:
                # Use the test client for testing upsert logic
                _client = _TestOracleClient()
            except Exception as exc:
                logger.error("[oracle] Failed to connect to test Oracle DB: %s — falling back to mock", exc)
                _client = _MockOracleClient()
    return _client