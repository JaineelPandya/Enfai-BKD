"""
app/repositories/sat_metadata_repository.py

Oracle repository for SAT case metadata.
Handles CRUD operations for SAT_CIRCULAR_METADATA table.
Follows the same MERGE-based upsert pattern as existing repositories.
"""

import json
from datetime import date, datetime

import oracledb

from db.oracle_connection import OracleConnection
from utils.logger import get_logger

logger = get_logger(__name__)

class TableNotFoundError(Exception):
    """Exception raised when the SAT_CIRCULAR_METADATA table doesn't exist."""
    pass

class SATMetadataRepository:
    """
    Oracle repository for SAT case metadata.
    Handles CRUD operations for SAT_CIRCULAR_METADATA table.
    """

    # ── Table existence check ───────────────────────────────────────────────

    @classmethod
    def table_exists(cls) -> bool:
        """
        Check if SAT_CIRCULAR_METADATA table exists in the database.

        Returns
        -------
        bool
            True if table exists, False otherwise
        """
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT 1 FROM ALL_TABLES
                WHERE TABLE_NAME = 'SAT_CIRCULAR_METADATA'
                AND OWNER = :owner
            """, {'owner': OracleConnection.get_username()})

            return cursor.fetchone() is not None
        except Exception as exc:
            logger.error(f"SATMetadataRepository.table_exists: Error checking table existence: {exc}")
            return False
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @classmethod
    def ensure_table_exists(cls) -> None:
        """
        Ensure SAT_CIRCULAR_METADATA table exists.

        Raises
        ------
        TableNotFoundError
            If the table doesn't exist
        """
        if not cls.table_exists():
            raise TableNotFoundError(
                "SAT_CIRCULAR_METADATA table does not exist in the database. "
                "Please run the SQL script to create the table."
            )

    # ── Write operations ──────────────────────────────────────────────────

    @classmethod
    def upsert(cls, record: dict) -> None:
        """Upsert metadata record with MERGE-based logic."""
        # Check if table exists before attempting operations
        if not cls.table_exists():
            logger.error("SATMetadataRepository.upsert: SAT_CIRCULAR_METADATA table does not exist")
            raise TableNotFoundError(
                "SAT_CIRCULAR_METADATA table does not exist in the database. "
                "Please run the SQL script to create the table."
            )

        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()

            issue_date_raw = record.get("issue_date") or ""
            issue_date: date | None = None
            if issue_date_raw:
                try:
                    issue_date = datetime.strptime(issue_date_raw, "%Y%m%d").date()
                except ValueError:
                    logger.warning(
                        f"SATMetadataRepository.upsert: bad issue_date "
                        f"'{issue_date_raw}' for {record.get('circular_id')!r}"
                    )

            # Declare the issue_date bind type explicitly to handle NULL values
            cursor.setinputsizes(issue_date=oracledb.DB_TYPE_DATE, issue_date2=oracledb.DB_TYPE_DATE)

            cursor.execute(
                """
                MERGE INTO SAT_CIRCULAR_METADATA tgt
                USING (SELECT :circular_id AS CIRCULAR_ID FROM DUAL) src
                ON (tgt.CIRCULAR_ID = src.CIRCULAR_ID)
                WHEN MATCHED THEN
                    UPDATE SET
                        LAST_SEEN_AT = SYSTIMESTAMP,
                        DOCUMENT_URL      = CASE WHEN tgt.METADATA_HASH <> :hash1
                                                 THEN :document_url ELSE tgt.DOCUMENT_URL END,
                        TITLE             = CASE WHEN tgt.METADATA_HASH <> :hash2
                                                 THEN :title        ELSE tgt.TITLE        END,
                        DEPARTMENT        = CASE WHEN tgt.METADATA_HASH <> :hash3
                                                 THEN :department   ELSE tgt.DEPARTMENT   END,
                        CATEGORY          = CASE WHEN tgt.METADATA_HASH <> :hash4
                                                 THEN :category     ELSE tgt.CATEGORY     END,
                        ISSUE_DATE        = CASE WHEN tgt.METADATA_HASH <> :hash5
                                                 THEN :issue_date   ELSE tgt.ISSUE_DATE   END,
                        FILE_TYPE         = CASE WHEN tgt.METADATA_HASH <> :hash6
                                                 THEN :file_type    ELSE tgt.FILE_TYPE    END,
                        STATUS            = CASE WHEN tgt.METADATA_HASH <> :hash7
                                                 THEN 'NEW'         ELSE tgt.STATUS       END,
                        METADATA_HASH     = CASE WHEN tgt.METADATA_HASH <> :hash8
                                                 THEN :hash9        ELSE tgt.METADATA_HASH END,
                        RAW_PAYLOAD       = CASE WHEN tgt.METADATA_HASH <> :hash10
                                                 THEN TO_CLOB(:raw_payload)  ELSE tgt.RAW_PAYLOAD  END,
                        FETCHED_AT        = CASE WHEN tgt.METADATA_HASH <> :hash11
                                                 THEN SYSTIMESTAMP  ELSE tgt.FETCHED_AT   END,
                        APPEAL_NUMBER     = CASE WHEN tgt.METADATA_HASH <> :hash12
                                                 THEN :appeal_number ELSE tgt.APPEAL_NUMBER END,
                        PARTIES           = CASE WHEN tgt.METADATA_HASH <> :hash13
                                                 THEN :parties       ELSE tgt.PARTIES       END,
                        APPELLANT         = CASE WHEN tgt.METADATA_HASH <> :hash14
                                                 THEN :appellant     ELSE tgt.APPELLANT     END,
                        RESPONDENT        = CASE WHEN tgt.METADATA_HASH <> :hash15
                                                 THEN :respondent    ELSE tgt.RESPONDENT    END,
                        COURT             = CASE WHEN tgt.METADATA_HASH <> :hash16
                                                 THEN :court         ELSE tgt.COURT         END,
                        CASE_ID           = CASE WHEN tgt.METADATA_HASH <> :hash17
                                                 THEN :case_id       ELSE tgt.CASE_ID       END
                WHEN NOT MATCHED THEN
                    INSERT (
                        CIRCULAR_ID, DOCUMENT_URL, TITLE, DEPARTMENT, CATEGORY,
                        ISSUE_DATE, FILE_TYPE, SOURCE_NAME, STATUS,
                        FETCHED_AT, REMOTE_UPDATED_AT, LAST_SEEN_AT,
                        METADATA_HASH, RAW_PAYLOAD, APPEAL_NUMBER, PARTIES,
                        APPELLANT, RESPONDENT, COURT, CASE_ID
                    ) VALUES (
                        :circular_id2, :document_url2, :title2, :department2, :category2,
                        :issue_date2, :file_type2, 'SAT', 'NEW',
                        SYSTIMESTAMP, NULL, SYSTIMESTAMP,
                        :hash18, :raw_payload2, :appeal_number2, :parties2,
                        :appellant2, :respondent2, :court2, :case_id2
                    )
                """,
                {
                    "circular_id":   record.get("circular_id"),
                    "hash1":         record.get("metadata_hash"),
                    "document_url":  record.get("document_url"),
                    "hash2":         record.get("metadata_hash"),
                    "title":         record.get("title"),
                    "hash3":         record.get("metadata_hash"),
                    "department":    record.get("department"),
                    "hash4":         record.get("metadata_hash"),
                    "category":      record.get("category"),
                    "hash5":         record.get("metadata_hash"),
                    "issue_date":    issue_date,
                    "hash6":         record.get("metadata_hash"),
                    "file_type":     record.get("file_type"),
                    "hash7":         record.get("metadata_hash"),
                    "hash8":         record.get("metadata_hash"),
                    "hash9":         record.get("metadata_hash"),
                    "hash10":        record.get("metadata_hash"),
                    "raw_payload":   record.get("raw_payload"),
                    "hash11":        record.get("metadata_hash"),
                    "hash12":        record.get("metadata_hash"),
                    "appeal_number": record.get("appeal_number"),
                    "hash13":        record.get("metadata_hash"),
                    "parties":       record.get("parties"),
                    "hash14":        record.get("metadata_hash"),
                    "appellant":     record.get("appellant"),
                    "hash15":        record.get("metadata_hash"),
                    "respondent":    record.get("respondent"),
                    "hash16":        record.get("metadata_hash"),
                    "court":         record.get("court"),
                    "hash17":        record.get("metadata_hash"),
                    "case_id":       record.get("case_id"),
                    "circular_id2":  record.get("circular_id"),
                    "document_url2": record.get("document_url"),
                    "title2":        record.get("title"),
                    "department2":   record.get("department"),
                    "category2":     record.get("category"),
                    "issue_date2":   issue_date,
                    "file_type2":    record.get("file_type"),
                    "hash18":        record.get("metadata_hash"),
                    "raw_payload2":  record.get("raw_payload"),
                    "appeal_number2": record.get("appeal_number"),
                    "parties2":      record.get("parties"),
                    "appellant2":    record.get("appellant"),
                    "respondent2":   record.get("respondent"),
                    "court2":        record.get("court"),
                    "case_id2":      record.get("case_id"),
                },
            )
            conn.commit()
        except Exception as exc:
            conn.rollback()
            logger.error(
                f"SATMetadataRepository.upsert failed for "
                f"{record.get('circular_id')!r}: {exc}"
            )
            raise
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @classmethod
    def mark_processed(cls, circular_id: str) -> None:
        # Check if table exists before attempting operations
        if not cls.table_exists():
            logger.error("SATMetadataRepository.mark_processed: SAT_CIRCULAR_METADATA table does not exist")
            raise TableNotFoundError(
                "SAT_CIRCULAR_METADATA table does not exist in the database. "
                "Please run the SQL script to create the table."
            )
        cls._set_status(circular_id, "PROCESSED")

    @classmethod
    def mark_skipped(cls, circular_id: str) -> None:
        # Check if table exists before attempting operations
        if not cls.table_exists():
            logger.error("SATMetadataRepository.mark_skipped: SAT_CIRCULAR_METADATA table does not exist")
            raise TableNotFoundError(
                "SAT_CIRCULAR_METADATA table does not exist in the database. "
                "Please run the SQL script to create the table."
            )
        cls._set_status(circular_id, "SKIPPED")

    @classmethod
    def _set_status(cls, circular_id: str, status: str) -> None:
        # Check if table exists before attempting operations
        if not cls.table_exists():
            logger.error(f"SATMetadataRepository._set_status: SAT_CIRCULAR_METADATA table does not exist")
            raise TableNotFoundError(
                "SAT_CIRCULAR_METADATA table does not exist in the database. "
                "Please run the SQL script to create the table."
            )

        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE SAT_CIRCULAR_METADATA "
                "SET STATUS = :1, LAST_SEEN_AT = SYSTIMESTAMP "
                "WHERE CIRCULAR_ID = :2",
                (status, circular_id),
            )
            conn.commit()
        except Exception as exc:
            conn.rollback()
            logger.error(
                f"SATMetadataRepository._set_status({circular_id!r}, "
                f"{status!r}) failed: {exc}"
            )
            raise
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    # ── Read operations ───────────────────────────────────────────────────

    @classmethod
    def get_pending(cls, limit: int | None = None) -> list:
        # Check if table exists before attempting operations
        if not cls.table_exists():
            logger.error("SATMetadataRepository.get_pending: SAT_CIRCULAR_METADATA table does not exist")
            raise TableNotFoundError(
                "SAT_CIRCULAR_METADATA table does not exist in the database. "
                "Please run the SQL script to create the table."
            )

        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            sql = (
                "SELECT CIRCULAR_ID, DOCUMENT_URL, TITLE, DEPARTMENT, CATEGORY, "
                "       ISSUE_DATE, FILE_TYPE, SOURCE_NAME, STATUS, "
                "       METADATA_HASH, RAW_PAYLOAD, APPEAL_NUMBER, PARTIES, "
                "       APPELLANT, RESPONDENT, COURT, CASE_ID "
                "FROM SAT_CIRCULAR_METADATA "
                "WHERE STATUS IN ('NEW', 'PENDING') "
                "ORDER BY ISSUE_DATE ASC"
            )
            if limit:
                sql = f"SELECT * FROM ({sql}) WHERE ROWNUM <= :1"
                cursor.execute(sql, [limit])
            else:
                cursor.execute(sql)

            cols = [c[0].lower() for c in cursor.description]
            rows = cursor.fetchall()
            results = []
            for row in rows:
                rec = dict(zip(cols, row))
                if rec.get("raw_payload"):
                    try:
                        rec["raw_payload"] = json.loads(rec["raw_payload"])
                    except (ValueError, TypeError):
                        pass
                results.append(rec)
            return results
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @classmethod
    def get_total_count(cls) -> int:
        # Check if table exists before attempting operations
        if not cls.table_exists():
            logger.error("SATMetadataRepository.get_total_count: SAT_CIRCULAR_METADATA table does not exist")
            raise TableNotFoundError(
                "SAT_CIRCULAR_METADATA table does not exist in the database. "
                "Please run the SQL script to create the table."
            )

        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM SAT_CIRCULAR_METADATA")
            return cursor.fetchone()[0]
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()