"""
app/repositories/nse_regulations_metadata_repository.py

CRUD for NSE_REGULATIONS_METADATA — the dedicated staging table for NSE regulations
documents, providing isolation from NSE circulars and byelaws.

STATUS lifecycle
────────────────
  NEW       → freshly inserted or re-inserted after a hash change
  PROCESSED → document was successfully ingested into CIRCULAR_MASTER
  SKIPPED   → document was intentionally bypassed (duplicate URL,
               unsupported type, etc.)

Deduplication strategy
──────────────────────
`upsert()` uses a MERGE statement:
  • If the CIRCULAR_ID does not exist → INSERT with STATUS = 'NEW'
  • If it exists AND METADATA_HASH changed → UPDATE all fields,
    reset STATUS = 'NEW' so the ingestion service re-processes it
  • If it exists AND hash unchanged → only update LAST_SEEN_AT
    (leave STATUS as-is, so already-processed rows stay PROCESSED)

This repository mirrors the structure of NseMetadataRepository but targets
the dedicated NSE_REGULATIONS_METADATA table for better isolation and
maintainability.
"""
import json
from datetime import date, datetime

from db.oracle_connection import OracleConnection
from utils.logger import get_logger

logger = get_logger(__name__)

class NseRegulationsMetadataRepository:

    # ── Write operations ──────────────────────────────────────────────────

    @staticmethod
    def upsert(record: dict) -> None:
        """
        Insert or update a single canonical metadata record.

        Parameters
        ----------
        record : dict
            Canonical metadata dict as returned by a crawler's fetch_metadata().
            Must contain at least 'circular_id', 'document_url', and
            'metadata_hash'.
        """
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()

            # Convert issue_date string to Python date for Oracle DATE bind
            # Handle multiple formats: YYYYMMDD, ISO format (2026-08-07T00:00:00), yyyy-MM-dd
            # Also handle empty strings (some crawlers like Byelaws don't have issue_date)
            issue_date_raw = record.get("issue_date") or ""
            issue_date: date | None = None
            if issue_date_raw and issue_date_raw.strip():
                try:
                    # Try YYYYMMDD format first
                    issue_date = datetime.strptime(issue_date_raw, "%Y%m%d").date()
                except ValueError:
                    try:
                        # Try ISO format with time component
                        if "T" in issue_date_raw:
                            issue_date = datetime.strptime(issue_date_raw, "%Y-%m-%dT%H:%M:%S").date()
                        else:
                            # Try yyyy-MM-dd format
                            issue_date = datetime.strptime(issue_date_raw, "%Y-%m-%d").date()
                    except ValueError:
                        logger.warning(
                            f"NseRegulationsMetadataRepository.upsert: bad issue_date "
                            f"'{issue_date_raw}' for {record.get('circular_id')!r}"
                        )
            # If issue_date is still None (empty or invalid), use today's date as default
            if issue_date is None:
                issue_date = datetime.now().date()

            # MERGE: avoids a SELECT then INSERT/UPDATE round-trip
            cursor.execute(
                """
                MERGE INTO NSE_REGULATIONS_METADATA tgt
                USING (SELECT :circular_id AS CIRCULAR_ID FROM DUAL) src
                ON (tgt.CIRCULAR_ID = src.CIRCULAR_ID)
                WHEN MATCHED THEN
                    UPDATE SET
                        LAST_SEEN_AT = SYSTIMESTAMP,
                        -- Only update payload / status when the hash changes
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
                        -- Retry tracking fields (reset to 0 on hash change, if columns exist)
                        RETRY_COUNT       = CASE WHEN tgt.METADATA_HASH <> :hash12
                                                 THEN 0 ELSE NVL(tgt.RETRY_COUNT, 0) END,
                        LAST_ERROR        = CASE WHEN tgt.METADATA_HASH <> :hash13
                                                 THEN NULL ELSE NVL(tgt.LAST_ERROR, NULL) END
                WHEN NOT MATCHED THEN
                    INSERT (
                        CIRCULAR_ID, DOCUMENT_URL, TITLE, DEPARTMENT, CATEGORY,
                        ISSUE_DATE, FILE_TYPE, SOURCE_NAME, STATUS,
                        FETCHED_AT, REMOTE_UPDATED_AT, LAST_SEEN_AT,
                        METADATA_HASH, RAW_PAYLOAD
                    ) VALUES (
                        :circular_id2, :document_url2, :title2, :department2, :category2,
                        :issue_date2, :file_type2, 'NSE_REGULATIONS', 'NEW',
                        SYSTIMESTAMP, NULL, SYSTIMESTAMP,
                        :hash14, :raw_payload2
                    )
                """,
                {
                    # WHEN MATCHED binds (need duplicates because Oracle named
                    # binds are positional inside MERGE branches)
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
                    "hash13":        record.get("metadata_hash"),
                    # WHEN NOT MATCHED binds
                    "circular_id2":  record.get("circular_id"),
                    "document_url2": record.get("document_url"),
                    "title2":        record.get("title"),
                    "department2":   record.get("department"),
                    "category2":     record.get("category"),
                    "issue_date2":   issue_date,
                    "file_type2":    record.get("file_type"),
                    "hash14":        record.get("metadata_hash"),
                    "raw_payload2":  record.get("raw_payload"),
                },
            )
            conn.commit()
        except Exception as exc:
            conn.rollback()
            logger.error(
                f"NseRegulationsMetadataRepository.upsert failed for "
                f"{record.get('circular_id')!r}: {exc}"
            )
            raise
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def mark_processed(circular_id: str) -> None:
        """Set STATUS = 'PROCESSED' for a single row."""
        NseRegulationsMetadataRepository._set_status(circular_id, "PROCESSED")

    @staticmethod
    def mark_skipped(circular_id: str) -> None:
        """Set STATUS = 'SKIPPED' for a single row."""
        NseRegulationsMetadataRepository._set_status(circular_id, "SKIPPED")

    @staticmethod
    def _set_status(circular_id: str, status: str) -> None:
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE NSE_REGULATIONS_METADATA "
                "SET STATUS = :1, LAST_SEEN_AT = SYSTIMESTAMP "
                "WHERE CIRCULAR_ID = :2",
                (status, circular_id),
            )
            conn.commit()
        except Exception as exc:
            conn.rollback()
            logger.error(
                f"NseRegulationsMetadataRepository._set_status({circular_id!r}, "
                f"{status!r}) failed: {exc}"
            )
            raise
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    # ── Read operations ───────────────────────────────────────────────────

    @staticmethod
    def get_pending(limit: int | None = None) -> list:
        """
        Return rows with STATUS = 'NEW' or 'PENDING', ordered by ISSUE_DATE.

        Parameters
        ----------
        limit : int | None
            Maximum rows to return.  None = no limit.

        Returns
        -------
        list[dict]  Each dict has lowercase keys matching the canonical shape.
        """
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            sql = (
                "SELECT CIRCULAR_ID, DOCUMENT_URL, TITLE, DEPARTMENT, CATEGORY, "
                "       ISSUE_DATE, FILE_TYPE, SOURCE_NAME, STATUS, "
                "       METADATA_HASH, RAW_PAYLOAD, RETRY_COUNT, LAST_ERROR "
                "FROM NSE_REGULATIONS_METADATA "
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
                # Deserialise raw_payload back to dict if needed by caller
                if rec.get("raw_payload"):
                    try:
                        rec["raw_payload"] = json.loads(rec["raw_payload"])
                    except (ValueError, TypeError):
                        pass
                # Ensure retry_count and last_error exist even if columns don't
                rec.setdefault("retry_count", 0)
                rec.setdefault("last_error", None)
                results.append(rec)
            return results
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def exists_by_url(document_url: str) -> bool:
        """Return True if a row with the given DOCUMENT_URL already exists."""
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT COUNT(*) FROM NSE_REGULATIONS_METADATA "
                "WHERE DOCUMENT_URL = :1",
                [document_url],
            )
            return cursor.fetchone()[0] > 0
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def get_total_count() -> int:
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM NSE_REGULATIONS_METADATA")
            return cursor.fetchone()[0]
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def update_retry_count(circular_id: str, retry_count: int, error_message: str) -> None:
        """
        Update the retry count and last error for a metadata record.

        Parameters
        ----------
        circular_id : str
            The circular ID to update
        retry_count : int
            The new retry count
        error_message : str
            The error message from the last attempt
        """
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            # Check if columns exist first
            cursor.execute("""
                SELECT column_name FROM user_tab_columns
                WHERE table_name = 'NSE_REGULATIONS_METADATA'
                AND column_name IN ('RETRY_COUNT', 'LAST_ERROR')
            """)
            columns = [row[0] for row in cursor.fetchall()]

            if 'RETRY_COUNT' in columns and 'LAST_ERROR' in columns:
                # Both columns exist - update normally
                cursor.execute(
                    """
                    UPDATE NSE_REGULATIONS_METADATA
                    SET RETRY_COUNT = :1, LAST_ERROR = :2, LAST_SEEN_AT = SYSTIMESTAMP
                    WHERE CIRCULAR_ID = :3
                    """,
                    (retry_count, error_message, circular_id),
                )
            elif 'RETRY_COUNT' in columns:
                # Only RETRY_COUNT exists
                cursor.execute(
                    """
                    UPDATE NSE_REGULATIONS_METADATA
                    SET RETRY_COUNT = :1, LAST_SEEN_AT = SYSTIMESTAMP
                    WHERE CIRCULAR_ID = :3
                    """,
                    (retry_count, circular_id),
                )
            elif 'LAST_ERROR' in columns:
                # Only LAST_ERROR exists
                cursor.execute(
                    """
                    UPDATE NSE_REGULATIONS_METADATA
                    SET LAST_ERROR = :1, LAST_SEEN_AT = SYSTIMESTAMP
                    WHERE CIRCULAR_ID = :3
                    """,
                    (error_message, circular_id),
                )
            else:
                # Neither column exists - just update LAST_SEEN_AT
                cursor.execute(
                    """
                    UPDATE NSE_REGULATIONS_METADATA
                    SET LAST_SEEN_AT = SYSTIMESTAMP
                    WHERE CIRCULAR_ID = :1
                    """,
                    (circular_id,),
                )

            conn.commit()
        except Exception as exc:
            conn.rollback()
            logger.error(
                f"Failed to update retry count for {circular_id!r}: {exc}"
            )
            # Don't raise - just log and continue
            # This allows the system to work even without the new columns
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()