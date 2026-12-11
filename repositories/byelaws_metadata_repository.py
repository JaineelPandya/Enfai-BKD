"""
app/repositories/byelaws_metadata_repository.py

CRUD for BYELAWS_CIRCULAR_METADATA — the staging table that holds raw crawl
metadata for NSE byelaws/regulations before any download / extraction /
indexing happens. Mirrors NseMetadataRepository exactly (same MERGE-based
upsert / STATUS lifecycle), just retargeted at BYELAWS_CIRCULAR_METADATA.
"""
import json
from datetime import date, datetime

import oracledb

from db.oracle_connection import OracleConnection
from utils.logger import get_logger

logger = get_logger(__name__)


class ByelawsMetadataRepository:

    # ── Write operations ──────────────────────────────────────────────────

    @staticmethod
    def upsert(record: dict) -> None:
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
                        f"ByelawsMetadataRepository.upsert: bad issue_date "
                        f"'{issue_date_raw}' for {record.get('circular_id')!r}"
                    )

            # BUG FIX: when issue_date is None (byelaws has no per-document
            # issue date), the bind defaults to an untyped NULL, which Oracle
            # can't reconcile against the DATE column ISSUE_DATE inside the
            # CASE expression (ORA-00932). Declare the bind type explicitly
            # so a NULL issue_date binds as a typed NULL DATE.
            cursor.setinputsizes(issue_date=oracledb.DB_TYPE_DATE, issue_date2=oracledb.DB_TYPE_DATE)

            cursor.execute(
                """
                MERGE INTO BYELAWS_CIRCULAR_METADATA tgt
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
                                                 THEN SYSTIMESTAMP  ELSE tgt.FETCHED_AT   END
                WHEN NOT MATCHED THEN
                    INSERT (
                        CIRCULAR_ID, DOCUMENT_URL, TITLE, DEPARTMENT, CATEGORY,
                        ISSUE_DATE, FILE_TYPE, SOURCE_NAME, STATUS,
                        FETCHED_AT, REMOTE_UPDATED_AT, LAST_SEEN_AT,
                        METADATA_HASH, RAW_PAYLOAD
                    ) VALUES (
                        :circular_id2, :document_url2, :title2, :department2, :category2,
                        :issue_date2, :file_type2, 'BYELAWS', 'NEW',
                        SYSTIMESTAMP, NULL, SYSTIMESTAMP,
                        :hash12, :raw_payload2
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
                    "circular_id2":  record.get("circular_id"),
                    "document_url2": record.get("document_url"),
                    "title2":        record.get("title"),
                    "department2":   record.get("department"),
                    "category2":     record.get("category"),
                    "issue_date2":   issue_date,
                    "file_type2":    record.get("file_type"),
                    "hash12":        record.get("metadata_hash"),
                    "raw_payload2":  record.get("raw_payload"),
                },
            )
            conn.commit()
        except Exception as exc:
            conn.rollback()
            logger.error(
                f"ByelawsMetadataRepository.upsert failed for "
                f"{record.get('circular_id')!r}: {exc}"
            )
            raise
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def mark_processed(circular_id: str) -> None:
        ByelawsMetadataRepository._set_status(circular_id, "PROCESSED")

    @staticmethod
    def mark_skipped(circular_id: str) -> None:
        ByelawsMetadataRepository._set_status(circular_id, "SKIPPED")

    @staticmethod
    def _set_status(circular_id: str, status: str) -> None:
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE BYELAWS_CIRCULAR_METADATA "
                "SET STATUS = :1, LAST_SEEN_AT = SYSTIMESTAMP "
                "WHERE CIRCULAR_ID = :2",
                (status, circular_id),
            )
            conn.commit()
        except Exception as exc:
            conn.rollback()
            logger.error(
                f"ByelawsMetadataRepository._set_status({circular_id!r}, "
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
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            sql = (
                "SELECT CIRCULAR_ID, DOCUMENT_URL, TITLE, DEPARTMENT, CATEGORY, "
                "       ISSUE_DATE, FILE_TYPE, SOURCE_NAME, STATUS, "
                "       METADATA_HASH, RAW_PAYLOAD "
                "FROM BYELAWS_CIRCULAR_METADATA "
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

    @staticmethod
    def get_total_count() -> int:
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM BYELAWS_CIRCULAR_METADATA")
            return cursor.fetchone()[0]
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()
