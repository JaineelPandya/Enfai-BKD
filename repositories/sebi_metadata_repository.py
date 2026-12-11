"""
app/repositories/sebi_metadata_repository.py

CRUD for SEBI_CIRCULAR_METADATA — the staging table that holds raw crawl
metadata for SEBI Master Circulars + regular Circulars before any download /
extraction / indexing happens. Structurally identical to
NseMetadataRepository / ByelawsMetadataRepository (same MERGE-based upsert /
STATUS lifecycle), just retargeted at SEBI_CIRCULAR_METADATA. CATEGORY
carries the sub-source tag ('Master Circulars' or 'Circulars').
"""
import json
from datetime import date, datetime

import oracledb

from db.oracle_connection import OracleConnection
from utils.logger import get_logger

logger = get_logger(__name__)


def _read_records(cursor) -> list[dict]:
    columns = [column[0].lower() for column in cursor.description]
    records = []
    for row in cursor.fetchall():
        record = dict(zip(columns, row))
        raw_payload = record.get("raw_payload")
        if isinstance(raw_payload, oracledb.LOB):
            record["raw_payload"] = raw_payload = raw_payload.read()
        if raw_payload:
            try:
                record["raw_payload"] = json.loads(raw_payload)
            except (TypeError, ValueError):
                record["raw_payload"] = raw_payload
        records.append(record)
    return records


class SebiMetadataRepository:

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
                        f"SebiMetadataRepository.upsert: bad issue_date "
                        f"'{issue_date_raw}' for {record.get('circular_id')!r}"
                    )

            # BUG FIX (same as ByelawsMetadataRepository): declare the
            # issue_date bind type explicitly so a NULL issue_date (e.g. a
            # detail-page fetch failure) binds as a typed NULL DATE instead
            # of an untyped NULL, which Oracle can't reconcile against the
            # DATE column ISSUE_DATE inside the CASE expression (ORA-00932).
            cursor.setinputsizes(issue_date=oracledb.DB_TYPE_DATE, issue_date2=oracledb.DB_TYPE_DATE)

            cursor.execute(
                """
                MERGE INTO SEBI_CIRCULAR_METADATA tgt
                USING (
                    SELECT :circular_id AS CIRCULAR_ID, :metadata_hash AS METADATA_HASH
                    FROM DUAL
                ) src
                ON (tgt.CIRCULAR_ID = src.CIRCULAR_ID)
                WHEN MATCHED THEN
                    UPDATE SET
                        LAST_SEEN_AT = SYSTIMESTAMP,
                        DOCUMENT_URL      = CASE WHEN DECODE(tgt.METADATA_HASH, src.METADATA_HASH, 0, 1) = 1
                                                 THEN :document_url ELSE tgt.DOCUMENT_URL END,
                        TITLE             = CASE WHEN DECODE(tgt.METADATA_HASH, src.METADATA_HASH, 0, 1) = 1
                                                 THEN :title        ELSE tgt.TITLE        END,
                        DEPARTMENT        = CASE WHEN DECODE(tgt.METADATA_HASH, src.METADATA_HASH, 0, 1) = 1
                                                 THEN :department   ELSE tgt.DEPARTMENT   END,
                        CATEGORY          = CASE WHEN DECODE(tgt.METADATA_HASH, src.METADATA_HASH, 0, 1) = 1
                                                 THEN :category     ELSE tgt.CATEGORY     END,
                        ISSUE_DATE        = CASE WHEN DECODE(tgt.METADATA_HASH, src.METADATA_HASH, 0, 1) = 1
                                                 THEN :issue_date   ELSE tgt.ISSUE_DATE   END,
                        FILE_TYPE         = CASE WHEN DECODE(tgt.METADATA_HASH, src.METADATA_HASH, 0, 1) = 1
                                                 THEN :file_type    ELSE tgt.FILE_TYPE    END,
                        STATUS            = CASE WHEN DECODE(tgt.METADATA_HASH, src.METADATA_HASH, 0, 1) = 1
                                                 THEN 'NEW'         ELSE tgt.STATUS       END,
                        METADATA_HASH     = src.METADATA_HASH,
                        RAW_PAYLOAD       = CASE WHEN DECODE(tgt.METADATA_HASH, src.METADATA_HASH, 0, 1) = 1
                                                 THEN TO_CLOB(:raw_payload)  ELSE tgt.RAW_PAYLOAD  END,
                        FETCHED_AT        = CASE WHEN DECODE(tgt.METADATA_HASH, src.METADATA_HASH, 0, 1) = 1
                                                 THEN SYSTIMESTAMP  ELSE tgt.FETCHED_AT   END
                WHEN NOT MATCHED THEN
                    INSERT (
                        CIRCULAR_ID, DOCUMENT_URL, TITLE, DEPARTMENT, CATEGORY,
                        ISSUE_DATE, FILE_TYPE, SOURCE_NAME, STATUS,
                        FETCHED_AT, REMOTE_UPDATED_AT, LAST_SEEN_AT,
                        METADATA_HASH, RAW_PAYLOAD
                    ) VALUES (
                        :circular_id2, :document_url2, :title2, :department2, :category2,
                        :issue_date2, :file_type2, 'SEBI', 'NEW',
                        SYSTIMESTAMP, NULL, SYSTIMESTAMP,
                        src.METADATA_HASH, :raw_payload2
                    )
                """,
                {
                    "circular_id":   record.get("circular_id"),
                    "metadata_hash": record.get("metadata_hash"),
                    "document_url":  record.get("document_url"),
                    "title":         record.get("title"),
                    "department":    record.get("department"),
                    "category":      record.get("category"),
                    "issue_date":    issue_date,
                    "file_type":     record.get("file_type"),
                    "raw_payload":   record.get("raw_payload"),
                    "circular_id2":  record.get("circular_id"),
                    "document_url2": record.get("document_url"),
                    "title2":        record.get("title"),
                    "department2":   record.get("department"),
                    "category2":     record.get("category"),
                    "issue_date2":   issue_date,
                    "file_type2":    record.get("file_type"),
                    "raw_payload2":  record.get("raw_payload"),
                },
            )
            conn.commit()
        except Exception as exc:
            conn.rollback()
            logger.error(
                f"SebiMetadataRepository.upsert failed for "
                f"{record.get('circular_id')!r}: {exc}"
            )
            raise
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def mark_processed(circular_id: str) -> None:
        SebiMetadataRepository._set_status(circular_id, "PROCESSED")

    @staticmethod
    def mark_pending(circular_id: str) -> None:
        SebiMetadataRepository._set_status(circular_id, "PENDING")

    @staticmethod
    def mark_skipped(circular_id: str) -> None:
        SebiMetadataRepository._set_status(circular_id, "SKIPPED")

    @staticmethod
    def _set_status(circular_id: str, status: str) -> None:
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE SEBI_CIRCULAR_METADATA "
                "SET STATUS = :1, LAST_SEEN_AT = SYSTIMESTAMP "
                "WHERE CIRCULAR_ID = :2",
                (status, circular_id),
            )
            if cursor.rowcount != 1:
                raise RuntimeError(f"Expected one SEBI staging row for {circular_id!r}, updated {cursor.rowcount}")
            conn.commit()
        except Exception as exc:
            conn.rollback()
            logger.error(
                f"SebiMetadataRepository._set_status({circular_id!r}, "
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
                "FROM SEBI_CIRCULAR_METADATA "
                "WHERE STATUS IN ('NEW', 'PENDING') "
                "ORDER BY ISSUE_DATE ASC"
            )
            if limit:
                sql = f"SELECT * FROM ({sql}) WHERE ROWNUM <= :1"
                cursor.execute(sql, [limit])
            else:
                cursor.execute(sql)

            return _read_records(cursor)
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
            cursor.execute("SELECT COUNT(*) FROM SEBI_CIRCULAR_METADATA")
            return cursor.fetchone()[0]
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()
    @staticmethod
    def get_pending_by_id(circular_ids: list, *, include_terminal: bool = False) -> list:
        if not circular_ids:
            return []

        conn = OracleConnection.get_connection()
        cursor = None

        try:
            cursor = conn.cursor()

            placeholders = ", ".join(
                f":id{i}" for i in range(len(circular_ids))
            )
            status_filter = "" if include_terminal else "AND STATUS IN ('NEW', 'PENDING') "

            sql = (
                "SELECT CIRCULAR_ID, DOCUMENT_URL, TITLE, DEPARTMENT, CATEGORY, "
                "ISSUE_DATE, FILE_TYPE, SOURCE_NAME, STATUS, "
                "METADATA_HASH, RAW_PAYLOAD "
                "FROM SEBI_CIRCULAR_METADATA "
                f"WHERE CIRCULAR_ID IN ({placeholders}) "
                f"{status_filter}"
                "ORDER BY ISSUE_DATE ASC"
            )

            params = {f"id{i}": value for i, value in enumerate(circular_ids)}

            cursor.execute(sql, params)

            return _read_records(cursor)

        finally:
            if cursor is not None:
                cursor.close()
            conn.close()
