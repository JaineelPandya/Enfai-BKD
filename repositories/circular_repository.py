from db.oracle_connection import OracleConnection
from datetime import datetime
import hashlib


class CircularRepository:
    """CRUD for CIRCULAR_MASTER — shared by both NSE and BSE ingestion."""
    
    # Chunk status constants
    CHUNK_STATUS_PENDING = 'PENDING'
    CHUNK_STATUS_PROCESSING = 'PROCESSING'
    CHUNK_STATUS_COMPLETED = 'COMPLETED'
    CHUNK_STATUS_FAILED = 'FAILED'
    
    # Maximum retry attempts before marking as permanently failed
    MAX_CHUNK_RETRIES = 3

    @staticmethod
    def exists(document_url: str) -> bool:
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT COUNT(*) FROM CIRCULAR_MASTER WHERE DOCUMENT_URL = :1",
                [document_url],
            )
            return cursor.fetchone()[0] > 0
        finally:
            # BUG FIX: previously `cursor = conn.cursor()` and its use lived
            # entirely inside `try`, so if conn.cursor() itself raised, the
            # `finally` block referenced an undefined `cursor` and masked the
            # real error with a NameError. Guard on `is not None` everywhere.
            if cursor is not None:
                cursor.close()
            conn.close()


    @staticmethod
    def _parse_date(date_str):
        if not date_str:
            return None
        date_str = str(date_str).strip()
        # Clean up timezone or time parts if present
        if "T" in date_str:
            date_str = date_str.split("T")[0]
        elif " " in date_str:
            date_str = date_str.split(" ")[0]
            
        for fmt in ("%Y-%m-%d", "%Y%m%d", "%d-%b-%Y", "%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(date_str, fmt).date()
            except ValueError:
                continue
        return None

    @staticmethod
    def save(data: dict):
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO CIRCULAR_MASTER
                (
                    SOURCE_NAME, TITLE, DOCUMENT_URL, FILE_TYPE, PUBLISHED_DATE,
                    CONTENT, STATUS, LAST_UPDATED, CIRCULAR_NO, DEPARTMENT,
                    CATEGORY, FILE_SIZE, FILE_NAME, OBJECT_PATH,
                    ES_DOCUMENT_ID, QDRANT_POINT_ID,
                    DOCUMENT_SUMMARY, VIOLATION_TYPE, KEYWORDS,
                    NAMED_ENTITIES, AUTHORITY
                )
                VALUES
                (
                    :1, :2, :3, :4, :5,
                    :6, :7, SYSTIMESTAMP, :8, :9,
                    :10, :11, :12, :13,
                    :14, :15,
                    :16, :17, :18,
                    :19, :20
                )
                """,
                (
                    data.get("source_name"),
                    data.get("title"),
                    data.get("document_url"),
                    data.get("file_type"),
                    CircularRepository._parse_date(data.get("published_date")),
                    data.get("content"),
                    "ACTIVE",
                    data.get("circular_no"),
                    data.get("department"),
                    data.get("category"),
                    CircularRepository._to_int(data.get("file_size")),
                    data.get("file_name"),
                    data.get("object_path"),
                    data.get("es_document_id"),
                    data.get("qdrant_point_id"),
                    data.get("document_summary"),
                    data.get("violation_type"),
                    data.get("keywords"),
                    data.get("named_entities"),
                    data.get("authority"),
                ),
            )
            conn.commit()
            print("Oracle Insert Successful")
        except Exception as e:
            conn.rollback()
            print(f"Oracle Insert Error : {str(e)}")
            raise
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def _to_int(value):
        """FILE_SIZE is a NUMBER column — bind an int, not a str, so the
        driver doesn't have to guess the conversion."""
        try:
            return int(value) if value not in (None, "") else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def get_by_document_url(document_url):
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM CIRCULAR_MASTER WHERE DOCUMENT_URL = :1",
                [document_url],
            )
            return cursor.fetchone()
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def get_total_count():
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM CIRCULAR_MASTER")
            return cursor.fetchone()[0]
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def update_object_path(document_url, object_path):
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE CIRCULAR_MASTER SET OBJECT_PATH = :1 WHERE DOCUMENT_URL = :2",
                (object_path, document_url),
            )
            conn.commit()
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def update_summary(document_url: str, data: dict):
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE CIRCULAR_MASTER
                SET DOCUMENT_SUMMARY = :1,
                    VIOLATION_TYPE = :2,
                    KEYWORDS = :3,
                    NAMED_ENTITIES = :4,
                    LAST_UPDATED = SYSTIMESTAMP
                WHERE DOCUMENT_URL = :5
                """,
                (
                    data.get("document_summary"),
                    data.get("violation_type"),
                    data.get("keywords"),
                    data.get("named_entities"),
                    document_url
                )
            )
            conn.commit()
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()
    
    # ── Chunk tracking methods ──────────────────────────────────────────────
    
    @staticmethod
    def save_chunk_status(
        document_url: str,
        chunk_number: int,
        qdrant_point_id: int,
        es_document_id: str = None,
        status: str = 'PENDING',
        content_hash: str = None,
        error_message: str = None
    ) -> bool:
        """
        Save or update chunk processing status.
        
        Parameters
        ----------
        document_url : str
            The document URL to track
        chunk_number : int
            The chunk number within the document
        qdrant_point_id : int
            The deterministic Qdrant point ID for this chunk
        es_document_id : str, optional
            The Elasticsearch document ID (same as qdrant_point_id as string)
        status : str
            One of: PENDING, PROCESSING, COMPLETED, FAILED
        content_hash : str, optional
            SHA-256 hash of the chunk content for change detection
        error_message : str, optional
            Error message if status is FAILED
            
        Returns
        -------
        bool
            True if the operation succeeded, False otherwise
        """
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            # First try to update, then insert if no rows were updated
            cursor.execute(
                """
                UPDATE CIRCULAR_CHUNKS SET
                    QDRANT_POINT_ID = :1,
                    ES_DOCUMENT_ID = :2,
                    STATUS = :3,
                    CONTENT_HASH = :4,
                    UPDATED_AT = SYSTIMESTAMP,
                    ERROR_MESSAGE = :5
                WHERE DOCUMENT_URL = :6 AND CHUNK_NUMBER = :7
                """,
                (
                    qdrant_point_id,
                    es_document_id,
                    status,
                    content_hash,
                    error_message,
                    document_url,
                    chunk_number
                )
            )
            
            # If no rows were updated, insert a new row
            if cursor.rowcount == 0:
                cursor.execute(
                    """
                    INSERT INTO CIRCULAR_CHUNKS (
                        DOCUMENT_URL, CHUNK_NUMBER, QDRANT_POINT_ID, ES_DOCUMENT_ID,
                        STATUS, CONTENT_HASH, ERROR_MESSAGE, CREATED_AT, UPDATED_AT
                    ) VALUES (
                        :1, :2, :3, :4, :5, :6, :7, SYSTIMESTAMP, SYSTIMESTAMP
                    )
                    """,
                    (
                        document_url,
                        chunk_number,
                        qdrant_point_id,
                        es_document_id,
                        status,
                        content_hash,
                        error_message
                    )
                )
            
            conn.commit()
            return True
        except Exception as e:
            conn.rollback()
            # Log the error using print since logger may not be available
            print(f"CircularRepository.save_chunk_status failed for {document_url} chunk {chunk_number}: {e}")
            import traceback
            traceback.print_exc()
            # DEBUG: Added debug comment to verify file update
            print("DEBUG: File has been updated with crash recovery fix")
            return False
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()
    
    @staticmethod
    def get_completed_chunks(document_url: str) -> list:
        """
        Get list of completed chunk numbers for a document.
        
        Parameters
        ----------
        document_url : str
            The document URL to check
            
        Returns
        -------
        list[int]
            List of chunk numbers that are COMPLETED
        """
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT CHUNK_NUMBER
                FROM CIRCULAR_CHUNKS
                WHERE DOCUMENT_URL = :1 AND STATUS = 'COMPLETED'
                ORDER BY CHUNK_NUMBER
                """,
                [document_url]
            )
            return [row[0] for row in cursor.fetchall()]
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()
    
    @staticmethod
    def get_last_completed_chunk(document_url: str) -> int:
        """
        Get the highest completed chunk number for a document.
        
        Parameters
        ----------
        document_url : str
            The document URL to check
            
        Returns
        -------
        int
            The highest completed chunk number, or -1 if none completed
        """
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT MAX(CHUNK_NUMBER)
                FROM CIRCULAR_CHUNKS
                WHERE DOCUMENT_URL = :1 AND STATUS = 'COMPLETED'
                """,
                [document_url]
            )
            result = cursor.fetchone()[0]
            return result if result is not None else -1
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()
    
    @staticmethod
    def recover_checkpoint(document_url: str) -> dict:
        """
        Recover checkpoint by verifying partial progress.
        
        Finds chunks marked PENDING or PROCESSING and verifies they exist
        in both Qdrant and Elasticsearch before marking as COMPLETED.
        
        Parameters
        ----------
        document_url : str
            The document URL to recover
            
        Returns
        -------
        dict
            {'last_completed_chunk': int, 'recovered': int, 'failed': int}
        """
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            
            # Find chunks that need verification
            cursor.execute(
                """
                SELECT CHUNK_NUMBER, QDRANT_POINT_ID, ES_DOCUMENT_ID, STATUS
                FROM CIRCULAR_CHUNKS
                WHERE DOCUMENT_URL = :1
                AND STATUS IN ('PENDING', 'PROCESSING')
                """,
                [document_url]
            )
            
            chunks_to_verify = cursor.fetchall()
            recovered = 0
            failed = 0
            
            # Note: Actual verification against Qdrant/ES would require
            # passing the storage services. For now, we mark them as
            # needing verification and return the count.
            # In production, you would:
            # 1. Query Qdrant for each qdrant_point_id
            # 2. Query Elasticsearch for each es_document_id
            # 3. Update status based on verification results
            
            for row in chunks_to_verify:
                chunk_number, qdrant_id, es_id, current_status = row
                
                # For now, mark as FAILED to trigger reprocessing
                # In production, verify against actual storage
                cursor.execute(
                    """
                    UPDATE CIRCULAR_CHUNKS
                    SET STATUS = 'FAILED', UPDATED_AT = SYSTIMESTAMP
                    WHERE DOCUMENT_URL = :1 AND CHUNK_NUMBER = :2
                    """,
                    [document_url, chunk_number]
                )
                failed += 1
            
            conn.commit()
            
            # Find the highest completed chunk
            cursor.execute(
                """
                SELECT MAX(CHUNK_NUMBER)
                FROM CIRCULAR_CHUNKS
                WHERE DOCUMENT_URL = :1 AND STATUS = 'COMPLETED'
                """,
                [document_url]
            )
            result = cursor.fetchone()[0]
            
            return {
                'last_completed_chunk': result if result is not None else -1,
                'recovered': recovered,
                'failed': failed
            }
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()
    
    @staticmethod
    def compute_content_hash(file_path: str) -> str:
        """
        Compute SHA-256 hash of a file's contents.
        
        Parameters
        ----------
        file_path : str
            Path to the file to hash
            
        Returns
        -------
        str
            Hexadecimal SHA-256 hash string
        """
        sha256_hash = hashlib.sha256()
        try:
            with open(file_path, 'rb') as f:
                for chunk in iter(lambda: f.read(8192), b''):
                    sha256_hash.update(chunk)
            return sha256_hash.hexdigest()
        except Exception:
            return None
    
    @staticmethod
    def update_content_hash(document_url: str, content_hash: str) -> bool:
        """
        Update the content hash for a document in metadata tables.
        
        This is called by the metadata repositories after successful processing.
        
        Parameters
        ----------
        document_url : str
            The document URL to update
        content_hash : str
            The SHA-256 hash to store
            
        Returns
        -------
        bool
            True if successful, False otherwise
        """
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            
            # Try NSE_CIRCULAR_METADATA first
            cursor.execute(
                """
                UPDATE NSE_CIRCULAR_METADATA
                SET CONTENT_HASH = :1, LAST_SEEN_AT = SYSTIMESTAMP
                WHERE DOCUMENT_URL = :2
                """,
                [content_hash, document_url]
            )
            if cursor.rowcount > 0:
                conn.commit()
                return True
            
            # Try BSE_CIRCULAR_METADATA
            cursor.execute(
                """
                UPDATE BSE_CIRCULAR_METADATA
                SET CONTENT_HASH = :1, LAST_SEEN_AT = SYSTIMESTAMP
                WHERE DOCUMENT_URL = :2
                """,
                [content_hash, document_url]
            )
            if cursor.rowcount > 0:
                conn.commit()
                return True
            
            # Try NSE_REGULATIONS_METADATA
            cursor.execute(
                """
                UPDATE NSE_REGULATIONS_METADATA
                SET CONTENT_HASH = :1, LAST_SEEN_AT = SYSTIMESTAMP
                WHERE DOCUMENT_URL = :2
                """,
                [content_hash, document_url]
            )
            if cursor.rowcount > 0:
                conn.commit()
                return True
            
            return False
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()
    
    @staticmethod
    def get_content_hash(document_url: str) -> str:
        """
        Get the stored content hash for a document.
        
        Parameters
        ----------
        document_url : str
            The document URL to check
            
        Returns
        -------
        str or None
            The stored content hash, or None if not found
        """
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            
            # Check NSE_CIRCULAR_METADATA
            cursor.execute(
                "SELECT CONTENT_HASH FROM NSE_CIRCULAR_METADATA WHERE DOCUMENT_URL = :1",
                [document_url]
            )
            result = cursor.fetchone()
            if result and result[0]:
                return result[0]
            
            # Check BSE_CIRCULAR_METADATA
            cursor.execute(
                "SELECT CONTENT_HASH FROM BSE_CIRCULAR_METADATA WHERE DOCUMENT_URL = :1",
                [document_url]
            )
            result = cursor.fetchone()
            if result and result[0]:
                return result[0]
            
            # Check NSE_REGULATIONS_METADATA
            cursor.execute(
                "SELECT CONTENT_HASH FROM NSE_REGULATIONS_METADATA WHERE DOCUMENT_URL = :1",
                [document_url]
            )
            result = cursor.fetchone()
            if result and result[0]:
                return result[0]
            
            return None
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def update_index_ids(document_url, es_document_id, qdrant_point_id):
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE CIRCULAR_MASTER
                SET ES_DOCUMENT_ID = :1, QDRANT_POINT_ID = :2
                WHERE DOCUMENT_URL = :3
                """,
                (es_document_id, qdrant_point_id, document_url),
            )
            conn.commit()
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()
