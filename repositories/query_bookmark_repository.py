from db.oracle_connection import OracleConnection
from utils.logger import get_logger

logger = get_logger(__name__)


class QueryBookmarkRepository:

    @staticmethod
    def setup():
        """Ensure the QUERY_BOOKMARKS table exists."""
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            
            # Check if table exists
            cursor.execute("SELECT count(*) FROM user_tables WHERE table_name = 'QUERY_BOOKMARKS'")
            if cursor.fetchone()[0] == 0:
                cursor.execute("""
                    CREATE TABLE QUERY_BOOKMARKS (
                        ID NUMBER GENERATED ALWAYS AS IDENTITY,
                        USER_ID VARCHAR2(255),
                        QUERY_TEXT VARCHAR2(1000) NOT NULL,
                        CREATED_AT TIMESTAMP DEFAULT SYSTIMESTAMP,
                        PRIMARY KEY (ID)
                    )
                """)
                conn.commit()
                logger.info("Created QUERY_BOOKMARKS table.")
            else:
                # Alter existing table to add USER_ID if it doesn't exist
                cursor.execute("SELECT count(*) FROM user_tab_cols WHERE table_name = 'QUERY_BOOKMARKS' AND column_name = 'USER_ID'")
                if cursor.fetchone()[0] == 0:
                    cursor.execute("ALTER TABLE QUERY_BOOKMARKS ADD (USER_ID VARCHAR2(255))")
                    conn.commit()
                    logger.info("Added USER_ID column to QUERY_BOOKMARKS table.")
        except Exception as e:
            logger.error(f"Error setting up QUERY_BOOKMARKS table: {str(e)}")
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def add_bookmark(user_id: str, query_text: str):
        QueryBookmarkRepository.setup()
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()

            cursor.execute("SELECT ID FROM QUERY_BOOKMARKS WHERE USER_ID = :1 AND QUERY_TEXT = :2", (user_id, query_text,))
            row = cursor.fetchone()

            if not row:
                cursor.execute(
                    "INSERT INTO QUERY_BOOKMARKS (USER_ID, QUERY_TEXT) VALUES (:1, :2)",
                    (user_id, query_text),
                )
                conn.commit()
        except Exception as e:
            conn.rollback()
            logger.error(f"Error adding bookmark: {str(e)}")
            raise
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def remove_bookmark(user_id: str, bookmark_id: int):
        QueryBookmarkRepository.setup()
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM QUERY_BOOKMARKS WHERE USER_ID = :1 AND ID = :2", (user_id, bookmark_id,))
            conn.commit()
        except Exception as e:
            conn.rollback()
            logger.error(f"Error removing bookmark: {str(e)}")
            raise
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def get_bookmarks(user_id: str, limit: int = 50):
        QueryBookmarkRepository.setup()
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT ID, QUERY_TEXT, CREATED_AT
                FROM QUERY_BOOKMARKS
                WHERE USER_ID = :user_id OR USER_ID IS NULL
                ORDER BY CREATED_AT DESC
                FETCH FIRST :limit ROWS ONLY
                """,
                user_id=user_id, limit=limit,
            )
            columns = [col[0].lower() for col in cursor.description]
            return [dict(zip(columns, row)) for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"Error fetching bookmarks: {str(e)}")
            return []
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()
