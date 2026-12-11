from db.oracle_connection import OracleConnection
from utils.logger import get_logger

logger = get_logger(__name__)


class SearchHistoryRepository:

    @staticmethod
    def setup():
        """Ensure the SEARCH_HISTORY table exists."""
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT count(*) FROM user_tables WHERE table_name = 'SEARCH_HISTORY'")
            if cursor.fetchone()[0] == 0:
                cursor.execute("""
                    CREATE TABLE SEARCH_HISTORY (
                        ID NUMBER GENERATED ALWAYS AS IDENTITY,
                        USER_ID VARCHAR2(255),
                        QUERY_TEXT VARCHAR2(1000) NOT NULL,
                        API_SOURCE VARCHAR2(255),
                        LAST_SEARCHED TIMESTAMP DEFAULT SYSTIMESTAMP,
                        PRIMARY KEY (ID)
                    )
                """)
                conn.commit()
                logger.info("Created SEARCH_HISTORY table.")
            else:
                # Alter existing table to add USER_ID if it doesn't exist
                cursor.execute("SELECT count(*) FROM user_tab_cols WHERE table_name = 'SEARCH_HISTORY' AND column_name = 'USER_ID'")
                if cursor.fetchone()[0] == 0:
                    cursor.execute("ALTER TABLE SEARCH_HISTORY ADD (USER_ID VARCHAR2(255))")
                    conn.commit()
                    logger.info("Added USER_ID column to SEARCH_HISTORY table.")
        except Exception as e:
            logger.error(f"Error setting up SEARCH_HISTORY table: {str(e)}")
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def upsert_query(user_id: str, query_text: str, api_source: str):
        SearchHistoryRepository.setup()
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()

            cursor.execute("SELECT ID FROM SEARCH_HISTORY WHERE QUERY_TEXT = :1", (query_text,))
            row = cursor.fetchone()

            if row:
                cursor.execute(
                    "UPDATE SEARCH_HISTORY SET LAST_SEARCHED = SYSTIMESTAMP, API_SOURCE = :1, USER_ID = :2 WHERE ID = :3",
                    (api_source, user_id, row[0]),
                )
            else:
                cursor.execute(
                    "INSERT INTO SEARCH_HISTORY (USER_ID, QUERY_TEXT, API_SOURCE, LAST_SEARCHED) VALUES (:1, :2, :3, SYSTIMESTAMP)",
                    (user_id, query_text, api_source),
                )

            # Maintain only the top 10 most recent per user
            cursor.execute(
                """
                DELETE FROM SEARCH_HISTORY
                WHERE USER_ID = :1 AND ID NOT IN (
                    SELECT ID FROM (
                        SELECT ID FROM SEARCH_HISTORY
                        WHERE USER_ID = :1
                        ORDER BY LAST_SEARCHED DESC
                    ) WHERE ROWNUM <= 10
                )
                """,
                (user_id, user_id)
            )

            conn.commit()
        except Exception as e:
            conn.rollback()
            logger.error(f"Search History Error: {str(e)}")
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def get_recent_queries(user_id: str, limit: int = 10):
        SearchHistoryRepository.setup()
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT QUERY_TEXT, API_SOURCE, LAST_SEARCHED
                FROM SEARCH_HISTORY
                WHERE USER_ID = :user_id OR USER_ID IS NULL
                ORDER BY LAST_SEARCHED DESC
                FETCH FIRST :limit ROWS ONLY
                """,
                user_id=user_id, limit=limit,
            )
            columns = [col[0].lower() for col in cursor.description]
            return [dict(zip(columns, row)) for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"Error fetching search history: {str(e)}")
            return []
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()
