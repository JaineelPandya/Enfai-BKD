from db.oracle_connection import OracleConnection


class SearchAuditRepository:

    @staticmethod
    def log_search(search_text, elastic_count, semantic_count, hybrid_count):
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO SEARCH_AUDIT (SEARCH_TEXT, SEARCH_TIME, ELASTIC_COUNT, SEMANTIC_COUNT, HYBRID_COUNT)
                VALUES (:1, SYSTIMESTAMP, :2, :3, :4)
                """,
                (search_text, elastic_count, semantic_count, hybrid_count),
            )
            conn.commit()
            print("Search Audit Saved")
        except Exception as e:
            conn.rollback()
            print(f"Search Audit Error : {str(e)}")
            raise
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()
