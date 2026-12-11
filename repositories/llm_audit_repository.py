from db.oracle_connection import OracleConnection


class LLMAuditRepository:

    @staticmethod
    def save(query_text, response_text, execution_time, model_name="llama3"):
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO LLM_AUDIT (QUERY_TEXT, RESPONSE, EXECUTION_TIME, MODEL_NAME)
                VALUES (:1, :2, :3, :4)
                """,
                (query_text, response_text, execution_time, model_name),
            )
            conn.commit()
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()
