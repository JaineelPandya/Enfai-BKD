from db.oracle_connection import OracleConnection


class IngestionTrackerRepository:

    @staticmethod
    def get_last_run_date(source_name="NSE"):
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT LAST_RUN_DATE FROM INGESTION_TRACKER WHERE SOURCE_NAME = :1",
                [source_name],
            )
            row = cursor.fetchone()
            return row[0] if row else None
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def update_last_run_date(source_name, run_date):
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT COUNT(*) FROM INGESTION_TRACKER WHERE SOURCE_NAME = :1",
                [source_name],
            )
            count = cursor.fetchone()[0]

            if count == 0:
                cursor.execute(
                    "INSERT INTO INGESTION_TRACKER (SOURCE_NAME, LAST_RUN_DATE) VALUES (:1, :2)",
                    (source_name, run_date),
                )
            else:
                cursor.execute(
                    "UPDATE INGESTION_TRACKER SET LAST_RUN_DATE = :1 WHERE SOURCE_NAME = :2",
                    (run_date, source_name),
                )

            conn.commit()
            print(f"Tracker Updated : {source_name}")
        except Exception as e:
            conn.rollback()
            print(f"Tracker Error : {str(e)}")
            raise
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    @staticmethod
    def initialize_source(source_name="NSE"):
        conn = OracleConnection.get_connection()
        cursor = None
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT COUNT(*) FROM INGESTION_TRACKER WHERE SOURCE_NAME = :1",
                [source_name],
            )
            count = cursor.fetchone()[0]

            if count == 0:
                cursor.execute(
                    "INSERT INTO INGESTION_TRACKER (SOURCE_NAME, LAST_RUN_DATE) "
                    "VALUES (:1, TO_DATE('01-01-1992', 'DD-MM-YYYY'))",
                    [source_name],
                )
                conn.commit()
                print(f"{source_name} initialized")
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()
