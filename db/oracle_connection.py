"""
app/db/oracle_connection.py

Plain connection factory used by the crawler-side repositories
(CircularRepository, IngestionTrackerRepository, SearchAuditRepository,
LLMAuditRepository, SearchHistoryRepository).

All of these share the same Oracle schema as the Inspection AI Search
system (settings.user_name / settings.password / settings.dsn) — see
app/config/settings.py docstring for why the old crawler_oracle_* /
ORACLE_CONFIG split was removed.

NOTE on thick/thin mode: oracledb's thick-vs-thin mode is a process-global
setting. `app.db.oracle_inspection_client` calls `oracledb.init_oracle_client()`
once for the Inspection pipeline; once that has run (or if it's never needed
locally), plain `oracledb.connect()` calls here use whichever mode is active
for the process. No separate init is required here.
"""
import oracledb

from config.settings import settings

# Initialise thick mode once at import time if configured.
# This is safe to call multiple times — oracledb is a no-op on repeat calls.
if settings.oracle_thick_mode:
    _lib_dir = settings.oracle_client_lib_dir or None
    oracledb.init_oracle_client(lib_dir=_lib_dir)


class OracleConnection:

    @staticmethod
    def get_connection():
        return oracledb.connect(
            user=settings.user_name,
            password=settings.password,
            dsn=settings.dsn,
     tcp_connect_timeout=10,   # fail fast instead of hanging forever
        )

    @staticmethod
    def get_username():
        """
        Get the Oracle username from settings.

        Returns
        -------
        str
            The Oracle username configured in settings
        """
        return settings.user_name
