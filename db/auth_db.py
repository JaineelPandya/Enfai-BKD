import logging
import oracledb
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base, Session
from config.settings import settings

logger = logging.getLogger(__name__)

Base = declarative_base()

def _create_db_engine():
    db_url = os.environ.get("DATABASE_URL")
    if db_url and "sqlite" in db_url:
        logger.info("Using configured SQLite database: %s", db_url)
        return create_engine(db_url, connect_args={"check_same_thread": False})

    if settings.oracle_thick_mode:
        lib_dir = settings.oracle_client_lib_dir or None
        try:
            oracledb.init_oracle_client(lib_dir=lib_dir)
        except Exception as e:
            if "already initialized" not in str(e).lower():
                logger.warning("Oracle thick mode init warning: %s", e)

    try:
        oracle_engine = create_engine(
            "oracle+oracledb://",
            connect_args={
                "user": settings.DB_USER,
                "password": settings.DB_PASSWORD,
                "dsn": settings.DB_DSN,
            },
            pool_pre_ping=True
        )
        # Test connection immediately
        with oracle_engine.connect() as conn:
            pass
        logger.info("Successfully connected to Oracle DB at %s", settings.DB_DSN)
        return oracle_engine
    except Exception as e:
        logger.warning(
            "Could not connect to Oracle DB at %s (%s). Falling back to SQLite local database.",
            settings.DB_DSN, e
        )
        sqlite_engine = create_engine(
            "sqlite:///./enforcement.db",
            connect_args={"check_same_thread": False}
        )
        return sqlite_engine

import os
engine = _create_db_engine()

# Create tables for SQLite if fallback is active
if "sqlite" in str(engine.url):
    from models.enf_user import User
    from models.enf_otp_txn import Otp
    from models.enf_usr_session import UserSession
    from models.enf_login_aud import LoginAudit
    Base.metadata.create_all(bind=engine)

DATABASE_URL = str(engine.url)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()