"""Synchronous SQLAlchemy 2.x database engine and session management."""

from collections.abc import Generator
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import get_settings


def is_sqlite_url(database_url: str) -> bool:
    """Return True if the configured SQLAlchemy URL targets SQLite."""
    return make_url(database_url).drivername.startswith("sqlite")


def _enable_sqlite_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
    """Enforce foreign key constraints on every SQLite connection."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def create_db_engine(database_url: str) -> Engine:
    """Create a configured SQLAlchemy engine for SQLite or PostgreSQL."""
    sqlite = is_sqlite_url(database_url)
    connect_args: dict[str, Any] = {"check_same_thread": False} if sqlite else {}

    db_engine = create_engine(
        database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
    )

    if sqlite:
        event.listen(db_engine, "connect", _enable_sqlite_foreign_keys)

    return db_engine


settings = get_settings()
engine = create_db_engine(settings.DATABASE_URL)

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)


def get_db() -> Generator[Session, None, None]:
    """Yield a per-request database session with rollback and cleanup."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
