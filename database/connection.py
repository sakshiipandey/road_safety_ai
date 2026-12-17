"""
ROADGUARD AI (Version 1.0) — SQLite Database Connection & Transaction Management.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from config import settings


def resolve_sqlite_path(database_url: Optional[str] = None) -> str:
    """Extract filesystem path (or :memory:) from a SQLite database URL."""
    url = database_url or settings.DATABASE_URL
    if url == "sqlite:///:memory:":
        return ":memory:"
    if url.startswith("sqlite:///"):
        raw = url[len("sqlite:///"):]
        path = Path(raw)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent.parent / path
        path.parent.mkdir(parents=True, exist_ok=True)
        return str(path)
    # Fallback to local SQLite path if non-SQLite URL is supplied without external driver
    fallback = settings.DATA_DIR / "roadguard.db"
    fallback.parent.mkdir(parents=True, exist_ok=True)
    return str(fallback)


def create_connection(database_url: Optional[str] = None) -> sqlite3.Connection:
    """Open a SQLite connection with Row factory and foreign-key enforcement."""
    db_path = resolve_sqlite_path(database_url)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def get_db(database_url: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a transactional SQLite connection."""
    conn = create_connection(database_url)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
