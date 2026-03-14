import sqlite3
import pandas as pd
from contextlib import contextmanager
from config.settings import SQLITE_PATH
import pathlib

# Ensure the warehouse directory exists
pathlib.Path(SQLITE_PATH).parent.mkdir(parents=True, exist_ok=True)

@contextmanager
def get_conn():
    """Context manager for SQLite connection — auto-commit, auto-close."""
    conn = sqlite3.connect(SQLITE_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA journal_mode=WAL')   # Write-Ahead Logging for concurrency
    conn.execute('PRAGMA foreign_keys=ON')
    conn.execute('PRAGMA synchronous=NORMAL')
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def query(sql: str, params=None) -> pd.DataFrame:
    """Execute SQL and return DataFrame."""
    with get_conn() as conn:
        return pd.read_sql_query(sql, conn, params=params)

def execute(sql: str, params=None) -> None:
    """Execute a single SQL statement."""
    with get_conn() as conn:
        conn.execute(sql, params or [])

def execute_many(statements: list) -> None:
    """Execute multiple SQL statements in one transaction."""
    with get_conn() as conn:
        for s in statements:
            conn.execute(s)

def load_df(df: pd.DataFrame, table: str, mode: str = 'replace') -> None:
    """Write DataFrame to SQLite table. mode: replace | append"""
    with get_conn() as conn:
        df.to_sql(table, conn, if_exists=mode, index=False)
    print(f'Loaded {len(df):,} rows → {table}')

def table_exists(table: str) -> bool:
    """Check if a table exists in SQLite."""
    result = query(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        params=(table,))
    return len(result) > 0

def list_tables() -> list:
    """Return all table names in the warehouse."""
    df = query("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    return df['name'].tolist()
