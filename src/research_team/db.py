"""Reads from and writes to the local PostgreSQL database."""

from pathlib import Path

import psycopg

SCHEMA_FILE = Path(__file__).with_name("schema.sql")
CONNECT_TIMEOUT_SECONDS = 5


def create_tables(database_url: str) -> None:
    """Create the tables and add the five companies. Safe to run more than once."""
    with psycopg.connect(database_url, connect_timeout=CONNECT_TIMEOUT_SECONDS) as connection:
        connection.execute(SCHEMA_FILE.read_text(encoding="utf-8"))


def get_company_names(database_url: str) -> list[str]:
    with psycopg.connect(database_url, connect_timeout=CONNECT_TIMEOUT_SECONDS) as connection:
        rows = connection.execute("SELECT name FROM companies ORDER BY name").fetchall()
    return [row[0] for row in rows]
