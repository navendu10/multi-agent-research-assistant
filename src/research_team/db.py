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


def get_report_years(database_url: str) -> dict[str, list[int]]:
    """Return the years of the loaded reports for each company, such as {"abb": [2024, 2025]}."""
    with psycopg.connect(database_url, connect_timeout=CONNECT_TIMEOUT_SECONDS) as connection:
        rows = connection.execute(
            "SELECT company_id, array_agg(fiscal_year ORDER BY fiscal_year)"
            " FROM reports GROUP BY company_id ORDER BY company_id"
        ).fetchall()
    return dict(rows)


def count_passages(database_url: str) -> tuple[int, int]:
    """Return how many passages are loaded, and how many of them have an embedding."""
    with psycopg.connect(database_url, connect_timeout=CONNECT_TIMEOUT_SECONDS) as connection:
        return connection.execute("SELECT count(*), count(embedding) FROM passages").fetchone()


def get_automation_labels(database_url: str) -> dict[str, str]:
    """Return what each company's automation revenue includes, in its latest report's words."""
    sql = """
        SELECT DISTINCT ON (reports.company_id) reports.company_id, figures.label
        FROM figures JOIN reports ON reports.id = figures.report_id
        WHERE figures.metric = 'automation_revenue'
        ORDER BY reports.company_id, reports.fiscal_year DESC
    """
    with psycopg.connect(database_url) as connection:
        return dict(connection.execute(sql).fetchall())
