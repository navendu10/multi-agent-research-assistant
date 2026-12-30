"""Local PostgreSQL database."""

from importlib.resources import files

import psycopg


def apply_schema(database_url: str) -> None:
    schema = files("research_team").joinpath("schema.sql").read_text(encoding="utf-8")
    with psycopg.connect(database_url, connect_timeout=5) as conn:
        conn.execute(schema)


def company_names(database_url: str) -> list[str]:
    with psycopg.connect(database_url, connect_timeout=5) as conn:
        return [name for (name,) in conn.execute("SELECT name FROM companies ORDER BY name")]
