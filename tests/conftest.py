import psycopg
import pytest

from research_team.config import Settings
from research_team.db import create_tables


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch, tmp_path):
    """Keep a developer's own .env, AWS settings, reports and database out of the tests."""
    monkeypatch.chdir(tmp_path)
    for name in ("MODEL_MODE", "BEDROCK_MODEL_ID", "AWS_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DB_NAME", "research_test")
    monkeypatch.setenv("REPORTS_FOLDER", str(tmp_path))


@pytest.fixture
def settings():
    """Settings that point to a new, empty test database.

    The database must be running: docker compose up -d --wait
    """
    settings = Settings()
    main_database = Settings(db_name="research").database_url
    with psycopg.connect(main_database, autocommit=True) as connection:
        connection.execute("DROP DATABASE IF EXISTS research_test WITH (FORCE)")
        connection.execute("CREATE DATABASE research_test")
    create_tables(settings.database_url)
    return settings
