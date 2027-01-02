import csv
from contextlib import nullcontext

import psycopg
import pytest

from research_team import runs
from research_team.config import PROJECT_FOLDER, Settings
from research_team.db import create_tables
from research_team.loading import save_report
from research_team.servers.connection import open_server_tools


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch, tmp_path):
    """Keep a developer's own .env, AWS settings, reports and database out of the tests."""
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    # The search by meaning needs a download of 90 MB. test_search.py tests it with a small fake.
    monkeypatch.setenv("SEARCH_MODE", "keyword")
    monkeypatch.setenv("DB_NAME", "research_test")
    monkeypatch.setenv("REPORTS_FOLDER", str(tmp_path))


@pytest.fixture(scope="session")
def server_tools():
    """Start the MCP servers once for all tests, because starting them takes a second or two."""
    with open_server_tools(Settings(db_name="research_test", search_mode="keyword")) as tools:
        yield tools


@pytest.fixture
def settings(server_tools, monkeypatch):
    """Settings that point to a new, empty test database.

    The database must be running: docker compose up -d --wait
    """
    monkeypatch.setattr(runs, "open_server_tools", lambda settings: nullcontext(server_tools))
    settings = Settings()
    main_database = Settings(db_name="research").database_url
    with psycopg.connect(main_database, autocommit=True) as connection:
        connection.execute("DROP DATABASE IF EXISTS research_test WITH (FORCE)")
        connection.execute("CREATE DATABASE research_test")
    create_tables(settings.database_url)
    return settings


# The sentences that the sample answer quotes, by company, report year and page.
QUOTED_PAGES = {
    ("siemens", "2026", 9): (
        "The EDA business was a main driver of revenue growth in the software business, while "
        "revenue growth in the automation\nbusiness came primarily from the discrete automation "
        "businesses."
    ),
    ("abb", "2025", 41): (
        "Revenues increased in all divisions except the Machine Automation division, reflecting "
        "strong execution of the order backlog, as well as positive developments in the service "
        "business, led by the Marine & Ports and Energy Industries divisions."
    ),
}


@pytest.fixture
def real_figures(settings):
    """Load the real figures and the few pages the sample needs, so no test needs a download."""
    with (PROJECT_FOLDER / "sources" / "reports.csv").open(encoding="utf-8") as file:
        reports = list(csv.DictReader(file))
    with (PROJECT_FOLDER / "sources" / "figures.csv").open(encoding="utf-8") as file:
        figures = list(csv.DictReader(file))
    for report in reports:
        key = (report["company_id"], report["fiscal_year"])
        pages = [QUOTED_PAGES.get((*key, number), "") for number in range(1, 42)]
        report_figures = [f for f in figures if (f["company_id"], f["report_year"]) == key]
        save_report(settings.database_url, report, pages, report_figures)
