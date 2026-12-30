"""These tests need the local database: docker compose up -d --wait"""

from research_team.cli import run_setup
from research_team.config import Settings
from research_team.db import get_company_names


def test_setup_loads_the_five_companies_and_can_run_twice(capsys):
    assert run_setup()
    assert run_setup()
    assert get_company_names(Settings().database_url) == [
        "ABB",
        "Emerson",
        "Rockwell Automation",
        "Schneider Electric",
        "Siemens",
    ]
    assert "Amazon Bedrock was not called" in capsys.readouterr().out


def test_setup_reports_a_database_that_is_not_running(monkeypatch, capsys):
    monkeypatch.setenv("DB_PORT", "1")
    assert not run_setup()
    output = capsys.readouterr().out
    assert "FAILED  Database" in output
    assert "OK      Model" in output
