"""Starts the real MCP servers, as the app does."""

import pytest

from research_team.servers.connection import open_server_tools


def test_the_servers_offer_their_tools_and_close_after_an_error(settings, real_figures):
    with pytest.raises(ConnectionError, match="The model is down"):
        with open_server_tools(settings.database_url) as tools:
            search_reports, get_figures = tools
            assert search_reports.name == "search_reports"
            figures = get_figures.invoke({"company": "abb", "metric": "automation_revenue"})
            assert "8084" in figures
            raise ConnectionError("The model is down")


def test_a_search_for_a_missing_year_names_the_years_that_exist(server_tools, real_figures):
    search_reports = server_tools[0]
    search = {"question": "growth", "company": "siemens", "report_year": 2024}
    result = search_reports.invoke(search)
    assert "There is no 2024 report for siemens. Use: [2025, 2026]" in result


def test_a_wrong_company_is_refused_by_the_server(server_tools):
    result = server_tools[1].invoke({"company": "shoes", "metric": "automation_revenue"})
    assert "Input should be" in result
