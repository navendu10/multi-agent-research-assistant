"""An MCP server that searches the text of the annual reports.

Run it on its own with: uv run python -m research_team.servers.documents
"""

from mcp.server.fastmcp import FastMCP

from research_team.db import get_report_years
from research_team.screening import looks_like_injection
from research_team.servers.connection import get_database_url, get_search_mode
from research_team.tools import REMOVED_PASSAGE, Company, find_passages

server = FastMCP("documents", log_level="WARNING")


@server.tool()
def search_reports(question: str, company: Company, report_year: int) -> list[dict]:
    """Search the text of one annual report. Use it for explanations, such as what drove a
    result. report_year is the fiscal year the report is about. Each result has a page.
    The search matches words. Use a few that the report itself would use, such as "Automation
    revenues increased", and not "reasons", "drivers" or "fiscal year"."""
    database_url = get_database_url()
    years = get_report_years(database_url).get(company, [])
    if report_year not in years:
        raise ValueError(f"There is no {report_year} report for {company}. Use: {years}")

    passages = find_passages(database_url, question, company, report_year, get_search_mode())
    for passage in passages:
        if looks_like_injection(passage["text"]):
            passage["text"] = REMOVED_PASSAGE
    return passages


if __name__ == "__main__":
    server.run()
