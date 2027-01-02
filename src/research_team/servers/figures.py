"""An MCP server that looks up key figures, such as revenue and profit.

Run it on its own with: uv run python -m research_team.servers.figures
"""

from mcp.server.fastmcp import FastMCP

from research_team.servers.connection import get_database_url
from research_team.tools import Company, Metric, find_figures

server = FastMCP("figures", log_level="WARNING")


@server.tool()
def get_figures(company: Company, metric: Metric) -> list[dict]:
    """Look up a key figure for every year available, in millions. Use it for all revenue and
    profit numbers. A year can appear twice if a later report restated it: compare years
    using values from the same report. The label says what the company includes."""
    return find_figures(get_database_url(), company, metric)


if __name__ == "__main__":
    server.run()
