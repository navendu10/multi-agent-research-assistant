"""What the tools do: search the reports, look up figures, and calculate.

The MCP servers in servers/ offer the search and the figures to the agents. The calculator needs
no data, so agents use it directly.
"""

from typing import Literal

import psycopg
from langchain_core.tools import ToolException, tool
from psycopg.rows import dict_row

from research_team.db import get_report_years

Company = Literal["siemens", "rockwell", "abb", "schneider", "emerson"]
Metric = Literal["group_revenue", "automation_revenue", "automation_profit"]
Calculation = Literal["add", "subtract", "multiply", "divide", "percent_change"]

PASSAGES_PER_SEARCH = 8
REMOVED_PASSAGE = "[Removed: this passage looked like an instruction to an AI agent]"


def describe_reports(database_url: str) -> str:
    """Tell an agent which reports exist. Without this, a model guesses the years."""
    lines = [
        f"- {company}: {', '.join(str(year) for year in years)}"
        for company, years in get_report_years(database_url).items()
    ]
    return (
        "These are the only reports, by the fiscal year they cover. A company's latest fiscal"
        " year is the last one listed for it:\n" + "\n".join(lines) + "\n"
    )


@tool
def calculate(calculation: Calculation, first: float, second: float) -> float:
    """Do one calculation. Use it for all arithmetic. subtract is first - second, divide is
    first / second, and percent_change is the change from first (old) to second (new)."""
    if calculation == "add":
        return first + second
    if calculation == "subtract":
        return first - second
    if calculation == "multiply":
        return first * second
    if calculation == "divide":
        if second == 0:
            raise ToolException("Cannot divide by zero.")
        return first / second

    # Only percent_change is left.
    if first == 0:
        raise ToolException("Cannot calculate a percent change from zero.")
    return round((second - first) / abs(first) * 100, 1)


# Send the error messages back to the model, so it can correct itself, instead of stopping.
calculate.handle_tool_error = True


def find_passages(database_url: str, question: str, company: str, report_year: int) -> list[dict]:
    """Return the passages that best match any of the words in the question."""
    # plainto_tsquery looks for passages with every word ("a & b"). A long question would then
    # match nothing, so "&" (and) becomes "|" (or). The ranking puts the best matches first.
    sql = """
        WITH query AS (
            SELECT replace(plainto_tsquery('english', %(question)s)::text, '&', '|')::tsquery
                AS words
        )
        SELECT reports.title AS report, reports.fiscal_year AS report_year,
               passages.page, passages.text
        FROM query, passages
        JOIN reports ON reports.id = passages.report_id
        WHERE reports.company_id = %(company)s
          AND reports.fiscal_year = %(report_year)s
          AND passages.search_words @@ query.words
        ORDER BY ts_rank_cd(passages.search_words, query.words) DESC, passages.id
        LIMIT %(limit)s
    """
    values = {
        "question": question,
        "company": company,
        "report_year": report_year,
        "limit": PASSAGES_PER_SEARCH,
    }
    with psycopg.connect(database_url, row_factory=dict_row) as connection:
        return connection.execute(sql, values).fetchall()


def find_figures(database_url: str, company: str, metric: str) -> list[dict]:
    sql = """
        SELECT figures.fiscal_year, figures.label, figures.value_millions::float,
               companies.currency, reports.title AS report,
               reports.fiscal_year AS report_year, figures.page
        FROM figures
        JOIN reports ON reports.id = figures.report_id
        JOIN companies ON companies.id = reports.company_id
        WHERE reports.company_id = %(company)s AND figures.metric = %(metric)s
        ORDER BY reports.fiscal_year, figures.fiscal_year
    """
    with psycopg.connect(database_url, row_factory=dict_row) as connection:
        return connection.execute(sql, {"company": company, "metric": metric}).fetchall()
