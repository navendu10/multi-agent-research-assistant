"""What the tools do: search the reports, look up figures, and calculate.

The MCP servers in servers/ offer the search and the figures to the agents. The calculator needs
no data, so agents use it directly.
"""

from typing import Literal

import psycopg
from langchain_core.tools import ToolException, tool
from psycopg.rows import dict_row

from research_team.db import get_figure_labels, get_report_years
from research_team.embeddings import create_embeddings

Company = Literal["siemens", "rockwell", "abb", "schneider", "emerson"]
Metric = Literal["group_revenue", "automation_revenue", "automation_profit"]
Calculation = Literal["add", "subtract", "multiply", "divide", "percent_of", "percent_change"]

PASSAGES_PER_SEARCH = 8
RESULTS_TO_COMBINE = 30  # How many results of each kind of search to merge.
REMOVED_PASSAGE = "[Removed: this passage looked like an instruction to an AI agent]"


def describe_reports(database_url: str) -> str:
    """Tell an agent which reports exist. Without this, a model guesses the years."""
    revenue_labels = get_figure_labels(database_url, "automation_revenue")
    profit_labels = get_figure_labels(database_url, "automation_profit")
    lines = []
    for company, years in get_report_years(database_url).items():
        line = f"- {company}: {', '.join(str(year) for year in years)}"
        if company in revenue_labels:
            line += f". Automation revenue here means: {revenue_labels[company]}"
        if company in profit_labels:
            line += f". Automation profit here means: {profit_labels[company]}"
        lines.append(line)
    return (
        "These are the only reports, by the fiscal year they cover. A company's latest fiscal"
        " year is the last one listed for it:\n" + "\n".join(lines) + "\n"
    )


@tool
def calculate(calculation: Calculation, first: float, second: float) -> float:
    """Do one calculation. Use it for all arithmetic. subtract is first - second, divide is
    first / second, percent_of is first as a percentage of second (such as profit and revenue, for
    a margin), and percent_change is the change from first (old) to second (new)."""
    if calculation == "add":
        return first + second
    if calculation == "subtract":
        return first - second
    if calculation == "multiply":
        return first * second
    if calculation in ("divide", "percent_of"):
        if second == 0:
            raise ToolException("Cannot divide by zero.")
        return first / second if calculation == "divide" else round(first / second * 100, 1)

    # Only percent_change is left.
    if first == 0:
        raise ToolException("Cannot calculate a percent change from zero.")
    return round((second - first) / abs(first) * 100, 1)


# Send the error messages back to the model, so it can correct itself, instead of stopping.
calculate.handle_tool_error = True


def find_passages(
    database_url: str, question: str, company: str, report_year: int, search_mode: str = "keyword"
) -> list[dict]:
    """Return the best passages. search_mode is "keyword", or "both" to also use the meaning."""
    values = {
        "question": question,
        "company": company,
        "report_year": report_year,
        "limit": RESULTS_TO_COMBINE,
    }
    with psycopg.connect(database_url, row_factory=dict_row) as connection:
        rankings = [connection.execute(SEARCH_BY_WORD, values).fetchall()]
        if search_mode == "both":
            values["embedding"] = next(create_embeddings([question]))
            rankings.append(connection.execute(SEARCH_BY_MEANING, values).fetchall())
    return combine_rankings(rankings)[:PASSAGES_PER_SEARCH]


# plainto_tsquery looks for passages with every word ("a & b"). A long question would then match
# nothing, so "&" (and) becomes "|" (or). The ranking puts the best matches first.
SEARCH_BY_WORD = """
    WITH query AS (
        SELECT replace(plainto_tsquery('english', %(question)s)::text, '&', '|')::tsquery AS words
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

# "<=>" is pgvector's distance between two meanings. The smallest distance is the best match.
SEARCH_BY_MEANING = """
    SELECT reports.title AS report, reports.fiscal_year AS report_year,
           passages.page, passages.text
    FROM passages
    JOIN reports ON reports.id = passages.report_id
    WHERE reports.company_id = %(company)s
      AND reports.fiscal_year = %(report_year)s
    ORDER BY passages.embedding <=> %(embedding)s::vector, passages.id
    LIMIT %(limit)s
"""


def combine_rankings(rankings: list[list[dict]]) -> list[dict]:
    """Merge several lists of passages into one, best first.

    Each list gives a passage points for its place: 1/60 for the first, 1/61 for the second, and
    so on. A passage in both lists gets both, so it moves up. This is a standard method, called
    reciprocal rank fusion. It avoids comparing the scores of two very different searches.
    """
    points: dict[tuple, float] = {}
    passages = {}
    for ranking in rankings:
        for place, passage in enumerate(ranking):
            key = (passage["page"], passage["text"])
            passages[key] = passage
            points[key] = points.get(key, 0) + 1 / (60 + place)
    best_first = sorted(points, key=lambda key: points[key], reverse=True)
    return [passages[key] for key in best_first]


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
