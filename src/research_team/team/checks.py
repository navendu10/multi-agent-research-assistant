"""Checks that need no language model, so they give the same result every time.

The verifier runs these first. They catch wrong numbers, pages, quotes and sums. The model then
judges what code cannot, such as whether a statement says more than its source.
"""

import math
import re

import psycopg
from langchain_core.tools import ToolException

from research_team.team.formats import Draft, Evidence, Problem, Statement
from research_team.tools import calculate

SHORTEST_QUOTE = 20  # Characters. A shorter quote could match by chance.
TEXT_AROUND_QUOTE = 400  # Characters before and after it.
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def check_draft(draft: Draft, evidence: list[Evidence], database_url: str) -> list[Problem]:
    evidence_by_id = {item.id: item for item in evidence}
    problems = []
    for number, statement in enumerate(draft.statements, start=1):
        problem = check_statement(statement, evidence_by_id, database_url)
        if problem:
            kind, reason = problem
            problems.append(Problem(statement_number=number, kind=kind, reason=reason))
    return problems


def find_left_out_tasks(
    draft: Draft, evidence: list[Evidence], tasks: dict[int, str], unfinished: list[int]
) -> Problem | None:
    """Every task that the user approved must be answered or listed as missing.

    Code lists the unfinished tasks itself, so the writer does not have to.
    """
    cited_ids = [id for statement in draft.statements for id in statement.evidence_ids]
    listed_as_missing = {part.task_number for part in draft.missing}
    left_out = [
        f"task {number} ({instruction})"
        for number, instruction in tasks.items()
        if number not in listed_as_missing
        and number not in unfinished
        and not is_task_answered(number, cited_ids, evidence, last_approved_task=max(tasks))
    ]
    if not left_out:
        return None
    return Problem(
        statement_number=0,
        kind="wording",
        reason=f"The answer leaves out {', '.join(left_out)}. Use the evidence of that task, or "
        "list it as missing if its evidence does not help.",
    )


def is_task_answered(
    task_number: int, cited_ids: list[str], evidence: list[Evidence], last_approved_task: int
) -> bool:
    """Check whether the cited evidence comes from this task, or from later research for it.

    Later tasks are extra research to fix a problem. They count if they found the same kind of
    thing about the same company.
    """

    def describe(item: Evidence) -> tuple[str, bool]:
        return item.company, item.kind == "quote"

    found_by_task = {describe(item) for item in evidence if get_task_number(item) == task_number}
    for item in evidence:
        if item.id not in cited_ids:
            continue
        if get_task_number(item) == task_number:
            return True
        is_later_research = get_task_number(item) > last_approved_task
        if is_later_research and (not found_by_task or describe(item) in found_by_task):
            return True
    return False


def get_task_number(item: Evidence) -> int:
    """Evidence "T4-1" is the first finding of task 4."""
    return int(item.id.removeprefix("T").split("-")[0])


def check_statement(
    statement: Statement, evidence_by_id: dict[str, Evidence], database_url: str
) -> tuple[str, str] | None:
    """Return the first problem as (kind, reason), or None if there is none."""
    if not statement.evidence_ids:
        return "wording", "The statement cites no evidence."

    unknown_ids = [id for id in statement.evidence_ids if id not in evidence_by_id]
    if unknown_ids:
        return "wording", f"This evidence does not exist: {', '.join(unknown_ids)}."

    cited = [evidence_by_id[id] for id in statement.evidence_ids]
    for item in cited:
        reason = find_evidence_error(item, list(evidence_by_id.values()), database_url)
        if reason:
            return "evidence", f"{item.id}: {reason}"

    wrong_reasons = find_wrong_reasons(statement, cited)
    if wrong_reasons:
        # If the right reason was already found, the writer only has to use it.
        was_found = any(item.about == statement.explains for item in evidence_by_id.values())
        return "wording" if was_found else "evidence", wrong_reasons

    unsupported = find_unsupported_numbers(statement.text, cited)
    if unsupported:
        advice = [suggest_source(number, list(evidence_by_id.values())) for number in unsupported]
        return "wording", f"Not in the cited evidence: {', '.join(advice)}."
    return None


def find_wrong_reasons(statement: Statement, cited: list[Evidence]) -> str | None:
    """A reason for higher orders, or for a growing market, does not explain revenue.

    A change in what a figure includes ("scope") can explain a change in any result.
    """
    if statement.explains is None:
        return None
    wrong = [
        f"{item.id} is about {item.about}"
        for item in cited
        if item.kind == "quote" and item.about not in (statement.explains, "scope")
    ]
    return (
        f"The statement explains {statement.explains}, but {', '.join(wrong)}." if wrong else None
    )


def find_rejected_evidence(evidence: list[Evidence], database_url: str) -> dict[str, str]:
    """Return the reason for each piece of evidence that fails its check, by its id."""
    errors = {item.id: find_evidence_error(item, evidence, database_url) for item in evidence}
    return {id: error for id, error in errors.items() if error}


def find_evidence_error(
    item: Evidence, all_evidence: list[Evidence], database_url: str
) -> str | None:
    if item.kind == "quote":
        return check_quote(item, database_url)
    if item.kind == "figure":
        return check_figure(item, database_url)
    return check_calculation(item, all_evidence, database_url)


def check_quote(item: Evidence, database_url: str) -> str | None:
    if not item.quote or len(item.quote) < SHORTEST_QUOTE:
        return "The quote is missing or too short to check."
    page_text = read_page(database_url, item.company, item.report_year, item.page)
    if simplify(item.quote) not in simplify(page_text):
        return f"The quote is not on page {item.page} of the {item.report_year} report."
    return None


def check_figure(item: Evidence, database_url: str) -> str | None:
    page = find_figure_page(item, database_url)
    if page is None:
        return (
            f"{item.value:,g} is not a figure for fiscal {item.fiscal_year} in the"
            f" {item.report_year} report of {item.company}."
        )
    if item.page != page:
        return f"The figure is on page {page}, not on page {item.page}."
    return None


def find_figure_page(item: Evidence, database_url: str) -> int | None:
    """Return the page of a figure, or None if the figures table does not contain it."""
    sql = """
        SELECT figures.page FROM figures JOIN reports ON reports.id = figures.report_id
        WHERE reports.company_id = %s AND reports.fiscal_year = %s
          AND figures.fiscal_year = %s AND figures.value_millions = %s
    """
    values = (item.company, item.report_year, item.fiscal_year, item.value)
    with psycopg.connect(database_url) as connection:
        row = connection.execute(sql, values).fetchone()
    return row[0] if row else None


def check_calculation(
    item: Evidence, all_evidence: list[Evidence], database_url: str
) -> str | None:
    if item.calculation is None or item.value is None:
        return "The calculation is missing."

    figures = [
        other
        for other in all_evidence
        if other.kind == "figure" and check_figure(other, database_url) is None
    ]
    if item.calculation.calculation == "percent_change":
        reason = check_growth_years(item, figures)
        if reason:
            return reason

    known_numbers = find_known_numbers(figures, all_evidence)
    for number in (item.calculation.first, item.calculation.second):
        if number not in known_numbers:
            return f"The calculation uses {number:g}, which has not been checked."

    result = repeat_calculation(item)
    if result is None or not is_close(result, item.value):
        return f"The value {item.value:g} is not the result of the calculation."
    return None


def check_growth_years(item: Evidence, figures: list[Evidence]) -> str | None:
    """Growth must compare two years of one company, as given in one report.

    Companies restate earlier years. Mixing reports would then compare different businesses.
    """
    for new in figures:
        for old in figures:
            if (
                new.company == old.company == item.company
                and new.report_year == old.report_year
                and new.fiscal_year == item.fiscal_year
                and old.fiscal_year == item.fiscal_year - 1
                and new.value == item.calculation.second
                and old.value == item.calculation.first
            ):
                return None
    return "Growth must compare a year with the year before it, using figures from one report."


def find_known_numbers(figures: list[Evidence], all_evidence: list[Evidence]) -> set[float]:
    """Return the numbers a calculation may use: checked figures, and results based on them."""
    known = {figure.value for figure in figures}
    known.add(100)  # To turn a ratio into a percentage.

    calculations = [other for other in all_evidence if other.calculation]
    # Each pass can confirm results that build on the pass before it.
    for _ in calculations:
        for other in calculations:
            inputs = {other.calculation.first, other.calculation.second}
            result = repeat_calculation(other)
            if inputs <= known and result is not None and other.value is not None:
                if is_close(result, other.value):
                    known.add(other.value)
    return known


def repeat_calculation(item: Evidence) -> float | None:
    try:
        return calculate.func(**item.calculation.model_dump())
    except ToolException:  # Such as a division by zero.
        return None


def is_close(first: float, second: float) -> bool:
    """Allow for rounding: the difference may be at most 0.5%."""
    return math.isclose(first, second, rel_tol=0.005)


def find_unsupported_numbers(text: str, cited: list[Evidence]) -> list[str]:
    """Return the numbers in the text that the cited evidence does not contain."""
    supported: set[float] = set()
    for item in cited:
        # The claim is left out, because a model wrote it and nothing has checked it.
        supported.update(to_number(number) for number in NUMBER.findall(item.quote or ""))
        supported.add(item.fiscal_year)
        if item.report_year is not None:
            supported.add(item.report_year)  # As in "the 2025 report".
        if item.value is not None:
            supported.add(abs(item.value))
        if item.calculation:
            supported.update([abs(item.calculation.first), abs(item.calculation.second)])

    unsupported = []
    for number in NUMBER.findall(text):
        # "10.6" is a fair way to write 10.62, so round to as many decimals as the text uses.
        decimals = len(number.partition(".")[2])
        if to_number(number) not in {round(value, decimals) for value in supported}:
            unsupported.append(number)
    return unsupported


def suggest_source(number: str, evidence: list[Evidence]) -> str:
    """Name the evidence that contains the number, so the writer knows what to cite."""
    sources = [item.id for item in evidence if not find_unsupported_numbers(number, [item])]
    return f"{number} (it is in {' and '.join(sources)})" if sources else f"{number} (in none)"


def to_number(text: str) -> float:
    return float(text.replace(",", ""))


def read_surrounding_text(item: Evidence, database_url: str) -> str:
    """Return the quote with the text around it, so the verifier can see what it is about."""
    page_text = " ".join(read_page(database_url, item.company, item.report_year, item.page).split())
    start = simplify(page_text).find(simplify(item.quote))
    return page_text[
        max(0, start - TEXT_AROUND_QUOTE) : start + len(item.quote) + TEXT_AROUND_QUOTE
    ]


def read_page(database_url: str, company: str, report_year: int, page: int) -> str:
    """Return the text of one page, or nothing if the report has no such page."""
    sql = """
        SELECT passages.text FROM passages JOIN reports ON reports.id = passages.report_id
        WHERE reports.company_id = %s AND reports.fiscal_year = %s AND passages.page = %s
        ORDER BY passages.id
    """
    with psycopg.connect(database_url) as connection:
        rows = connection.execute(sql, (company, report_year, page)).fetchall()
    return "\n".join(row[0] for row in rows)


def read_report(database_url: str, company: str, report_year: int) -> list[str]:
    """Return the text of each page of a report."""
    sql = """
        SELECT string_agg(passages.text, E'\\n' ORDER BY passages.id)
        FROM passages JOIN reports ON reports.id = passages.report_id
        WHERE reports.company_id = %s AND reports.fiscal_year = %s
        GROUP BY passages.page ORDER BY passages.page
    """
    with psycopg.connect(database_url) as connection:
        rows = connection.execute(sql, (company, report_year)).fetchall()
    return [row[0] for row in rows]


def simplify(text: str) -> str:
    """Ignore line breaks, extra spaces and the style of quotation marks."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return " ".join(text.split()).lower()
