import csv

import pytest

from research_team.config import PROJECT_FOLDER
from research_team.loading import save_report
from research_team.models import get_chat_model
from research_team.single_agent import ask_single_agent, describe_tool_calls
from research_team.tools import calculate

SAMPLE_QUESTION = (
    "How fast did automation revenue grow at Siemens and ABB in their latest fiscal year?"
)


@pytest.mark.parametrize(
    ("calculation", "first", "second", "expected"),
    [
        ("add", 2, 3, 5),
        ("subtract", 2, 3, -1),
        ("multiply", 2, 3, 6),
        ("divide", 3, 2, 1.5),
        ("percent_change", 17788, 19677, 10.6),
        ("percent_change", -100, -50, 50.0),  # A smaller loss is an improvement.
    ],
)
def test_calculate(calculation, first, second, expected):
    inputs = {"calculation": calculation, "first": first, "second": second}
    assert calculate.invoke(inputs) == expected


def test_calculate_tells_the_model_about_a_division_by_zero():
    inputs = {"calculation": "divide", "first": 1, "second": 0}
    assert calculate.invoke(inputs) == "Cannot divide by zero."


def test_the_agent_uses_its_tools_before_it_answers(settings):
    load_real_figures(settings.database_url)
    model = get_chat_model(settings)

    messages = ask_single_agent(SAMPLE_QUESTION, model, settings.database_url)

    assert describe_tool_calls(messages) == [
        "get_figures(company=siemens, metric=automation_revenue)",
        "get_figures(company=abb, metric=automation_revenue)",
        "calculate(calculation=percent_change, first=17788, second=19677)",
        "calculate(calculation=percent_change, first=7692, second=8084)",
    ]
    tool_results = " ".join(message.text for message in messages if message.type == "tool")
    for value in ("17788", "19677", "7692", "8084", "10.6", "5.1"):
        assert value in tool_results
    assert "10.6%, against 5.1%" in messages[-1].text


def load_real_figures(database_url):
    """Load the figures without the report text, so the test needs no download."""
    with (PROJECT_FOLDER / "sources" / "reports.csv").open(encoding="utf-8") as file:
        reports = list(csv.DictReader(file))
    with (PROJECT_FOLDER / "sources" / "figures.csv").open(encoding="utf-8") as file:
        figures = list(csv.DictReader(file))
    for report in reports:
        report_key = (report["company_id"], report["fiscal_year"])
        report_figures = [f for f in figures if (f["company_id"], f["report_year"]) == report_key]
        save_report(database_url, report, [], report_figures)
