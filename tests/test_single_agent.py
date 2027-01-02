import pytest

from research_team.run_log import RunLog
from research_team.runs import ask_the_single_agent
from research_team.tools import calculate, find_figures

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
        ("percent_of", 3753, 19677, 19.1),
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


def test_the_agent_uses_its_tools_before_it_answers(settings, real_figures):
    run_id, answer = ask_the_single_agent(SAMPLE_QUESTION, settings)

    run = RunLog(settings.database_url, run_id).read()
    tool_calls = [step["detail"] for step in run["run_steps"] if step["kind"] == "tool call"]
    assert [call.split()[0] for call in tool_calls] == [
        "get_figures",
        "get_figures",
        "calculate",
        "calculate",
    ]
    assert "10.6%, against 5.1%" in answer
    assert run["answer"] == answer
    assert run["version"] == "single_agent"


def test_figures_name_the_report_that_gave_them(settings, real_figures):
    figures = find_figures(settings.database_url, "abb", "automation_revenue")
    values_for_2024 = {
        figure["report_year"]: figure["value_millions"]
        for figure in figures
        if figure["fiscal_year"] == 2024
    }
    assert values_for_2024 == {2024: 6756, 2025: 7692}
