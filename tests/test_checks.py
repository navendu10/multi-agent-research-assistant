"""The checks that code does before the verifier's model is asked."""

import pytest

from research_team.team.answer import describe_source
from research_team.team.checks import check_statement, is_task_answered, read_surrounding_text
from research_team.team.formats import Evidence, Statement


def figure(id, year, value, report_year=2025, page=40):
    return Evidence(
        id=id,
        kind="figure",
        claim="Automation revenue",
        company="abb",
        fiscal_year=year,
        report_year=report_year,
        page=page,
        value=value,
        unit="USD million",
    )


def growth(old, new, result):
    return Evidence(
        id="growth",
        kind="calculation",
        claim="Growth",
        company="abb",
        fiscal_year=2025,
        value=result,
        unit="percent",
        calculation={"calculation": "percent_change", "first": old, "second": new},
    )


def quote(text, page=41, id="quote", about="revenue"):
    return Evidence(
        id=id,
        kind="quote",
        claim="Service grew",
        company="abb",
        fiscal_year=2025,
        report_year=2025,
        page=page,
        quote=text,
        about=about,
    )


NEW = figure("new", 2025, 8084)
PROFIT = figure("profit", 2025, 1132)
MARGIN = Evidence(
    id="margin",
    kind="calculation",
    claim="Margin",
    company="abb",
    fiscal_year=2025,
    value=14.0,
    unit="percent",
    calculation={"calculation": "percent_of", "first": 1132, "second": 8084},
)
OLD = figure("old", 2024, 7692)
OLD_FROM_EARLIER_REPORT = figure("old", 2024, 6756, report_year=2024, page=41)
REAL_QUOTE = (
    "Revenues increased in all divisions except the Machine Automation division, reflecting strong "
    "execution of the order backlog, as well as positive developments in the service business"
)


@pytest.mark.parametrize(
    ("text", "cited_id", "evidence", "expected_reason"),
    [
        ("Revenue was 8,084 million.", "new", [NEW], None),
        ("Revenue was 8,184 million.", "new", [NEW], "Not in the cited evidence: 8,184 (in none)"),
        ("Revenue was high.", "missing", [NEW], "does not exist"),
        ("Revenue rose.", "new", [figure("new", 2025, 9999)], "is not a figure"),
        ("Revenue rose.", "new", [figure("new", 2025, 8084, page=7)], "is on page 40"),
        ("The 2025 report says 8,084.", "new", [NEW], None),
        ("The 2024 report says 8,084.", "new", [NEW], "Not in the cited evidence: 2024"),
        ("It rose from 7,692.", "new", [NEW, OLD], "7,692 (it is in old)"),
        ("The margin was 14.0%.", "margin", [NEW, PROFIT, MARGIN], None),
        ("It grew 5.1%.", "growth", [NEW, OLD, growth(7692, 8084, 5.1)], None),
        ("It grew 5%.", "growth", [NEW, OLD, growth(7692, 8084, 5.1)], None),
        ("It grew.", "growth", [NEW, OLD, growth(7692, 8084, 6.1)], "is not the result"),
        # ABB restated 2024, so growth from the earlier report's figure would be wrong.
        (
            "It grew 19.7%.",
            "growth",
            [NEW, OLD_FROM_EARLIER_REPORT, growth(6756, 8084, 19.7)],
            "figures from one report",
        ),
        ("Service helped.", "quote", [quote(REAL_QUOTE)], None),
        ("Service helped.", "quote", [quote(REAL_QUOTE, page=9)], "not on page 9"),
        ("Service helped.", "quote", [quote("revenue came mainly from service")], "not on page 41"),
    ],
)
def test_check_statement(settings, real_figures, text, cited_id, evidence, expected_reason):
    statement = Statement(text=text, evidence_ids=[cited_id], explains=None)
    evidence_by_id = {item.id: item for item in evidence}

    problem = check_statement(statement, evidence_by_id, settings.database_url)

    if expected_reason is None:
        assert problem is None
    else:
        assert expected_reason in problem[1]


def test_a_statement_without_evidence_is_rejected(settings):
    statement = Statement(text="ABB is the best.", evidence_ids=[], explains=None)
    assert check_statement(statement, {}, settings.database_url) is not None


def test_a_reason_for_orders_does_not_explain_revenue(settings, real_figures):
    orders = quote(REAL_QUOTE, id="orders", about="orders")
    revenue = quote(REAL_QUOTE, id="revenue", about="revenue")
    evidence = {"orders": orders}
    statement = Statement(text="Service helped.", evidence_ids=["orders"], explains="revenue")

    kind, reason = check_statement(statement, evidence, settings.database_url)
    assert kind == "evidence"  # Nothing explains revenue yet, so more research is needed.
    assert reason == "The statement explains revenue, but orders is about orders."

    evidence["revenue"] = revenue
    assert check_statement(statement, evidence, settings.database_url)[0] == "wording"

    # A change in what the figure includes can explain revenue too.
    evidence["scope"] = quote(REAL_QUOTE, id="scope", about="scope")
    statement.evidence_ids = ["scope"]
    assert check_statement(statement, evidence, settings.database_url) is None

    statement.evidence_ids = ["revenue"]
    assert check_statement(statement, evidence, settings.database_url) is None


def test_the_verifier_sees_the_text_around_a_quote(settings, real_figures):
    text = read_surrounding_text(quote(REAL_QUOTE), settings.database_url)
    assert "strong execution of the order backlog" in text
    assert "led by the Marine & Ports" in text


def test_a_quote_about_revenue_must_mention_it_first():
    """The sentence on demand is about orders. The one on revenue comes right after it."""
    demand = "Growth in the automation business reflected a continued recovery in demand."
    revenue = "Revenue also increased in the automation business."

    with pytest.raises(ValueError, match="must mention revenue or sales"):
        quote(f"{demand} {revenue}")
    assert quote(demand, about="orders")
    assert quote("The segment now includes the Machine Automation division.", about="scope")
    assert quote(f"{revenue} Discrete automation led.")
    assert quote("Volume increased total company sales by approximately 6 percentage points")


def test_later_research_can_answer_an_earlier_task():
    """Tasks 1 and 2 were approved. Task 3 is extra research, to fix a problem."""
    evidence = [
        quote(REAL_QUOTE, id="T1-1"),
        figure("T2-1", 2025, 8084),
        quote(REAL_QUOTE, id="T3-1"),
    ]

    def is_answered(task_number, cited_id):
        return is_task_answered(task_number, [cited_id], evidence, last_approved_task=2)

    assert is_answered(1, "T1-1")
    assert not is_answered(1, "T2-1")
    assert is_answered(1, "T3-1")
    assert not is_answered(2, "T3-1")  # A quote does not replace a figure.


def test_a_quote_cannot_carry_numbers_that_nothing_checks():
    made_up = {"calculation": "add", "first": 12345, "second": 5}
    item = Evidence(**quote(REAL_QUOTE).model_dump() | {"value": 999, "calculation": made_up})
    assert item.value is None
    assert item.calculation is None
    assert describe_source(item, [item]) == "ABB, 2025 report, page 41"
