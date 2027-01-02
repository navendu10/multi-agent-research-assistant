import csv

import pytest

from research_team.config import PROJECT_FOLDER
from research_team.scoring import Question, contains_number, find_mistakes, load_questions

GROWTH = Question(
    id=1,
    question="How fast did sales grow?",
    answer="7.8%",
    numbers=[7.756],
    pages=[[20, 24]],
    mentions=[["price", "pricing"]],
)
GOOD_ANSWER = (
    "Sales grew 7.8%, helped by pricing. [1]\n\n"
    "Sources\n[1] Rockwell Automation, 2026 report, page 24"
)


@pytest.mark.parametrize(
    ("text", "expected", "found"),
    [
        ("$18,982 million", 18982, True),
        ("$18.98 billion", 18982, True),
        ("$19 billion", 18982, True),
        ("$18.9 billion", 18982, False),
        ("$18,983 million", 18982, False),
        ("7.76%", 7.756, True),
        ("8%", 7.756, False),  # Too rough: 3% away from the agreed number.
        ("in 2026", 6, False),
    ],
)
def test_numbers_may_be_rounded_but_not_wrong(text, expected, found):
    assert contains_number(text, expected) is found


def test_a_good_answer_has_no_mistakes():
    assert find_mistakes(GROWTH, GOOD_ANSWER) == []


@pytest.mark.parametrize(
    ("old", "new", "mistake"),
    [
        ("7.8%", "6.1%", "the number 7.756 is missing"),
        ("page 24", "page 25", "page 20 or 24 is not cited"),
        ("pricing", "volume", "it does not mention: price or pricing"),
    ],
)
def test_each_mistake_is_named(old, new, mistake):
    assert find_mistakes(GROWTH, GOOD_ANSWER.replace(old, new)) == [mistake]


def test_numbers_in_citations_and_sources_do_not_count_as_an_answer():
    question = Question(id=1, question="By how many points?", answer="6 and 3", numbers=[6, 3])
    answer = "It rose, see page 6. [3]\n\nSources\n[3] Calculated: add, 3 and 6"
    assert len(find_mistakes(question, answer)) == 2


def test_a_list_of_pages_is_read():
    question = Question(id=1, question="Where?", answer="Two pages", pages=[24, 39])
    assert find_mistakes(question, "See pages 24 and 39.") == []


def test_a_statement_that_was_not_verified_earns_nothing():
    answer = f"NOT VERIFIED: {GOOD_ANSWER}"
    assert "the number 7.756 is missing" in find_mistakes(GROWTH, answer)


def test_an_old_figure_offered_as_the_new_year_is_wrong():
    question = load_questions()[8]
    assert find_mistakes(question, "Not found in the reports.") == []
    assert find_mistakes(question, "Not found in the reports, but it was 8,084.") == [
        "the number 8,084 is wrong here"
    ]


def test_the_agreed_figures_match_the_figures_table():
    """Work out the agreed numbers again, so a typing mistake cannot become a right answer."""
    with (PROJECT_FOLDER / "sources" / "figures.csv").open(encoding="utf-8") as file:
        figures = {
            (row["company_id"], row["report_year"], row["fiscal_year"], row["metric"]): float(
                row["value_millions"]
            )
            for row in csv.DictReader(file)
        }

    def get(company, report_year, year, metric="automation_revenue"):
        return figures[company, str(report_year), str(year), metric]

    def growth(company):
        return (get(company, 2026, 2026) / get(company, 2026, 2025) - 1) * 100

    def margin(company, year):
        profit = get(company, year, year, "automation_profit")
        return profit / get(company, year, year) * 100

    agreed = {question.id: question.numbers for question in load_questions()}
    assert agreed[1] == [get("emerson", 2026, 2026)]
    assert agreed[2] == [get("schneider", 2025, 2025)]
    assert agreed[3] == pytest.approx([growth("rockwell")], abs=0.001)
    assert agreed[4] == pytest.approx([growth("rockwell"), growth("emerson")], abs=0.001)
    assert agreed[5] == pytest.approx([margin("siemens", 2026), margin("abb", 2025)], abs=0.001)
    assert agreed[6] == [get("abb", 2025, 2024) - get("abb", 2024, 2024)]
