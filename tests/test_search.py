"""Tests the two kinds of search, with a fake model that knows two topics."""

from research_team import loading, tools
from research_team.cli import check_reports
from research_team.loading import add_embeddings, save_report
from research_team.tools import combine_rankings, find_passages

PAGES = [
    "Customers postponed their investments and reduced stock.",  # The meaning of "falling sales".
    "Our sales offices moved to a new building.",  # Only shares the word "sales".
]


def fake_embeddings(texts):
    """Put texts about weak demand in one direction, and all others in another."""
    for text in texts:
        is_about_weak_demand = "postponed" in text or "falling" in text
        direction = [1, 0] if is_about_weak_demand else [0, 1]
        yield str(direction + [0] * 382)


def test_search_by_meaning_finds_different_words(settings, monkeypatch):
    monkeypatch.setattr(loading, "create_embeddings", fake_embeddings)
    monkeypatch.setattr(tools, "create_embeddings", fake_embeddings)
    report = {
        "company_id": "abb",
        "fiscal_year": "2025",
        "title": "Test report",
        "url": "https://example.com",
        "sha256": "0" * 64,
    }
    save_report(settings.database_url, report, PAGES, [])

    both = settings.model_copy(update={"search_mode": "both"})
    assert not check_reports(both)  # Without embeddings, the user is told to run load.
    add_embeddings(settings.database_url)
    assert check_reports(both)

    search = (settings.database_url, "falling sales", "abb", 2025)
    assert [passage["page"] for passage in find_passages(*search, "keyword")] == [2]
    assert {passage["page"] for passage in find_passages(*search, "both")} == {1, 2}


def test_a_passage_in_both_rankings_comes_first():
    first, second, third = ({"page": page, "text": ""} for page in (1, 2, 3))
    assert combine_rankings([[first, second], [third, second]])[0] == second
