import hashlib

import pytest
from reportlab.pdfgen.canvas import Canvas

from research_team import loading
from research_team.loading import (
    LoadingError,
    check_figures,
    load_all_reports,
    read_pages,
    remove_unreadable_copy,
)
from research_team.tools import find_figures, find_passages

REPORTS_HEADER = "company_id,fiscal_year,title,url,sha256\n"
FIGURES_HEADER = "company_id,report_year,fiscal_year,metric,label,value_millions,page\n"


def make_pdf(file, pages):
    canvas = Canvas(str(file))
    for text in pages:
        canvas.drawString(50, 700, text)
        canvas.showPage()
    canvas.save()


@pytest.fixture
def small_report(settings, tmp_path, monkeypatch):
    """One two-page ABB report, listed the same way as the real ones."""
    pdf_file = tmp_path / "abb-2025.pdf"
    make_pdf(pdf_file, ["Our story", "Automation revenues were 8,084, driven by marine demand"])
    fingerprint = hashlib.sha256(pdf_file.read_bytes()).hexdigest()
    (tmp_path / "reports.csv").write_text(
        f"{REPORTS_HEADER}abb,2025,ABB test report,http://127.0.0.1:1/abb.pdf,{fingerprint}\n"
    )
    (tmp_path / "figures.csv").write_text(
        f"{FIGURES_HEADER}abb,2025,2025,automation_revenue,Automation revenues,8084,2\n"
    )
    monkeypatch.setattr(loading, "SOURCES_FOLDER", tmp_path)
    return pdf_file


def test_loads_a_report_with_the_right_pages_and_can_run_twice(settings, small_report):
    assert load_all_reports(settings)
    assert load_all_reports(settings)

    passages = find_passages(settings.database_url, "What drove the revenue?", "abb", 2025)
    assert [passage["page"] for passage in passages] == [2]
    assert "marine demand" in passages[0]["text"]

    figures = find_figures(settings.database_url, "abb", "automation_revenue")
    assert figures == [
        {
            "fiscal_year": 2025,
            "label": "Automation revenues",
            "value_millions": 8084.0,
            "currency": "USD",
            "report": "ABB test report",
            "report_year": 2025,
            "page": 2,
        }
    ]


def test_a_changed_file_is_not_loaded(settings, small_report, capsys):
    make_pdf(small_report, ["A different revenue report"])
    assert not load_all_reports(settings)
    assert "not the expected file" in capsys.readouterr().out


def test_a_failed_download_explains_how_to_do_it_by_hand(settings, small_report, capsys):
    small_report.unlink()
    assert not load_all_reports(settings)
    assert "in a browser and save the PDF as" in capsys.readouterr().out


def test_a_figure_must_be_on_the_page_it_cites():
    figure = {"label": "Revenue", "value_millions": "8084", "page": "1"}
    check_figures([figure], ["Revenue 8,084"])
    with pytest.raises(LoadingError, match="not on page 1"):
        check_figures([figure], ["Revenue 7,692"])


def test_a_pdf_with_unreadable_text_is_refused(tmp_path):
    make_pdf(tmp_path / "bad.pdf", ["9H95FB=B;G:FCA7CBH=BI=B;"])
    with pytest.raises(LoadingError, match="cannot be read"):
        read_pages(tmp_path / "bad.pdf")


def test_no_line_is_cut_or_lost_when_a_page_is_split():
    lines = [f"Row {number}: " + "x" * 90 for number in range(50)]
    passages = loading.split_into_passages("\n".join(lines))
    assert len(passages) > 1
    assert "\n".join(passages).splitlines() == lines


def test_a_garbled_copy_of_the_page_is_removed():
    garbled_copy = "\n".join(["\x02\x03\x04 $ 8/0"] * 5)
    assert remove_unreadable_copy(f"Total sales 8,342\n{garbled_copy}") == "Total sales 8,342"


def test_a_page_with_a_few_odd_symbols_is_kept_whole():
    page = "First point\n\uf06e\nSecond point"
    assert remove_unreadable_copy(page) == page
