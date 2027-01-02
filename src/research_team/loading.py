"""Loads the annual reports into the database.

For each report listed in sources/reports.csv:
1. Download the PDF, unless it is already in the reports folder.
2. Check that it is the exact file we expect, so that page numbers stay correct.
3. Read the text of every page and cut it into short passages.
4. Check every key figure in sources/figures.csv against the page it cites.
5. Save the report, its passages and its figures together.
6. Add an embedding to every passage, so that it can be found by its meaning.
"""

import csv
import hashlib
import unicodedata
import urllib.request
from pathlib import Path

import psycopg
import pypdfium2

from research_team.config import PROJECT_FOLDER, Settings
from research_team.embeddings import create_embeddings

SOURCES_FOLDER = PROJECT_FOLDER / "sources"
PASSAGE_LENGTH = 1500  # Characters. Long enough to hold a small table with its heading.
DOWNLOAD_TIMEOUT_SECONDS = 120


class LoadingError(Exception):
    """A report could not be loaded. The message says why and what to do."""


def load_all_reports(settings: Settings) -> bool:
    """Load every report and print the result of each. Return True if all of them loaded."""
    reports = read_csv(SOURCES_FOLDER / "reports.csv")
    figures = read_csv(SOURCES_FOLDER / "figures.csv")

    all_loaded = True
    for report in reports:
        name = f"{report['company_id']}-{report['fiscal_year']}"
        report_figures = [
            figure
            for figure in figures
            if figure["company_id"] == report["company_id"]
            and figure["report_year"] == report["fiscal_year"]
        ]
        try:
            pdf_file = get_pdf(report, settings.reports_folder / f"{name}.pdf")
            pages = read_pages(pdf_file)
            check_figures(report_figures, pages)
            save_report(settings.database_url, report, pages, report_figures)
        except LoadingError as error:
            print(f"FAILED  {name}: {error}")
            all_loaded = False
        else:
            print(f"OK      {name}: {len(pages)} pages, {len(report_figures)} figures")
    return all_loaded


def read_csv(file: Path) -> list[dict[str, str]]:
    with file.open(encoding="utf-8", newline="") as opened_file:
        return list(csv.DictReader(opened_file))


def get_pdf(report: dict[str, str], pdf_file: Path) -> Path:
    """Return the report's PDF, downloading it first if needed."""
    if not pdf_file.exists():
        pdf_file.parent.mkdir(parents=True, exist_ok=True)
        pdf_file.write_bytes(download(report["url"], pdf_file))

    fingerprint = hashlib.sha256(pdf_file.read_bytes()).hexdigest()
    if fingerprint != report["sha256"]:
        raise LoadingError(
            f"{pdf_file} is not the expected file. Delete it and try again. If that does not "
            "help, the company has changed the report, and sources/ must be updated."
        )
    return pdf_file


def download(url: str, pdf_file: Path) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "multi-agent-research-assistant"})
    try:
        with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            return response.read()
    except OSError as error:
        raise LoadingError(
            f"download failed ({error}). Open {url} in a browser and save the PDF as {pdf_file}"
        ) from error


def read_pages(pdf_file: Path) -> list[str]:
    """Return the text of each page. The first item is PDF page 1."""
    pdf = pypdfium2.PdfDocument(pdf_file)
    try:
        pages = [page.get_textpage().get_text_bounded() for page in pdf]
    finally:
        pdf.close()

    # Use ordinary line ends and spaces. Some PDFs contain special ones that look the same.
    pages = [page.replace("\r\n", "\n").replace("\xa0", " ") for page in pages]

    # Some PDFs use fonts that turn into meaningless symbols. Every readable report
    # contains the word "revenue" or "sales".
    all_text = " ".join(pages).lower()
    if "revenue" not in all_text and "sales" not in all_text:
        raise LoadingError(f"the text of {pdf_file} cannot be read")
    return [remove_unreadable_copy(page) for page in pages]


def remove_unreadable_copy(page_text: str) -> str:
    """Keep only the readable text of a page that also holds a garbled copy of itself.

    Rockwell's 2025 report needs this. Each page has readable text first, then the same text
    in a font that turns into symbols. Agents could mistake those symbols for real numbers.
    """
    lines = page_text.splitlines()
    garbled_lines = [number for number, line in enumerate(lines) if is_garbled(line)]
    if len(garbled_lines) < 5:  # A few odd lines are normal, such as special bullet points.
        return page_text
    return "\n".join(lines[: garbled_lines[0]])


def is_garbled(line: str) -> bool:
    """True if over a fifth of the characters are codes that do not stand for any letter."""
    characters = [character for character in line if not character.isspace()]
    # Unicode gives such codes a category that starts with "C".
    codes = [character for character in characters if unicodedata.category(character)[0] == "C"]
    return len(codes) > len(characters) / 5


def check_figures(figures: list[dict[str, str]], pages: list[str]) -> None:
    """Stop if a figure does not appear on the page it cites."""
    for figure in figures:
        page_number = int(figure["page"])
        value = f"{int(figure['value_millions']):,}"  # 19677 is printed as 19,677.
        if page_number > len(pages) or value not in pages[page_number - 1]:
            raise LoadingError(f"{figure['label']} {value} is not on page {page_number}")


def split_into_passages(page_text: str) -> list[str]:
    """Cut a page into passages of whole lines, so that no table row is cut in half."""
    passages = []
    current_lines: list[str] = []
    current_length = 0

    for line in page_text.splitlines():
        if current_lines and current_length + len(line) > PASSAGE_LENGTH:
            passages.append("\n".join(current_lines))
            current_lines = []
            current_length = 0
        current_lines.append(line)
        current_length += len(line)

    passages.append("\n".join(current_lines))
    return [passage for passage in passages if passage.strip()]


def save_report(
    database_url: str,
    report: dict[str, str],
    pages: list[str],
    figures: list[dict[str, str]],
) -> None:
    """Save everything about one report, replacing what an earlier run saved."""
    # The "with" block saves all of it or, if anything fails, none of it.
    with psycopg.connect(database_url) as connection, connection.cursor() as cursor:
        cursor.execute(
            "DELETE FROM reports WHERE company_id = %(company_id)s"
            " AND fiscal_year = %(fiscal_year)s",
            report,
        )
        cursor.execute(
            "INSERT INTO reports (company_id, fiscal_year, title, source_url, sha256)"
            " VALUES (%(company_id)s, %(fiscal_year)s, %(title)s, %(url)s, %(sha256)s)"
            " RETURNING id",
            report,
        )
        report_id = cursor.fetchone()[0]

        passages = [
            (report_id, page_number, passage)
            for page_number, page_text in enumerate(pages, start=1)
            for passage in split_into_passages(page_text)
        ]
        cursor.executemany(
            "INSERT INTO passages (report_id, page, text) VALUES (%s, %s, %s)", passages
        )
        cursor.executemany(
            "INSERT INTO figures (report_id, fiscal_year, metric, label, value_millions, page)"
            " VALUES (%(report_id)s, %(fiscal_year)s, %(metric)s, %(label)s,"
            " %(value_millions)s, %(page)s)",
            [{**figure, "report_id": report_id} for figure in figures],
        )


def add_embeddings(database_url: str) -> None:
    """Add an embedding to every passage that has none."""
    with psycopg.connect(database_url, autocommit=True) as connection:
        passages = connection.execute(
            "SELECT id, text FROM passages WHERE embedding IS NULL ORDER BY id"
        ).fetchall()

        embeddings = create_embeddings(text for _, text in passages)
        for number, ((passage_id, _), embedding) in enumerate(
            zip(passages, embeddings, strict=True), start=1
        ):
            connection.execute(
                "UPDATE passages SET embedding = %s WHERE id = %s", (embedding, passage_id)
            )
            if number % 500 == 0 or number == len(passages):
                print(f"Search by meaning: {number:,} of {len(passages):,} passages ready")
