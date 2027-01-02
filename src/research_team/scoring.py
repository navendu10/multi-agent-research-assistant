"""Decides whether an answer to a test question is correct.

Code compares each answer with the agreed one, so the same answer always gets the same mark.
It cannot judge the meaning of a sentence. A person should still read the answers.
"""

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from research_team.config import PROJECT_FOLDER

TUNING_QUESTIONS = PROJECT_FOLDER / "questions" / "tuning.yaml"

# Finds "page 9", "p. 9" and "pages 24, 25 and 39".
PAGES = re.compile(
    r"\b(?:pages|pp\.)\s*\d+(?:\s*(?:,|and|-|–)\s*\d+)*|\b(?:page|p\.)\s*\d+", re.IGNORECASE
)
CITATION = re.compile(r"\[\d+\]")
# Finds "18,982", "7.8" and "18.98 billion".
NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?)(\s*(?:billion|bn)\b)?", re.IGNORECASE)

# However much an answer rounds a number, it must stay this close to the agreed one.
LARGEST_DIFFERENCE = 0.01


class Question(BaseModel):
    """One test question. questions/tuning.yaml explains the fields."""

    model_config = ConfigDict(extra="forbid")  # A misspelled field would skip a check.

    id: int
    question: str
    answer: str
    numbers: list[float] = []
    pages: list[int | list[int]] = []
    mentions: list[str | list[str]] = []
    wrong: list[float] = []


def load_questions(file: Path = TUNING_QUESTIONS) -> list[Question]:
    return [Question(**entry) for entry in yaml.safe_load(file.read_text(encoding="utf-8"))]


def find_mistakes(question: Question, answer: str) -> list[str]:
    """Return what is wrong with the answer. An empty list means that it is correct."""
    # The team marks a paragraph that failed its checks. Such a paragraph earns nothing.
    paragraphs = answer.split("\n\n")
    answer = "\n\n".join(part for part in paragraphs if not part.startswith("NOT VERIFIED"))

    cited_pages = {int(page) for text in PAGES.findall(answer) for page in re.findall(r"\d+", text)}
    # Leave the sources out, so that a number listed there does not count as an answer.
    statements = answer.split("\n\nSources\n")[0]
    statements = CITATION.sub("", PAGES.sub("", statements))

    mistakes = []
    for number in question.numbers:
        if not contains_number(statements, number):
            mistakes.append(f"the number {number:,g} is missing")
    for number in question.wrong:
        if contains_number(statements, number):
            mistakes.append(f"the number {number:,g} is wrong here")
    for choices in question.pages:
        choices = choices if isinstance(choices, list) else [choices]
        if not cited_pages.intersection(choices):
            mistakes.append(f"page {' or '.join(map(str, choices))} is not cited")
    for choices in question.mentions:
        choices = choices if isinstance(choices, list) else [choices]
        if not any(choice.lower() in statements.lower() for choice in choices):
            mistakes.append(f"it does not mention: {' or '.join(choices)}")
    return mistakes


def contains_number(text: str, expected: float) -> bool:
    """Look for a number, allowing for rounding: 18.98 billion matches 18,982 million."""
    for digits, billion in NUMBER.findall(text):
        digits = digits.replace(",", "")
        decimals = len(digits.partition(".")[2])
        unit = 1000 if billion else 1
        rounding = 0.5 * 10**-decimals * unit
        allowed = min(rounding, expected * LARGEST_DIFFERENCE)
        if abs(float(digits) * unit - expected) <= allowed + 1e-9:
            return True
    return False
