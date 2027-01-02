"""The fixed formats that agents use to hand work to each other.

A model must fill in these fields, so the next agent never has to interpret free text.
The descriptions are sent to the model.
"""

import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from research_team.tools import Calculation, Company

# The results that reports explain. "market" is how the whole industry did, not the company.
Result = Literal["revenue", "profit", "orders", "market", "other"]
# What a quote is about can also be "scope": what a figure includes, such as a moved division.
# Keep this one plain list. Gemini does not see the choices of a combined type, such as
# Result | Literal["scope"].
Topic = Literal["revenue", "profit", "orders", "market", "other", "scope"]

REVENUE_WORDS = re.compile(r"\b(revenues?|sales)\b", re.IGNORECASE)
SENTENCE_END = re.compile(r"[.!?]\s+")


class Task(BaseModel):
    agent: Literal["document_researcher", "data_analyst"] = Field(
        description="document_researcher finds reasons in report text. "
        "data_analyst looks up figures and calculates."
    )
    instruction: str = Field(description="What to find, naming the company and fiscal year")
    expected_output: str = Field(description="What a complete result looks like")


class Plan(BaseModel):
    """The supervisor's list of tasks. Tasks run at the same time, so none may need another."""

    tasks: list[Task] = Field(min_length=1, max_length=6)


class CalculationStep(BaseModel):
    calculation: Calculation
    first: float
    second: float


class Finding(BaseModel):
    """One fact, with everything needed to check it."""

    kind: Literal["quote", "figure", "calculation"] = Field(
        description="quote: copied from the report text. figure: from get_figures. "
        "calculation: from calculate."
    )
    claim: str = Field(description="The fact in one sentence")
    company: Company
    fiscal_year: int = Field(description="The fiscal year the fact is about")
    report_year: int | None = Field(None, description="Required for quotes and figures")
    page: int | None = Field(None, description="Required for quotes")
    value: float | None = Field(None, description="Required for figures and calculations")
    unit: str | None = Field(None, description="Such as 'EUR million' or 'percent'")
    quote: str | None = Field(None, description="Required for quotes: the exact words")
    about: Topic | None = Field(
        None,
        description="Required for quotes: the result that the quoted words describe or explain. "
        "Read the whole paragraph to decide. Demand or orders are not revenue. Use scope for a "
        "change in what a figure includes, such as a division that moved to another segment",
    )
    calculation: CalculationStep | None = Field(None, description="Required for calculations")

    @model_validator(mode="after")
    def clear_other_fields(self) -> "Finding":
        """Models sometimes fill in fields of another kind. No check covers those, so drop them."""
        fields_to_clear = {
            "quote": ["value", "unit", "calculation"],
            "figure": ["quote", "about", "calculation"],
            "calculation": ["quote", "about", "report_year", "page"],
        }
        for name in fields_to_clear[self.kind]:
            setattr(self, name, None)
        return self

    @model_validator(mode="after")
    def check_required_fields(self) -> "Finding":
        """If a field is missing, the agent sees this error and can correct its findings."""
        required_fields = {
            "quote": ["report_year", "page", "quote", "about"],
            "figure": ["report_year", "value"],
            "calculation": ["value", "calculation"],
        }
        missing = [name for name in required_fields[self.kind] if getattr(self, name) is None]
        if missing:
            raise ValueError(f"A {self.kind} also needs: {', '.join(missing)}")
        if self.kind == "quote" and self.about == "revenue":
            first_sentence = SENTENCE_END.split(self.quote)[0]
            if not REVENUE_WORDS.search(first_sentence):
                raise ValueError(
                    "A quote about revenue must mention revenue or sales in its first sentence. "
                    "Quote a sentence that does, or change what the quote is about. If it says "
                    "what a figure includes, such as a division that moved, use scope."
                )
        return self


class Findings(BaseModel):
    """Everything one task found. Leave the list empty if the reports do not say."""

    findings: list[Finding]


class Evidence(Finding):
    """A finding after it is added to the shared record, where it gets an id such as "T1-2"."""

    id: str


class Statement(BaseModel):
    text: str = Field(description="One or two sentences, without ids or page numbers")
    evidence_ids: list[str] = Field(description="The evidence that supports this statement")
    explains: Result | None = Field(
        description="If the statement says why a result changed, which result. Otherwise null"
    )


class MissingPart(BaseModel):
    task_number: int | None = Field(description="The task that found no answer, such as 4")
    part: str = Field(
        description="What is missing, such as 'What drove growth at ABB'. Do not add facts here"
    )


class Draft(BaseModel):
    """The answer, as separate statements."""

    statements: list[Statement] = Field(description="Empty only if none of the evidence helps")
    missing: list[MissingPart] = Field(
        default=[], description="What the evidence does not answer. Leave out what a statement does"
    )


class Problem(BaseModel):
    statement_number: int = Field(
        description="Which statement is wrong. The first one is 1. Use 0 for the whole draft"
    )
    kind: Literal["wording", "evidence"] = Field(
        description="wording: the writer can fix it. evidence: more research is needed"
    )
    reason: str


class AnsweredPart(BaseModel):
    missing_number: int = Field(description="Which part listed as missing. The first one is 1")
    statement_number: int = Field(description="The statement that answers it. The first one is 1")


class Review(BaseModel):
    """The verifier's decision. No problems means that the draft can go out."""

    problems: list[Problem]
    wrongly_missing: list[AnsweredPart] = Field(
        default=[], description="Parts listed as missing that a statement does answer"
    )
