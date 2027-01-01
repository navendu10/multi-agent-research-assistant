"""The fixed formats that agents use to hand work to each other.

A model must fill in these fields, so the next agent never has to interpret free text.
The descriptions are sent to the model.
"""

from typing import Literal

from pydantic import BaseModel, Field

from research_team.tools import Calculation, Company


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
    report_year: int | None = Field(None, description="The report's year. Not for calculations")
    page: int | None = Field(None, description="The page in that report. Not for calculations")
    value: float | None = Field(None, description="For figures and calculations")
    unit: str | None = Field(None, description="Such as 'EUR million' or 'percent'")
    quote: str | None = Field(None, description="For quotes: the exact words in the report")
    calculation: CalculationStep | None = Field(None, description="For calculations only")


class Findings(BaseModel):
    """Everything one task found. Leave the list empty if the reports do not say."""

    findings: list[Finding]


class Evidence(Finding):
    """A finding after it is added to the shared record, where it gets an id such as "T1-2"."""

    id: str


class Statement(BaseModel):
    text: str = Field(description="One or two sentences, without ids or page numbers")
    evidence_ids: list[str] = Field(description="The evidence that supports this statement")


class Draft(BaseModel):
    """The answer, as separate statements."""

    statements: list[Statement] = Field(description="Empty only if none of the evidence helps")
    missing: list[str] = Field(
        default=[],
        description="Parts of the question the evidence does not answer, such as "
        "'What drove growth at ABB'. Do not add facts here",
    )


class Problem(BaseModel):
    statement_number: int = Field(
        description="Which statement is wrong. The first one is 1. Use 0 for the whole draft"
    )
    kind: Literal["wording", "evidence"] = Field(
        description="wording: the writer can fix it. evidence: more research is needed"
    )
    reason: str


class Review(BaseModel):
    """The verifier's decision. An empty list means that the draft can go out."""

    problems: list[Problem]
