"""Turns a checked draft into the final answer.

Code writes the citations, not the model, so an answer cannot cite a page that no agent found.
"""

from research_team.team.formats import Draft, Evidence, Problem

COMPANY_NAMES = {
    "siemens": "Siemens",
    "rockwell": "Rockwell Automation",
    "abb": "ABB",
    "schneider": "Schneider Electric",
    "emerson": "Emerson",
}
NOT_FOUND = "Not found in the reports."


def write_answer(
    draft: Draft, evidence: list[Evidence], problems: list[Problem], unfinished: dict[int, str]
) -> str:
    """Write the answer. unfinished has the number and instruction of each unfinished task."""
    if not draft.statements and not unfinished:
        return NOT_FOUND

    evidence_by_id = {item.id: item for item in evidence}
    reasons = {problem.statement_number: problem.reason for problem in problems}
    sources: list[str] = []
    paragraphs = []

    for number, statement in enumerate(draft.statements, start=1):
        source_numbers = []
        for evidence_id in statement.evidence_ids:
            if evidence_id not in evidence_by_id:
                continue
            source = describe_source(evidence_by_id[evidence_id], evidence)
            if source not in sources:
                sources.append(source)
            source_numbers.append(sources.index(source) + 1)

        citations = "".join(f"[{number}]" for number in sorted(set(source_numbers)))
        paragraph = f"{statement.text} {citations}".strip()
        if number in reasons:
            paragraph = f"NOT VERIFIED: {paragraph}\n  Reason: {reasons[number]}"
        paragraphs.append(paragraph)

    # A model wrote the statement numbers. Do not lose a problem because its number is wrong.
    for number, reason in reasons.items():
        if not 1 <= number <= len(draft.statements):
            paragraphs.append(f"NOT VERIFIED: the answer as a whole.\n  Reason: {reason}")

    # A task that was not finished may still be answered in the reports, so do not say "not found".
    missing = [item for item in draft.missing if item.task_number not in unfinished]
    if missing:
        missing_parts = "\n".join(f"- {item.part}" for item in missing)
        paragraphs.append(f"Not found in the reports:\n{missing_parts}")
    if unfinished:
        unfinished_parts = "\n".join(f"- {instruction}" for instruction in unfinished.values())
        paragraphs.append(f"Not finished, because the run reached a limit:\n{unfinished_parts}")

    if not sources:
        return "\n\n".join(paragraphs)
    source_list = [f"[{number}] {source}" for number, source in enumerate(sources, start=1)]
    return "\n\n".join(paragraphs) + "\n\nSources\n" + "\n".join(source_list)


def describe_source(item: Evidence, evidence: list[Evidence]) -> str:
    if not item.calculation:
        return describe_page(item)

    step = item.calculation
    name = step.calculation.replace("_", " ")
    text = f"Calculated: {name}, {step.first:,g} and {step.second:,g}"
    pages = {
        describe_page(other): None  # A dictionary keeps the order and drops repeats.
        for other in evidence
        if other.kind == "figure"
        and other.company == item.company
        and other.value in (step.first, step.second)
    }
    return f"{text} ({'; '.join(pages)})" if pages else text


def describe_page(item: Evidence) -> str:
    return f"{COMPANY_NAMES[item.company]}, {item.report_year} report, page {item.page}"
