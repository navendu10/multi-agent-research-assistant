"""Asks the test questions and compares three versions: one agent, and the team with and without
skills.

Every answer is saved with its run. So a test that stops can continue later, and the answers can
be marked again without asking a model.
"""

from dataclasses import dataclass
from functools import partial

import psycopg
from langgraph.errors import GraphRecursionError

from research_team.config import Settings
from research_team.run_log import RunLog
from research_team.runs import (
    RateLimitReached,
    RunError,
    ask_the_single_agent,
    continue_team_run,
    describe_single_agent_versions,
    describe_team_versions,
    start_team_run,
)
from research_team.scoring import Question, find_mistakes
from research_team.team.checks import read_page, read_report
from research_team.trace import add_up_usage, format_cost

VERSIONS = {
    "single": "Single agent",
    "team-without-skills": "Agent team without skills",
    "team": "Agent team with skills",
}


@dataclass
class Result:
    question: Question
    run: dict  # The run and its steps, as RunLog.read returns them.
    mistakes: list[str]


def get_result(
    question: Question, version: str, settings: Settings, ask_again: bool = False
) -> Result:
    """Use the saved answer if there is one. Otherwise, ask the question."""
    run_id = None if ask_again else find_run(question, version, settings)
    if version == "single":
        if run_id is None:
            run_id, _ = ask_the_single_agent(question.question, settings)
    else:
        if run_id is None:
            use_skills = version == "team"
            run_id = start_team_run(question.question, settings, use_skills)
        finish_team_run(run_id, settings)
    return read_result(question, run_id, settings)


def finish_team_run(run_id: str, settings: Settings) -> None:
    """Run the team to its answer. This does nothing if the run already has one."""
    try:
        progress = continue_team_run(run_id, settings)
        if progress.answer is None:
            # Nobody reads the plan during a test, and the log must say so.
            comment = "Approved automatically by the test"
            continue_team_run(run_id, settings, "approve", comment)
    except RateLimitReached:
        raise  # The team did nothing wrong. The test can continue later.
    except (RunError, GraphRecursionError) as error:
        RunLog(settings.database_url, run_id).finish("gave up", f"Gave up: {error}")


def find_run(question: Question, version: str, settings: Settings) -> str | None:
    """Find the newest run of this question that used the same versions as now."""
    if version == "single":
        versions = {"version": "single_agent", **describe_single_agent_versions(settings)}
        unusable = ["started", "stopped"]  # A single agent cannot continue an unfinished run.
    else:
        use_skills = version == "team"
        versions = {"version": "team", **describe_team_versions(settings, use_skills)}
        unusable = ["rejected"]

    with psycopg.connect(settings.database_url) as connection:
        row = connection.execute(
            "SELECT id FROM runs"
            " WHERE question = %(question)s AND version = %(version)s AND model = %(model)s"
            " AND search = %(search)s AND skills = %(skills)s"
            " AND instructions_version = %(instructions_version)s AND status <> ALL(%(unusable)s)"
            " ORDER BY started_at DESC LIMIT 1",
            {"question": question.question, "unusable": unusable, **versions},
        ).fetchone()
    return row[0] if row else None


def read_result(question: Question, run_id: str, settings: Settings) -> Result:
    run = RunLog(settings.database_url, run_id).read()
    read = partial(read_page, settings.database_url)
    return Result(question, run, find_mistakes(question, run["answer"] or "", read))


def find_outdated_evidence(questions: list[Question], settings: Settings) -> list[str]:
    """Check that the reports still show the agreed evidence, before the test costs anything."""
    problems = []
    for question in questions:
        for item in question.evidence:
            pages = read_report(settings.database_url, item.company, item.report)
            if not any(item.is_shown_in(page) for page in pages):
                problems.append(
                    f"question {question.id}: no page of the {item.report} report of "
                    f"{item.company} shows {' and '.join(item.text)}"
                )
    return problems


def find_saved_results(questions: list[Question], version: str, settings: Settings) -> list[Result]:
    """Return the results of the questions that this version has already answered."""
    results = []
    for question in questions:
        run_id = find_run(question, version, settings)
        if run_id:
            results.append(read_result(question, run_id, settings))
    return [result for result in results if result.run["answer"] is not None]


def describe_comparison(questions: list[Question], settings: Settings) -> str:
    """Compare the versions in a table. Tokens, cost and seconds are averages per question."""
    lines = [
        f"Model: {settings.model_name}. Search: {settings.search_mode}.",
        "",
        f"{'Version':<26} {'Answered':>9} {'Correct':>8} {'Tokens':>9} {'Cost':>9} {'Seconds':>8}",
    ]
    for version, name in VERSIONS.items():
        results = find_saved_results(questions, version, settings)
        answered = f"{len(results)} of {len(questions)}"
        if not results:
            lines.append(f"{name:<26} {answered:>9}")
            continue
        correct = sum(not result.mistakes for result in results)
        steps = [step for result in results for step in result.run["run_steps"]]
        usage = add_up_usage(steps, settings)
        tokens = (usage.tokens_in + usage.tokens_out) / len(results)
        cost = None if usage.cost is None else usage.cost / len(results)
        lines.append(
            f"{name:<26} {answered:>9} {correct:>8} {tokens:>9,.0f} {format_cost(cost):>9}"
            f" {usage.seconds / len(results):>8.1f}"
        )
    return "\n".join(lines)
