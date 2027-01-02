"""The research-team command.

research-team setup                   Prepare the database and check that everything works.
research-team load                    Download the annual reports and load them.
research-team ask "question"          Ask the single agent.
research-team ask --team "question"   Ask the agent team. Add --no-skills to switch skills off.
research-team resume RUN_ID           Continue a team run that stopped.
research-team trace RUN_ID            Show every step of a run.
research-team score                   Ask the team the test questions and mark its answers.
"""

import argparse
import sys

from pydantic import ValidationError

from research_team.comparison import (
    VERSIONS,
    describe_comparison,
    find_outdated_evidence,
    get_result,
)
from research_team.config import Settings
from research_team.db import count_passages, create_tables, get_company_names
from research_team.embeddings import MODEL_NAME, create_embeddings
from research_team.loading import add_embeddings, load_all_reports
from research_team.models import MissingRecording, get_chat_model
from research_team.runs import (
    RateLimitReached,
    RunError,
    ask_the_single_agent,
    continue_team_run,
    start_team_run,
)
from research_team.scoring import load_questions
from research_team.trace import describe_run

READY_PROMPT = "Reply with the single word: ready"
SAMPLE_NOTICE = "Sample responses, written by hand. The tools ran for real; no model was called.\n"


def main() -> None:
    parser = argparse.ArgumentParser(prog="research-team")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup", help="prepare the database and check that everything works")
    commands.add_parser("load", help="download the annual reports and load them")
    ask_command = commands.add_parser("ask", help="ask a question")
    ask_command.add_argument("question")
    ask_command.add_argument("--team", action="store_true", help="use the agent team")
    ask_command.add_argument("--no-skills", action="store_true", help="switch the skills off")
    resume_command = commands.add_parser("resume", help="continue a team run that stopped")
    resume_command.add_argument("run_id")
    trace_command = commands.add_parser("trace", help="show every step of a run")
    trace_command.add_argument("run_id")
    score_command = commands.add_parser("score", help="ask the test questions, mark the answers")
    score_command.add_argument("--version", choices=VERSIONS, default="team")
    score_command.add_argument(
        "--again",
        nargs="*",
        type=int,
        metavar="NUMBER",
        help="ask these questions again instead of using saved answers; without numbers, all",
    )
    arguments = parser.parse_args()

    if arguments.command == "setup":
        succeeded = run_setup()
    elif arguments.command == "load":
        succeeded = run_load()
    elif arguments.command == "resume":
        settings = Settings()
        succeeded = check_reports(settings) and run_team(arguments.run_id, settings)
    elif arguments.command == "trace":
        succeeded = run_trace(arguments.run_id)
    elif arguments.command == "score":
        succeeded = run_score(arguments.version, arguments.again)
    elif arguments.team:
        settings = Settings()
        succeeded = check_reports(settings)
        if succeeded:
            run_id = start_team_run(
                arguments.question, settings, use_skills=not arguments.no_skills
            )
            succeeded = run_team(run_id, settings)
    else:
        succeeded = run_ask(arguments.question)
    sys.exit(0 if succeeded else 1)


def run_load() -> bool:
    settings = Settings()
    if not check_database(settings):
        return False
    all_loaded = load_all_reports(settings)
    if settings.search_mode == "both":
        print("Preparing the search by meaning. This takes a few minutes.")
        add_embeddings(settings.database_url)
    return all_loaded


def check_reports(settings: Settings) -> bool:
    """Check that the reports are ready to be searched, before a question costs anything."""
    create_tables(settings.database_url)  # Adds anything new since the last update.
    passages, with_embedding = count_passages(settings.database_url)
    if passages == 0:
        print("FAILED  No reports are loaded. Run: research-team load")
        return False
    if settings.search_mode == "both" and with_embedding < passages:
        print("FAILED  The search by meaning is not ready. Run: research-team load")
        return False
    return True


def run_ask(question: str) -> bool:
    settings = Settings()
    if not check_reports(settings):
        return False
    if settings.model_mode == "recorded":
        print(SAMPLE_NOTICE)
    try:
        run_id, answer = ask_the_single_agent(question, settings)
    except (RunError, MissingRecording) as error:
        print(f"FAILED  {error}")
        return False

    print(answer)
    print(f"\nSee every step: research-team trace {run_id}")
    return True


def run_team(run_id: str, settings: Settings) -> bool:
    """Run the team until it has an answer, asking the user about the plan on the way."""
    print(f"Run {run_id}")
    if settings.model_mode == "recorded":
        print(SAMPLE_NOTICE)

    decision, comment = None, ""
    while True:
        try:
            progress = continue_team_run(run_id, settings, decision, comment)
        except (RunError, MissingRecording) as error:
            print(f"FAILED  {error}")
            return False
        except BaseException:
            # Such as a lost connection or Ctrl+C. Say how to continue, then show the error.
            print(f"\nStopped. To continue: research-team resume {run_id}")
            raise

        if progress.answer is not None:
            print(f"\n{progress.answer}")
            print(f"\nSee every step: research-team trace {run_id}")
            return True
        try:
            decision, comment = ask_about_plan(progress.plan)
        except (EOFError, KeyboardInterrupt):
            print(f"\nThe plan is saved. To continue: research-team resume {run_id}")
            return False


def ask_about_plan(plan: list[dict]) -> tuple[str, str]:
    """Show the plan and return the user's decision, with a comment if they want a change."""
    print("Plan")
    for number, task in enumerate(plan, start=1):
        print(f"  {number}. {task['agent']}: {task['instruction']}")
        print(f"     Expected output: {task['expected_output']}")

    reply = input("\nPress Enter to approve, type a change, or type 'stop': ").strip()
    if not reply:
        return "approve", ""
    if reply.lower() == "stop":
        return "reject", ""
    return "change", reply


def run_score(version: str, again: list[int] | None) -> bool:
    """Ask one version all the test questions, and compare it with the other versions."""
    settings = Settings()
    if settings.model_mode == "recorded":
        print("FAILED  The test questions need a real model. See the README.")
        return False
    if not check_reports(settings):
        return False

    questions = load_questions()
    outdated = find_outdated_evidence(questions, settings)
    if outdated:
        print("FAILED  The agreed answers do not match the loaded reports:")
        print("\n".join(f"        {problem}" for problem in outdated))
        return False
    if again == []:
        again = [question.id for question in questions]
    left_to_ask = list(again or [])

    for question in questions:
        print(f"\n{question.id}. {question.question}")
        try:
            result = get_result(question, version, settings, ask_again=question.id in left_to_ask)
        except RateLimitReached:
            numbers = "".join(f" {number}" for number in left_to_ask)
            print("\nThe model's request limit was reached. The answers so far are saved.")
            print(f"To continue later: research-team score --version {version}", end="")
            print(f" --again{numbers}" if left_to_ask else "")
            return False
        if question.id in left_to_ask:
            left_to_ask.remove(question.id)

        print("   Correct" if not result.mistakes else f"   Wrong: {'; '.join(result.mistakes)}")
        print(f"   Read the answer: research-team trace {result.run['id']}")

    print(f"\n{describe_comparison(questions, settings)}")
    return True


def run_trace(run_id: str) -> bool:
    trace = describe_run(Settings(), run_id)
    print(trace or f"FAILED  There is no run with the id {run_id}.")
    return trace is not None


def run_setup() -> bool:
    """Run each check and print its result. Return True if all of them passed."""
    try:
        settings = Settings()
    except ValidationError as error:
        print(f"FAILED  Settings: {error.errors()[0]['msg']}")
        return False

    # Run every check even if one fails, so every problem is shown at once.
    database_works = check_database(settings)
    search_works = check_search(settings)
    model_works = check_model(settings)
    return database_works and search_works and model_works


def check_database(settings: Settings) -> bool:
    try:
        create_tables(settings.database_url)
        companies = get_company_names(settings.database_url)
    except Exception as error:
        print(f"FAILED  Database: {error}")
        print("        Is it running? Start it with: docker compose up -d --wait")
        return False

    print(f"OK      Database: {len(companies)} companies loaded")
    return True


def check_search(settings: Settings) -> bool:
    if settings.search_mode == "keyword":
        print("OK      Search: by word only")
        return True
    try:
        next(create_embeddings(["ready"]))
    except Exception as error:
        print(f"FAILED  Search: the model {MODEL_NAME} could not be loaded: {error}")
        print("        To search without it, set SEARCH_MODE=keyword")
        return False

    print("OK      Search: by word and by meaning")
    return True


def check_model(settings: Settings) -> bool:
    try:
        reply = get_chat_model(settings).invoke(READY_PROMPT)
    except Exception as error:
        print(f"FAILED  Model: {error}")
        return False

    if not reply.text.strip():
        print("FAILED  Model: the reply was empty")
        return False

    if settings.model_mode == "recorded":
        print("OK      Model: sample responses in use; no real model was called")
    else:
        print(f"OK      Model: {settings.model_name} replied")
    return True
