"""The research-team command.

research-team setup                   Prepare the database and check that everything works.
research-team load                    Download the annual reports and load them.
research-team ask "question"          Ask the single agent.
research-team ask --team "question"   Ask the agent team. Add --no-skills to switch skills off.
research-team resume RUN_ID           Continue a team run that stopped.
research-team trace RUN_ID            Show every step of a run.
"""

import argparse
import sys

from pydantic import ValidationError

from research_team.config import Settings
from research_team.db import create_tables, get_company_names
from research_team.loading import load_all_reports
from research_team.models import MissingRecording, get_chat_model
from research_team.runs import RunError, ask_the_single_agent, continue_team_run, start_team_run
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
    arguments = parser.parse_args()

    if arguments.command == "setup":
        succeeded = run_setup()
    elif arguments.command == "load":
        succeeded = run_load()
    elif arguments.command == "resume":
        succeeded = run_team(arguments.run_id, Settings())
    elif arguments.command == "trace":
        succeeded = run_trace(arguments.run_id)
    elif arguments.team:
        settings = Settings()
        run_id = start_team_run(arguments.question, settings, use_skills=not arguments.no_skills)
        succeeded = run_team(run_id, settings)
    else:
        succeeded = run_ask(arguments.question)
    sys.exit(0 if succeeded else 1)


def run_load() -> bool:
    settings = Settings()
    if not check_database(settings):
        return False
    return load_all_reports(settings)


def run_ask(question: str) -> bool:
    settings = Settings()
    if settings.model_mode == "recorded":
        print(SAMPLE_NOTICE)
    try:
        run_id, answer = ask_the_single_agent(question, settings)
    except MissingRecording as error:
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

    # Run both checks even if the first one fails, so every problem is shown at once.
    database_works = check_database(settings)
    model_works = check_model(settings)
    return database_works and model_works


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
        print("OK      Model: sample responses in use; Amazon Bedrock was not called")
    else:
        print(f"OK      Model: {settings.bedrock_model_id} replied")
    return True
