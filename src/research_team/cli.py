"""The research-team command.

research-team setup            Prepare the database and check that everything works.
research-team load             Download the annual reports and load them into the database.
research-team ask "question"   Ask the single agent a question.
"""

import argparse
import sys

from pydantic import ValidationError

from research_team.config import Settings
from research_team.db import create_tables, get_company_names
from research_team.loading import load_all_reports
from research_team.models import MissingRecording, get_chat_model
from research_team.single_agent import ask_single_agent, describe_tool_calls

READY_PROMPT = "Reply with the single word: ready"


def main() -> None:
    parser = argparse.ArgumentParser(prog="research-team")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup", help="prepare the database and check that everything works")
    commands.add_parser("load", help="download the annual reports and load them")
    ask_command = commands.add_parser("ask", help="ask the single agent a question")
    ask_command.add_argument("question")
    arguments = parser.parse_args()

    if arguments.command == "setup":
        succeeded = run_setup()
    elif arguments.command == "load":
        succeeded = run_load()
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
    try:
        messages = ask_single_agent(question, get_chat_model(settings), settings.database_url)
    except MissingRecording as error:
        print(f"FAILED  {error}")
        return False

    if settings.model_mode == "recorded":
        print("Sample response, written by hand. The tools ran for real; no model was called.\n")
    for tool_call in describe_tool_calls(messages):
        print(f"  used {tool_call}")
    print(f"\n{messages[-1].text}")
    return True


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
