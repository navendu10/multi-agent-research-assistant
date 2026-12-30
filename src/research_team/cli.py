"""The research-team command.

`research-team setup` prepares the database, then checks that the database and the model work.
"""

import argparse
import sys

from pydantic import ValidationError

from research_team.config import Settings
from research_team.db import create_tables, get_company_names
from research_team.models import get_chat_model

READY_PROMPT = "Reply with the single word: ready"


def main() -> None:
    parser = argparse.ArgumentParser(prog="research-team")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup", help="prepare the database and check that everything works")
    parser.parse_args()  # "setup" is the only command so far.

    everything_works = run_setup()
    sys.exit(0 if everything_works else 1)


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
