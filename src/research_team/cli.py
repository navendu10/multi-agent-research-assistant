"""Command line entry point."""

import argparse
import sys
from collections.abc import Callable

from pydantic import ValidationError

from research_team.config import Settings
from research_team.db import apply_schema, company_names
from research_team.models import get_chat_model

READY_PROMPT = "Reply with the single word: ready"


def _check_database(settings: Settings) -> str:
    apply_schema(settings.database_url)
    return f"{len(company_names(settings.database_url))} companies loaded"


def _check_model(settings: Settings) -> str:
    reply = get_chat_model(settings).invoke(READY_PROMPT)
    if not reply.text.strip():
        raise RuntimeError("the model returned an empty reply")
    if settings.model_mode == "recorded":
        return "sample responses in use; Amazon Bedrock was not called"
    return f"{settings.bedrock_model_id} replied"


def setup() -> int:
    """Prepare the database and check that every part works."""
    try:
        settings = Settings()
    except ValidationError as error:
        for problem in error.errors():
            print(f"FAILED  Settings: {problem['msg']}")
        return 1

    checks: dict[str, Callable[[Settings], str]] = {
        "Database": _check_database,
        "Model": _check_model,
    }
    failed = False
    for name, check in checks.items():
        try:
            print(f"OK      {name}: {check(settings)}")
        except Exception as error:  # Report every failed part, not only the first.
            failed = True
            print(f"FAILED  {name}: {error}")
    return int(failed)


def main() -> None:
    parser = argparse.ArgumentParser(prog="research-team")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup", help="prepare the database and check that every part works")
    parser.parse_args()
    sys.exit(setup())
