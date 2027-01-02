"""Starts, continues and resumes runs. The command line uses this file, and so will the web page."""

import getpass
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from langchain_core.exceptions import ModelRateLimitError
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from research_team import single_agent
from research_team.config import Settings
from research_team.fingerprint import make_fingerprint
from research_team.models import get_chat_model
from research_team.run_log import AgentRecorder, RunLog, TokenLimitReached
from research_team.screening import looks_like_injection
from research_team.servers.connection import open_server_tools
from research_team.skills import SKILL_FOR_AGENT, get_skill
from research_team.team import formats
from research_team.team.agents import AgentRunner, get_instructions_version
from research_team.team.graph import ResearchTeam
from research_team.tools import calculate, describe_reports

REFUSED_QUESTION = "Refused: the question looks like an attempt to change the agents' instructions."

# The only types of our own that a saved run may contain.
SAVED_TYPES = [formats.Task, formats.Evidence, formats.Draft, formats.Problem]


class RunError(Exception):
    """A run cannot continue. The message says why."""


class RateLimitReached(RunError):
    """The model accepts no more requests for now."""


@dataclass
class Progress:
    """Where a run is now. It has either a plan that needs a decision, or an answer."""

    plan: list[dict] | None = None
    answer: str | None = None


def ask_the_single_agent(question: str, settings: Settings) -> tuple[str, str]:
    """Return the run id and the answer."""
    log = RunLog.start(
        settings.database_url,
        question=question,
        version="single_agent",
        **describe_single_agent_versions(settings),
    )
    if looks_like_injection(question):
        log.finish("refused", REFUSED_QUESTION)
        return log.run_id, REFUSED_QUESTION

    try:
        with open_server_tools(settings) as server_tools:
            tools = [*server_tools, calculate]
            tool_names = {tool.name for tool in tools}
            recorder = AgentRecorder(log, "single_agent", tool_names, settings.max_tokens_per_run)
            messages = single_agent.ask_single_agent(
                question, get_chat_model(settings), tools, settings.database_url, recorder
            )
    except (TokenLimitReached, GraphRecursionError) as error:
        answer = f"Gave up: {error}"
        log.finish("gave up", answer)
        return log.run_id, answer
    except ModelRateLimitError as error:
        log.finish("stopped", f"Stopped: {error}")
        raise RateLimitReached(
            "The model's request limit was reached. Wait, then ask again."
        ) from error
    except Exception as error:
        log.finish("stopped", f"Stopped: {error}")
        raise
    answer = messages[-1].text
    log.finish("finished", answer)
    return log.run_id, answer


def start_team_run(question: str, settings: Settings, use_skills: bool = True) -> str:
    """Record a new run and return its id. continue_team_run does the work."""
    log = RunLog.start(
        settings.database_url,
        question=question,
        version="team",
        **describe_team_versions(settings, use_skills),
    )
    if looks_like_injection(question):
        log.finish("refused", REFUSED_QUESTION)
    return log.run_id


def continue_team_run(
    run_id: str,
    settings: Settings,
    decision: str | None = None,
    comment: str = "",
    get_model: Callable[[str], BaseChatModel] | None = None,
) -> Progress:
    """Work until the run needs a decision or has an answer.

    This also resumes a run that stopped halfway: finished steps are not repeated.
    decision is "approve", "change" or "reject". Tests pass their own get_model.
    """
    log = RunLog(settings.database_url, run_id)
    run = log.read()
    if run is None or run["version"] != "team":
        raise RunError(f"There is no team run with the id {run_id}.")
    if run["answer"] is not None:
        return Progress(answer=run["answer"])

    # One answer must come from one set of versions, or its log would be wrong.
    use_skills = run["skills"] != "off"
    for name, current in describe_team_versions(settings, use_skills).items():
        if run[name] != current:
            label = name.replace("_", " ")
            raise RunError(f"The {label} changed since this run started. Ask the question again.")

    get_model = get_model or (lambda agent_name: get_chat_model(settings, agent_name))
    with (
        open_server_tools(settings) as server_tools,
        open_graph(
            settings,
            AgentRunner(settings, log, get_model, use_skills, [*server_tools, calculate]),
        ) as graph,
    ):
        config = {"configurable": {"thread_id": run_id}}
        saved = graph.get_state(config)

        if not saved.values:
            next_input = {"question": run["question"]}
        elif saved.interrupts:
            if decision is None:
                return Progress(plan=saved.interrupts[0].value)
            next_input = Command(
                resume={
                    "decision": decision,
                    "comment": comment,
                    "decided_by": getpass.getuser(),
                }
            )
        else:
            next_input = None  # Continue from the last saved step.

        try:
            graph.invoke(next_input, config)
        except TokenLimitReached as error:
            raise RunError(
                f"Stopped: {error}. Raise MAX_TOKENS_PER_RUN and resume to continue."
            ) from error
        except ModelRateLimitError as error:
            raise RateLimitReached(
                "The model's request limit was reached. The run is saved. Wait, then resume it."
            ) from error

        saved = graph.get_state(config)
        if saved.interrupts:
            return Progress(plan=saved.interrupts[0].value)
        return Progress(answer=saved.values["answer"])


@contextmanager
def open_graph(settings: Settings, runner: AgentRunner) -> Iterator[CompiledStateGraph]:
    """Connect the team to the database, where LangGraph saves the state after every step."""
    with PostgresSaver.from_conn_string(settings.database_url) as checkpointer:
        checkpointer.serde = JsonPlusSerializer(allowed_msgpack_modules=SAVED_TYPES)
        checkpointer.setup()
        yield ResearchTeam(runner).build(checkpointer)


def describe_single_agent_versions(settings: Settings) -> dict[str, str]:
    return {
        "model": settings.model_name,
        "search": settings.search_mode,
        "instructions_version": make_fingerprint(
            single_agent.INSTRUCTIONS, describe_reports(settings.database_url)
        ),
        "skills": "off",
    }


def describe_team_versions(settings: Settings, use_skills: bool) -> dict[str, str]:
    skills = [get_skill(agent_name) for agent_name in SKILL_FOR_AGENT] if use_skills else []
    return {
        "model": settings.model_name,
        "search": settings.search_mode,
        "instructions_version": get_instructions_version(settings.database_url),
        "skills": ", ".join(skill.describe_version() for skill in skills) or "off",
    }
