"""Records what happens in each run: steps, tokens, time, approvals and versions."""

import time
import uuid
from typing import Any

import psycopg
from langchain_core.callbacks import BaseCallbackHandler
from psycopg.rows import dict_row

from research_team.tools import REMOVED_PASSAGE

LONGEST_DETAIL = 300  # Characters. Keeps the trace readable.


class TokenLimitReached(Exception):
    """The run has used all the tokens it is allowed."""


class RunLog:
    """Writes the log of one run to the database."""

    def __init__(self, database_url: str, run_id: str) -> None:
        self.database_url = database_url
        self.run_id = run_id

    @classmethod
    def start(cls, database_url: str, **run_details: str) -> "RunLog":
        """Create a new run. run_details fills the columns of the runs table."""
        run_id = uuid.uuid4().hex[:8]
        with psycopg.connect(database_url) as connection:
            connection.execute(
                "INSERT INTO runs"
                " (id, question, version, model, search, instructions_version, skills)"
                " VALUES (%(id)s, %(question)s, %(version)s, %(model)s, %(search)s,"
                " %(instructions_version)s, %(skills)s)",
                {"id": run_id, **run_details},
            )
        return cls(database_url, run_id)

    def add_step(
        self,
        agent: str,
        kind: str,
        detail: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        seconds: float = 0,
    ) -> None:
        with psycopg.connect(self.database_url) as connection:
            connection.execute(
                "INSERT INTO run_steps"
                " (run_id, agent, kind, detail, input_tokens, output_tokens, seconds)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (
                    self.run_id,
                    agent,
                    kind,
                    detail[:LONGEST_DETAIL],
                    input_tokens,
                    output_tokens,
                    seconds,
                ),
            )

    def add_approval(self, decision: str, comment: str, decided_by: str) -> None:
        with psycopg.connect(self.database_url) as connection:
            connection.execute(
                "INSERT INTO approvals (run_id, decision, comment, decided_by)"
                " VALUES (%s, %s, %s, %s)",
                (self.run_id, decision, comment, decided_by),
            )

    def finish(self, status: str, answer: str) -> None:
        with psycopg.connect(self.database_url) as connection:
            connection.execute(
                "UPDATE runs SET status = %s, answer = %s WHERE id = %s",
                (status, answer, self.run_id),
            )

    def tokens_used(self) -> int:
        with psycopg.connect(self.database_url) as connection:
            row = connection.execute(
                "SELECT coalesce(sum(input_tokens + output_tokens), 0) FROM run_steps"
                " WHERE run_id = %s",
                (self.run_id,),
            ).fetchone()
        return row[0]

    def read(self) -> dict[str, Any] | None:
        """Return the run with its steps and approvals, or None if it does not exist."""
        with psycopg.connect(self.database_url, row_factory=dict_row) as connection:
            run = connection.execute("SELECT * FROM runs WHERE id = %s", (self.run_id,)).fetchone()
            if run is None:
                return None
            for table in ("run_steps", "approvals"):
                run[table] = connection.execute(
                    f"SELECT * FROM {table} WHERE run_id = %s ORDER BY id", (self.run_id,)
                ).fetchall()
        return run


class AgentRecorder(BaseCallbackHandler):
    """Logs one agent's model calls and tool calls.

    LangChain calls the methods below by name, before and after each call.
    """

    raise_error = True  # Without this, LangChain would ignore TokenLimitReached.

    def __init__(self, log: RunLog, agent: str, allowed_tools: set[str], token_limit: int):
        self.log = log
        self.agent = agent
        self.allowed_tools = allowed_tools
        self.token_limit = token_limit
        self.start_times: dict[Any, float] = {}
        self.tool_descriptions: dict[Any, str] = {}

    def on_chat_model_start(self, *args: Any, run_id: Any, **kwargs: Any) -> None:
        if self.log.tokens_used() >= self.token_limit:
            raise TokenLimitReached(f"the run reached its limit of {self.token_limit:,} tokens")
        self.start_times[run_id] = time.monotonic()

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        reply = response.generations[0][0].message
        usage = reply.usage_metadata or {"input_tokens": 0, "output_tokens": 0}
        requested = [call["name"] for call in reply.tool_calls]
        self.log.add_step(
            self.agent,
            "model call",
            f"asked for {', '.join(requested)}" if requested else "wrote a reply",
            usage["input_tokens"],
            usage["output_tokens"],
            time.monotonic() - self.start_times.pop(run_id),
        )
        # LangChain refuses tools that the agent was not given. Make each attempt visible.
        for name in requested:
            if name not in self.allowed_tools:
                self.log.add_step(self.agent, "refused tool", name)

    def on_tool_start(self, tool: dict, input_str: str, *, run_id: Any, **kwargs: Any) -> None:
        self.start_times[run_id] = time.monotonic()
        self.tool_descriptions[run_id] = f"{tool['name']} {input_str}"

    def on_tool_end(self, output: Any, *, run_id: Any, **kwargs: Any) -> None:
        seconds = time.monotonic() - self.start_times.pop(run_id)
        self.log.add_step(
            self.agent, "tool call", self.tool_descriptions.pop(run_id), seconds=seconds
        )
        if REMOVED_PASSAGE in str(output):
            self.log.add_step(self.agent, "removed text", "a passage looked like an instruction")
