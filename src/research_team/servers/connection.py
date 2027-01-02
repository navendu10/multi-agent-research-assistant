"""Connects the agents to the MCP servers.

MCP (Model Context Protocol) is a standard way to offer tools to AI agents. Each server runs as
its own process, so another agent or app could use the same servers without changing them.
"""

import os
import sys
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager

from anyio.from_thread import BlockingPortal, start_blocking_portal
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from mcp import ClientSession, StdioServerParameters, Tool
from mcp.client.stdio import stdio_client

from research_team.config import Settings

SERVERS = ["research_team.servers.documents", "research_team.servers.figures"]


@contextmanager
def open_server_tools(settings: Settings) -> Iterator[list[BaseTool]]:
    """Start the servers and return their tools. The servers stop when the "with" block ends."""
    # The MCP library is asynchronous and our agents are not. The portal runs the library in a
    # background thread, and lets ordinary code call it.
    with start_blocking_portal() as portal:
        documents, figures = (
            portal.wrap_async_context_manager(connect(server, settings)) for server in SERVERS
        )
        with documents as documents_session, figures as figures_session:
            tools = []
            for session in (documents_session, figures_session):
                for tool in portal.call(session.list_tools).tools:
                    tools.append(make_agent_tool(tool, session, portal))

            # If an agent fails, close the servers first and raise the error afterwards.
            # Otherwise the MCP library would wrap it in an error of its own.
            agent_error = None
            try:
                yield tools
            except BaseException as error:
                agent_error = error
    if agent_error:
        raise agent_error


@asynccontextmanager
async def connect(server: str, settings: Settings):
    # The server gets only these two settings. It never sees the key of the language model.
    environment = {"DATABASE_URL": settings.database_url, "SEARCH_MODE": settings.search_mode}
    command = StdioServerParameters(command=sys.executable, args=["-m", server], env=environment)
    async with stdio_client(command) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        yield session


def make_agent_tool(tool: Tool, session: ClientSession, portal: BlockingPortal) -> BaseTool:
    """Wrap a server's tool in the form that LangChain agents use."""

    def call_server(**arguments) -> str:
        result = portal.call(session.call_tool, tool.name, arguments)
        text = "\n".join(block.text for block in result.content)
        if result.isError:
            raise ToolException(text)
        return text

    return StructuredTool(
        name=tool.name,
        description=tool.description,
        args_schema=tool.inputSchema,
        func=call_server,
        handle_tool_error=True,  # Send errors back to the model, so it can correct itself.
    )


def get_database_url() -> str:
    """Used by the servers. DATABASE_URL is missing when a server is started by hand."""
    return os.environ.get("DATABASE_URL") or Settings().database_url


def get_search_mode() -> str:
    return os.environ.get("SEARCH_MODE") or Settings().search_mode
