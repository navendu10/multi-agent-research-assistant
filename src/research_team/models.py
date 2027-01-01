"""Chooses which language model the agents use.

Agents call get_chat_model() and never name a model themselves, so the model can be
changed in the settings without touching any agent.
"""

import json
from typing import Any

from langchain_aws import ChatBedrockConverse
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from research_team.config import PROJECT_FOLDER, Settings

SAMPLE_RESPONSES = PROJECT_FOLDER / "recordings" / "sample.json"


def get_chat_model(settings: Settings, agent_name: str = "single_agent") -> BaseChatModel:
    """Return the model chosen by MODEL_MODE. Only the sample responses differ by agent."""
    if settings.model_mode == "bedrock":
        return ChatBedrockConverse(
            model=settings.bedrock_model_id,
            region_name=settings.aws_region,
            credentials_profile_name=settings.aws_profile,
        )

    all_replies = json.loads(SAMPLE_RESPONSES.read_text(encoding="utf-8"))
    return RecordedChatModel(replies=all_replies[agent_name])


class MissingRecording(LookupError):
    """No sample response is stored for this question."""


class RecordedChatModel(BaseChatModel):
    """A stand-in model that looks up stored replies, so no AWS account is needed.

    If a question has no stored reply, it raises an error. It never makes one up, because a
    made-up reply could be mistaken for a real answer.
    """

    # Maps the first line of each request to its stored replies, in order. A reply is either
    # {"text": "..."} or {"tool_calls": [{"name": "...", "args": {...}}]}.
    replies: dict[str, list[dict[str, Any]]]

    @property
    def _llm_type(self) -> str:
        """LangChain requires every model to have a type name."""
        return "recorded"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "RecordedChatModel":
        """LangChain calls this to describe the tools. Stored replies do not need them."""
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        """LangChain calls this method each time it needs the model's next reply."""
        request = next(m.text for m in messages if isinstance(m, HumanMessage))
        question = request.splitlines()[0]
        replies_so_far = sum(isinstance(m, AIMessage) for m in messages)

        stored_replies = self.replies.get(question, [])
        if replies_so_far >= len(stored_replies):
            raise MissingRecording(
                f"No sample response for: {question!r}. Set MODEL_MODE=bedrock to ask anything."
            )

        stored = stored_replies[replies_so_far]
        reply = AIMessage(
            content=stored.get("text", ""),
            tool_calls=[
                {**call, "id": f"call-{replies_so_far}-{number}"}
                for number, call in enumerate(stored.get("tool_calls", []))
            ],
        )
        return ChatResult(generations=[ChatGeneration(message=reply)])
