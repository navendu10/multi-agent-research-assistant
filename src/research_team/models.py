"""Chooses which language model the agents use.

Agents call get_chat_model() and never name a model themselves, so the model can be
changed in the settings without touching any agent.
"""

import json
from pathlib import Path
from typing import Any

from langchain_aws import ChatBedrockConverse
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from research_team.config import Settings

PROJECT_FOLDER = Path(__file__).resolve().parents[2]
SAMPLE_RESPONSES = PROJECT_FOLDER / "recordings" / "sample.json"


def get_chat_model(settings: Settings) -> BaseChatModel:
    """Return the model chosen by MODEL_MODE."""
    if settings.model_mode == "bedrock":
        return ChatBedrockConverse(
            model=settings.bedrock_model_id,
            region_name=settings.aws_region,
            credentials_profile_name=settings.aws_profile,
        )

    replies = json.loads(SAMPLE_RESPONSES.read_text(encoding="utf-8"))
    return RecordedChatModel(replies=replies)


class MissingRecording(LookupError):
    """No sample response is stored for this prompt."""


class RecordedChatModel(BaseChatModel):
    """A stand-in model that looks up stored replies, so no AWS account is needed.

    If a prompt has no stored reply, it raises an error. It never makes one up, because a
    made-up reply could be mistaken for a real answer.
    """

    # Maps each prompt to its stored reply.
    replies: dict[str, str]

    @property
    def _llm_type(self) -> str:
        """LangChain requires every model to have a type name."""
        return "recorded"

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        """LangChain calls this method when an agent uses model.invoke(...)."""
        prompt = messages[-1].text
        if prompt not in self.replies:
            raise MissingRecording(f"No recorded response for: {prompt!r}")

        reply = AIMessage(content=self.replies[prompt])
        return ChatResult(generations=[ChatGeneration(message=reply)])
