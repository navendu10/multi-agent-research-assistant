"""The one place that decides which language model the agents use."""

import json
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from research_team.config import Settings

RECORDINGS = Path(__file__).resolve().parents[2] / "recordings"


class MissingRecording(LookupError):
    """No sample response is stored for this prompt."""


class RecordedChatModel(BaseChatModel):
    """Replays stored responses, so the app runs without an AWS account.

    An unknown prompt raises an error: a made-up reply could be mistaken for a real answer.
    """

    replies: dict[str, str]

    @classmethod
    def from_file(cls, path: Path) -> "RecordedChatModel":
        return cls(replies=json.loads(path.read_text(encoding="utf-8")))

    @property
    def _llm_type(self) -> str:
        return "recorded"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt = messages[-1].text
        if prompt not in self.replies:
            raise MissingRecording(f"No recorded response for: {prompt!r}")
        message = AIMessage(content=self.replies[prompt])
        return ChatResult(generations=[ChatGeneration(message=message)])


def get_chat_model(settings: Settings) -> BaseChatModel:
    if settings.model_mode == "recorded":
        return RecordedChatModel.from_file(RECORDINGS / "sample.json")

    from langchain_aws import ChatBedrockConverse

    return ChatBedrockConverse(
        model=settings.bedrock_model_id,
        region_name=settings.aws_region,
        credentials_profile_name=settings.aws_profile,
    )
