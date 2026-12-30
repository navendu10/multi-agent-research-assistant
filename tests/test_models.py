import pytest
from langchain_aws import ChatBedrockConverse

from research_team.cli import READY_PROMPT
from research_team.config import Settings
from research_team.models import MissingRecording, get_chat_model


def test_replays_a_recorded_response():
    assert get_chat_model(Settings()).invoke(READY_PROMPT).text == "ready"


def test_unknown_prompt_fails_instead_of_inventing_a_reply():
    with pytest.raises(MissingRecording):
        get_chat_model(Settings()).invoke("What was Siemens' revenue?")


def test_bedrock_mode_uses_the_chosen_model(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    settings = Settings(
        model_mode="bedrock", bedrock_model_id="amazon.nova-pro-v1:0", aws_region="us-east-1"
    )
    model = get_chat_model(settings)
    assert isinstance(model, ChatBedrockConverse)
    assert model.model_id == "amazon.nova-pro-v1:0"
