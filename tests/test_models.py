import pytest
from langchain_aws import ChatBedrockConverse
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import ValidationError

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


def test_gemini_mode_shares_one_rate_limit_between_agents():
    settings = Settings(model_mode="gemini", google_api_key="test-key")
    writer = get_chat_model(settings, "writer")
    verifier = get_chat_model(settings, "verifier")
    assert isinstance(writer, ChatGoogleGenerativeAI)
    assert writer.rate_limiter is verifier.rate_limiter
    assert "test-key" not in repr(settings)


def test_gemini_mode_needs_a_key():
    with pytest.raises(ValidationError, match="GOOGLE_API_KEY"):
        Settings(model_mode="gemini")
