import pytest
from pydantic import ValidationError

from research_team.config import Settings


def test_runs_on_recorded_responses_by_default():
    assert Settings().model_mode == "recorded"


def test_bedrock_mode_needs_a_model(monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "bedrock")
    with pytest.raises(ValidationError, match="BEDROCK_MODEL_ID"):
        Settings()


def test_bedrock_mode_needs_a_region(monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "bedrock")
    monkeypatch.setenv("BEDROCK_MODEL_ID", "amazon.nova-pro-v1:0")
    with pytest.raises(ValidationError, match="AWS_REGION"):
        Settings()
