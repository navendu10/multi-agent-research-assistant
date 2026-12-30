import pytest
from pydantic import ValidationError

from research_team.config import Settings


def test_runs_on_recorded_responses_by_default():
    assert Settings().model_mode == "recorded"


def test_bedrock_mode_names_every_missing_setting(monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "bedrock")
    with pytest.raises(ValidationError, match="BEDROCK_MODEL_ID and AWS_REGION"):
        Settings()
