import pytest


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch, tmp_path):
    """Keep a developer's own .env and AWS settings out of the tests."""
    monkeypatch.chdir(tmp_path)
    for name in ("MODEL_MODE", "BEDROCK_MODEL_ID", "AWS_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
