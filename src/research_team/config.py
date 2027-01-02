"""Settings for the app, read from environment variables or a local .env file."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_FOLDER = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Each field is filled from the setting of the same name, such as MODEL_MODE."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    # "recorded" replays sample responses. The other two call a real model.
    model_mode: Literal["recorded", "bedrock", "gemini"] = "recorded"

    # Used only in "bedrock" mode.
    bedrock_model_id: str | None = None
    aws_region: str | None = None
    aws_profile: str | None = None

    # Used only in "gemini" mode. SecretStr keeps the key out of logs and error messages.
    google_api_key: SecretStr | None = None
    gemini_model_id: str = "gemini-3.5-flash-lite"
    # Keep this below your project's limit, which Google AI Studio shows.
    gemini_requests_per_minute: int = Field(default=10, gt=0)

    # "keyword" matches words. "both" also matches meaning, which finds more but needs embeddings.
    search_mode: Literal["both", "keyword"] = "both"

    # How often an agent may search for one task. Each search makes the next one cost more, because
    # the agent reads everything again. Raise this if answers often come back incomplete.
    max_searches_per_task: int = Field(default=5, gt=0)

    # A run stops when it has used this many tokens, to limit what one question can cost.
    max_tokens_per_run: int = 200_000

    # The model's price in US dollars for one million tokens. Used only to show the cost of a run.
    input_token_price: float | None = None
    output_token_price: float | None = None

    db_port: int = 5433
    db_name: str = "research"

    # Where the downloaded reports are kept. Git ignores this folder.
    reports_folder: Path = PROJECT_FOLDER / "data" / "reports"

    @property
    def database_url(self) -> str:
        return f"postgresql://research:research@127.0.0.1:{self.db_port}/{self.db_name}"

    @property
    def model_name(self) -> str:
        names = {
            "recorded": "sample responses",
            "bedrock": self.bedrock_model_id,
            "gemini": self.gemini_model_id,
        }
        return names[self.model_mode]

    @model_validator(mode="after")
    def check_model_settings(self) -> "Settings":
        """Stop early, with a clear message, if the chosen model is not set up."""
        if self.model_mode == "bedrock":
            if not self.bedrock_model_id:
                raise ValueError("MODEL_MODE=bedrock also needs BEDROCK_MODEL_ID")
            if not self.aws_region:
                raise ValueError("MODEL_MODE=bedrock also needs AWS_REGION")
        if self.model_mode == "gemini" and not self.google_api_key:
            raise ValueError("MODEL_MODE=gemini also needs GOOGLE_API_KEY")
        return self
