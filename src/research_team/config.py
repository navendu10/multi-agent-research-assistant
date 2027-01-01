"""Settings for the app, read from environment variables or a local .env file."""

from pathlib import Path
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_FOLDER = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Each field is filled from the setting of the same name, such as MODEL_MODE."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    # "recorded" replays sample responses. "bedrock" calls Amazon Bedrock.
    model_mode: Literal["recorded", "bedrock"] = "recorded"

    # Used only in "bedrock" mode.
    bedrock_model_id: str | None = None
    aws_region: str | None = None
    aws_profile: str | None = None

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

    @model_validator(mode="after")
    def check_bedrock_settings(self) -> "Settings":
        """Stop early, with a clear message, if Bedrock is chosen but not set up."""
        if self.model_mode == "bedrock":
            if not self.bedrock_model_id:
                raise ValueError("MODEL_MODE=bedrock also needs BEDROCK_MODEL_ID")
            if not self.aws_region:
                raise ValueError("MODEL_MODE=bedrock also needs AWS_REGION")
        return self
