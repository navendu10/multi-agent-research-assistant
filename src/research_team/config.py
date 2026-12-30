"""Settings, read from environment variables or a local .env file."""

from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    model_mode: Literal["recorded", "bedrock"] = "recorded"
    bedrock_model_id: str | None = None
    aws_region: str | None = None
    aws_profile: str | None = None
    db_port: int = 5433

    @property
    def database_url(self) -> str:
        return f"postgresql://research:research@127.0.0.1:{self.db_port}/research"

    @model_validator(mode="after")
    def _bedrock_needs_model_and_region(self) -> "Settings":
        if self.model_mode == "bedrock":
            required = {"BEDROCK_MODEL_ID": self.bedrock_model_id, "AWS_REGION": self.aws_region}
            missing = [name for name, value in required.items() if not value]
            if missing:
                raise ValueError(f"MODEL_MODE=bedrock also needs {' and '.join(missing)}")
        return self
