from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="",
        extra="ignore",
    )

    models_config_path: Path = Field(
        default=Path("models.yaml"),
        validation_alias="MODELS_CONFIG_PATH",
    )


settings = Settings()
