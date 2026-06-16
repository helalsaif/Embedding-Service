from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelConfig(BaseModel):
    name: str
    hf_model_id: str
    description: str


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
    cache_maxsize: int = Field(
        default=1024,
        validation_alias="CACHE_MAXSIZE",
    )


settings = Settings()


def load_models_config(path: Path | None = None) -> list[ModelConfig]:
    config_path = path if path is not None else settings.models_config_path
    raw = yaml.safe_load(config_path.read_text()) or []
    if not isinstance(raw, list):
        raise ValueError(
            f"{config_path} must contain a YAML list of model entries, got {type(raw).__name__}."
        )
    return [ModelConfig.model_validate(entry) for entry in raw]
