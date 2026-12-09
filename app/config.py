from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelConfig(BaseModel):
    name: str
    hf_model_id: str
    description: str
    # Some checkpoints are trained with input prefixes (e.g. e5: "query: " /
    # "passage: "; bge: an instruction before queries only). They are part of
    # the model's contract, so they live in config next to the checkpoint and
    # are applied by the service when the caller declares an input_type.
    query_prefix: str = ""
    passage_prefix: str = ""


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
    # Comma-separated subset of models.yaml names to load. Empty means all.
    # models.yaml is the catalog of known models; this selects what one
    # process actually holds in memory.
    enabled_models: str = Field(
        default="",
        validation_alias="ENABLED_MODELS",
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


def select_enabled(configs: list[ModelConfig], enabled: str) -> list[ModelConfig]:
    """Filter the catalog to the comma-separated names in `enabled` (empty = all)."""
    names = [name.strip() for name in enabled.split(",") if name.strip()]
    if not names:
        return configs
    by_name = {cfg.name: cfg for cfg in configs}
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise ValueError(
            f"ENABLED_MODELS lists unknown models {unknown}. Known: {sorted(by_name)}."
        )
    return [by_name[name] for name in names]
