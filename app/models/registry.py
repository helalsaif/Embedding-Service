from app.config import ModelConfig, load_models_config, select_enabled, settings
from app.models.base import EmbeddingModel
from app.models.sentence_transformer_model import SentenceTransformerModel


class Registry:
    # Loading strategy: EAGER. All configured models are instantiated (weights
    # loaded into memory) at construction time, which happens once at startup.
    # Rationale: it surfaces bad config / missing weights immediately at boot
    # rather than on the first user request, and keeps /embed latency
    # predictable with no first-request cold-start penalty. The trade-off is a
    # slower startup and higher baseline memory; acceptable for a small,
    # fixed model list. Only the ENABLED_MODELS subset of models.yaml is
    # loaded, which bounds memory as the catalog grows.
    def __init__(self, configs: list[ModelConfig]) -> None:
        self._models: dict[str, EmbeddingModel] = {
            cfg.name: SentenceTransformerModel(
                name=cfg.name,
                hf_model_id=cfg.hf_model_id,
                description=cfg.description,
                query_prefix=cfg.query_prefix,
                passage_prefix=cfg.passage_prefix,
            )
            for cfg in configs
        }

    def get(self, name: str) -> EmbeddingModel | None:
        return self._models.get(name)

    def list(self) -> list[EmbeddingModel]:
        return list(self._models.values())


def build_registry() -> Registry:
    return Registry(select_enabled(load_models_config(), settings.enabled_models))
