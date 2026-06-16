from app.config import ModelConfig, load_models_config
from app.models.base import EmbeddingModel
from app.models.sentence_transformer_model import SentenceTransformerModel


class Registry:
    # Loading strategy: EAGER. All configured models are instantiated (weights
    # loaded into memory) at construction time, which happens once at startup.
    # Rationale: it surfaces bad config / missing weights immediately at boot
    # rather than on the first user request, and keeps /embed latency
    # predictable with no first-request cold-start penalty. The trade-off is a
    # slower startup and higher baseline memory; acceptable for a small,
    # fixed model list.
    def __init__(self, configs: list[ModelConfig]) -> None:
        self._models: dict[str, EmbeddingModel] = {
            cfg.name: SentenceTransformerModel(
                name=cfg.name,
                hf_model_id=cfg.hf_model_id,
                description=cfg.description,
            )
            for cfg in configs
        }

    def get(self, name: str) -> EmbeddingModel | None:
        return self._models.get(name)

    def list(self) -> list[EmbeddingModel]:
        return list(self._models.values())


def build_registry() -> Registry:
    return Registry(load_models_config())
