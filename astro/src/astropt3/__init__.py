"""AstroPT3: SmolLM3-architecture multimodal astronomical foundation models."""

from transformers import AutoConfig, AutoModel

from .configuration_astropt3 import DEFAULT_MODALITIES, AstroPT3Config
from .infer import AstroPTPipeline, inspect_checkpoint, load_records
from .modalities import Encoder, ModalityConfig, ModalityRegistry, PositionEmbedder
from .modeling_astropt3 import AstroPT3Model, AstroPT3Output

AutoConfig.register("astropt3", AstroPT3Config)
AutoModel.register(AstroPT3Config, AstroPT3Model)

__all__ = [
    "DEFAULT_MODALITIES",
    "AstroPT3Config",
    "AstroPT3Model",
    "AstroPT3Output",
    "AstroPTPipeline",
    "Encoder",
    "ModalityConfig",
    "ModalityRegistry",
    "PositionEmbedder",
    "inspect_checkpoint",
    "load_records",
]
