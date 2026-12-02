"""AstroPT3: SmolLM3-architecture multimodal astronomical foundation models."""

from transformers import AutoConfig, AutoModel

from .configuration_astropt3 import DEFAULT_MODALITIES, AstroPT3Config
from .modalities import Encoder, FourSpaceEmbedder, ModalityConfig, ModalityRegistry
from .modeling_astropt3 import AstroPT3Model, AstroPT3Output

AutoConfig.register("astropt3", AstroPT3Config)
AutoModel.register(AstroPT3Config, AstroPT3Model)

__all__ = [
    "DEFAULT_MODALITIES",
    "AstroPT3Config",
    "AstroPT3Model",
    "AstroPT3Output",
    "Encoder",
    "FourSpaceEmbedder",
    "ModalityConfig",
    "ModalityRegistry",
]
