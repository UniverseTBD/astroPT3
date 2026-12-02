"""AstroPT3: SmolLM3 decoder body with unified 4D photon flows and regression heads.

Sequence contract (built by data/packing.py):
- ``input_ids`` [B, T] hold special-token ids everywhere; calibrated 2D image
  bands share ``photon_2d`` (220–222) and 1D spectra share ``photon_1d``
  (223–225), while display RGB (``galaxies``) and ADR 0008 scalars keep unique
  frozen blocks.
- Continuous content is ADDED on top of ``embed_tokens``:
  - Photon spans add ``encoder_g(z) + obs_embed(box)`` at ``mask`` and
    ``query_embed(box)`` at ``left_shift_mask(mask)`` via ``FourSpaceEmbedder``,
    so every transformer layer knows the next token's 4D physical box.
  - Standalone patch modalities (display RGB) add ``encoder_m(z) + pos_embed_m(pos)``;
    scalars add ``encoder_m(value)`` directly onto their unique token embedding.
- ``position_ids`` restart at 0 at each object; with ``attention_mask=None``
  transformers' ``create_causal_mask`` detects the packed format and applies
  block-diagonal (doc) masking (torch >= 2.6).
- Loss: predictions read one position LEFT of each modality token
  (``<|begin_m|>`` predicts patch 0 — astroPT's ``starts-1`` alignment).
  Each family's loss is one mean over all of its tokens (so a modality
  counts in proportion to its tokens in the batch); image and spectrum
  token NLLs are first divided by the modality's ``input_size`` (nats per
  dimension, so patch size does not set the weight). Present families
  combine at image:spectrum:scalar 1:1:0.1. ``modality_losses`` stay the
  raw per-token means. No loss on special or pad
  tokens unless ``special_token_ce_weight > 0``.
- Patch modalities pass through a span-independent ``JetFormerFlow``
  (shared ``flows["photon_2d"]`` / ``flows["photon_1d"]``, plus standalone
  ``flows["galaxies"]``) to latent z that is both embedded and predicted by a
  ``GMMHead``, with per-modality loss ``mean(NLL_GMM(z) - logdet)``.
- ADR 0008 scalar modalities (``ModalityConfig.scalar``) bypass flows:
  continuous scalars use a ``GMMHead`` on raw normalized values, and
  categorical scalars use ``CategoricalHead`` with cross-entropy.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.smollm3.modeling_smollm3 import (
    SmolLM3Model,
    SmolLM3PreTrainedModel,
)
from transformers.utils.generic import ModelOutput

from .configuration_astropt3 import AstroPT3Config
from .flows import FlowCoupling
from .modalities import (
    PHOTON_GROUPS,
    build_modality_decoders,
    build_modality_inputs,
    compute_modality_losses,
    embed_modalities,
    left_shift_mask,
    modality_plan,
    noise_sigmas,
    resolve_module_key,
)
from .tokenization import PAD_ID


@dataclass
class AstroPT3Output(ModelOutput):
    loss: torch.Tensor | None = None
    modality_losses: dict | None = None
    family_losses: dict | None = None
    predictions: dict | None = None
    last_hidden_state: torch.Tensor | None = None
    # per-layer states (embeddings first, HF convention), populated only
    # when forward(output_hidden_states=True); the linear probe pools the
    # central layer from here (astroPT convention)
    hidden_states: tuple | None = None


class AstroPT3Model(SmolLM3PreTrainedModel):
    config_class = AstroPT3Config

    def __init__(self, config: AstroPT3Config):
        super().__init__(config)
        self.model = SmolLM3Model(config)
        plan = self.modality_plan = modality_plan(config.modalities)
        self.modality_names = plan.names
        self.modality_input_sizes = plan.input_sizes
        self.scalar_names = plan.scalar_names
        self.categorical_names = plan.categorical_names
        self.pre_flow_noise_max = plan.pre_flow_noise_max
        self.box_embedder, self.encoders, self.flows, self.pos_embeds = (
            build_modality_inputs(config)
        )
        self.decoders = build_modality_decoders(config, unpack=True)
        if config.special_token_ce_weight > 0:
            self.special_head = nn.Linear(
                config.hidden_size, config.vocab_size, bias=False
            )
        # Noise-curriculum position (jetformer, astroPT v2 semantics):
        # sigma = noise_max + (noise_min - noise_max) * frac, so frac 0 -> 1
        # anneals noise_max -> noise_min over training. Default 1.0 means
        # sigma = noise_min (= 0 by default).
        self.jet_noise_frac = 1.0
        self.post_init()
        for flow in self.flows.values():
            flow.reset_coupling_outputs()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, FlowCoupling):
            module.reset_permutations()

    def set_jet_noise_frac(self, frac: float):
        self.jet_noise_frac = min(max(frac, 0.0), 1.0)

    def _jet_noise_sigma(self) -> float:
        return noise_sigmas(
            self.jet_noise_frac, self.config.jetformer_noise_max, self.config.jetformer_noise_min, True
        )[1]

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module):
        if not isinstance(value, nn.Embedding):
            raise TypeError("AstroPT3 input embeddings must be nn.Embedding")
        self.model.embed_tokens = value

    def module_key(
        self,
        name: str,
        input_ids: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> str:
        """Resolve a modality name (or zero-shot held-out photon span) to its module key."""
        return resolve_module_key(
            name, self.modality_plan.groups, self.flows, input_ids, mask
        )

    def flow_span(
        self,
        key: str,
        values: torch.Tensor,
        positions: torch.Tensor,
        object_ids: torch.Tensor,
        *,
        reverse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a shared 4D photon flow (encoding boxes first) or standalone flow."""
        flow = self.flows[key]
        if key in PHOTON_GROUPS:
            assert self.box_embedder is not None
            flow_pos = self.box_embedder.encode_flow(positions)
        else:
            flow_pos = positions
        return flow(
            values.to(next(flow.parameters()).dtype),
            flow_pos,
            object_ids,
            reverse=reverse,
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        modality_values: dict | None = None,
        modality_masks: dict | None = None,
        modality_positions: dict | None = None,
        position_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        compute_loss: bool = True,
        output_hidden_states: bool = False,
        values_are_latents: bool = False,
        next_query_box: torch.Tensor | None = None,
        **kwargs,
    ) -> AstroPT3Output:
        if values_are_latents and (compute_loss or self.training):
            raise ValueError("pre-flowed latent values are supported only for loss-free inference")
        modality_values = modality_values or {}
        modality_masks = modality_masks or {}
        modality_positions = modality_positions or {}

        pre_flow_scale, latent_sigma = noise_sigmas(
            self.jet_noise_frac,
            self.config.jetformer_noise_max,
            self.config.jetformer_noise_min,
            self.training,
        )
        inputs_embeds, flow_targets, flow_logdets = embed_modalities(
            self,
            self.model.embed_tokens(input_ids),
            input_ids,
            position_ids,
            modality_values,
            modality_masks,
            modality_positions,
            pre_flow_scale=pre_flow_scale,
            latent_sigma=latent_sigma,
            values_are_latents=values_are_latents,
            check_col0=True,
            next_query_box=next_query_box,
        )
        body_out = self.model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=output_hidden_states,
        )
        hidden = body_out.last_hidden_state

        predictions, modality_losses, family_losses, loss = {}, {}, {}, None
        if compute_loss:
            plan = self.modality_plan
            loss_names = [
                n for n in plan.names if n in modality_masks and modality_masks[n].any()
            ] + [
                n for n in modality_masks
                if n not in plan.groups and modality_masks[n].any()
            ]
            preds, targets, families = {}, {}, {}
            for name in loss_names:
                mask = modality_masks[name]
                if mask[:, 0].any():
                    raise ValueError(
                        f"modality '{name}' token at sequence position 0 has no "
                        "preceding token to predict it from (missing <|bos|>?)"
                    )
                dec_key = self.module_key(name, input_ids, mask)
                preds[name] = self.decoders[dec_key](hidden[left_shift_mask(mask)])
                targets[name] = modality_values[name] if name in plan.scalar_names else flow_targets[name]
                families[name] = plan.families.get(
                    name, "image" if dec_key == "photon_2d" else "spectrum"
                )
            res = compute_modality_losses(
                plan,
                preds,
                targets,
                flow_logdets,
                families=families,
                return_predictions=True,
                zero_template=hidden,
            )
            loss = res["loss"]
            modality_losses = res["modality_losses"]
            family_losses = res["family_losses"]
            predictions = res["predictions"]

            if self.config.special_token_ce_weight > 0:
                logits = self.special_head(hidden[:, :-1])
                targets = input_ids[:, 1:]
                ce = F.cross_entropy(
                    logits.reshape(-1, self.config.vocab_size),
                    targets.reshape(-1),
                    ignore_index=PAD_ID,
                )
                modality_losses["special_ce"] = ce
                loss = loss + self.config.special_token_ce_weight * ce

        return AstroPT3Output(
            loss=loss,
            modality_losses=modality_losses,
            family_losses=family_losses,
            predictions=predictions,
            last_hidden_state=hidden,
            hidden_states=getattr(body_out, "hidden_states", None),
        )
