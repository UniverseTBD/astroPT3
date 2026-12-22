"""Modality registry and the modules that move data in and out of embedding space.

Calibrated 2D image bands and 1D spectra share ``FourSpaceEmbedder``,
``Encoder``, ``JetFormerFlow``, and ``GMMHead`` under ``photon_2d`` and
``photon_1d``. Display RGB keeps its own flow, ``Encoder``, ``nn.Embedding``
position table, and ``GMMHead``; ADR 0008 scalars bypass flows and use their
unique special-token embedding directly with a ``GMMHead`` or ``CategoricalHead``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .tokenization import (
    FIXED_IMAGE_CATEGORIES,
    PAD_ID,
    PHOTON_GROUPS,
    PHOTON_PLACEHOLDER_TO_GROUP,
    photon_group,
)

BOX_DIM = 8
_FOURIER_SCALES = (0.25 * math.pi, 0.5 * math.pi, 1.0 * math.pi, 2.0 * math.pi)
FOURIER_DIM = BOX_DIM * (1 + 2 * len(_FOURIER_SCALES))


def left_shift_mask(mask: torch.Tensor) -> torch.Tensor:
    """Positions whose NEXT token is a masked-True position (``starts-1`` alignment)."""
    shifted = torch.zeros_like(mask)
    shifted[:, :-1] = mask[:, 1:]
    return shifted


def packed_cu_seqlens(
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    pad_token_id: int | None = PAD_ID,
) -> torch.Tensor:
    """Segment boundaries for packed objects, collapsing contiguous pad runs per row."""
    flat_pos = position_ids.reshape(-1)
    starts = flat_pos == 0
    if pad_token_id is not None:
        is_pad = input_ids.reshape(-1) == pad_token_id
        prev_pad = torch.zeros_like(is_pad)
        prev_pad[1:] = is_pad[:-1]
        if position_ids.ndim == 2 and position_ids.shape[1] > 0:
            prev_pad[:: position_ids.shape[1]] = False  # cap pad segments at seq_len (FA2 max_seqlen)
        starts = starts & ~(is_pad & prev_pad)
    start_indices = torch.where(starts)[0].to(torch.int32)
    return torch.cat(
        [start_indices, torch.tensor([flat_pos.numel()], dtype=torch.int32, device=start_indices.device)]
    )


def make_4d_boxes(
    x: torch.Tensor,
    y: torch.Tensor,
    dx: torch.Tensor,
    dy: torch.Tensor,
    lam: torch.Tensor,
    dlam: torch.Tensor,
    psf_fwhm: torch.Tensor,
    noise_sigma: torch.Tensor,
) -> torch.Tensor:
    """Pack physical patch coordinates into O(1) float32 ``[N, 8]`` 4D boxes.

    Layout: ``[arcsinh(x"), arcsinh(y"), ln(dx"), ln(dy"), ln(lam/5000A),
    ln(dlam/lam), ln(psf_fwhm"), ln(noise_sigma)]``.
    """
    x, y, dx, dy, lam, dlam, psf_fwhm, noise_sigma = torch.broadcast_tensors(
        *(torch.as_tensor(v, dtype=torch.float32) for v in (x, y, dx, dy, lam, dlam, psf_fwhm, noise_sigma))
    )
    for name, tensor in (
        ("dx", dx), ("dy", dy), ("lam", lam), ("dlam", dlam),
        ("psf_fwhm", psf_fwhm), ("noise_sigma", noise_sigma),
    ):
        if not bool((tensor > 0).all()):
            raise ValueError(f"4D box coordinate {name!r} must be strictly positive")
    boxes = torch.stack(
        (
            torch.arcsinh(x),
            torch.arcsinh(y),
            torch.log(dx),
            torch.log(dy),
            torch.log(lam / 5000.0),
            torch.log(dlam / lam),
            torch.log(psf_fwhm),
            torch.log(noise_sigma),
        ),
        dim=-1,
    )
    if not bool(torch.isfinite(boxes).all()):
        raise ValueError("4D box coordinates must be finite")
    return boxes


class FourSpaceEmbedder(nn.Module):
    """Shared 4D physical-box embedder for observation, next-token query, and flow conditioning.

    Uses fixed smooth multi-scale sinusoidal features (regularized bandwidth avoids
    lookup-table memorization on sparse filter wavelengths) followed by plain
    ``nn.Linear`` layers so Nanotron's init/TP replication and HF<->Nanotron
    weight conversion work without custom parameter hooks.
    """

    def __init__(self, hidden_size: int, flow_hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(FOURIER_DIM, hidden_size)
        self.obs_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.query_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.flow_proj = nn.Linear(hidden_size, flow_hidden, bias=False)

    def _featurize(self, boxes: torch.Tensor) -> torch.Tensor:
        if boxes.ndim < 1 or boxes.shape[-1] != BOX_DIM:
            raise ValueError(f"expected boxes[..., {BOX_DIM}], got {tuple(boxes.shape)}")
        x = boxes.float()
        parts = [x]
        for scale in _FOURIER_SCALES:
            scaled = x * scale
            parts.append(torch.sin(scaled))
            parts.append(torch.cos(scaled))
        feats = torch.cat(parts, dim=-1)
        return F.silu(self.fc1(feats.to(self.fc1.weight.dtype)))

    def forward(
        self, boxes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base = self._featurize(boxes)
        return self.obs_proj(base), self.query_proj(base), self.flow_proj(base)

    def encode_flow(self, boxes: torch.Tensor) -> torch.Tensor:
        return self.flow_proj(self._featurize(boxes))

    def encode_obs_query(
        self, boxes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base = self._featurize(boxes)
        return self.obs_proj(base), self.query_proj(base)

    def encode_query(self, boxes: torch.Tensor) -> torch.Tensor:
        return self.query_proj(self._featurize(boxes))


@dataclass
class ModalityConfig:
    """Configuration for a single modality."""

    name: str
    input_size: int
    patch_size: int
    max_positions: int = 1024
    family: str | None = None
    source: str | None = None
    record_keys: tuple[str, ...] = ()
    token_ids: tuple[int, int, int] | None = None
    band: str | None = None
    image_format: str = "physical"
    image_crop: int = 96
    image_resize: int = 0
    categories: int = 0
    pre_flow_noise_max: float = 0.0

    def __post_init__(self):
        if self.family not in {"image", "spectrum", "scalar"}:
            raise ValueError(
                f"modality {self.name!r} has invalid family {self.family!r}"
            )
        sigma = self.pre_flow_noise_max
        if type(sigma) not in (int, float) or not math.isfinite(sigma) or sigma < 0:
            raise ValueError(f"modality {self.name!r} pre_flow_noise_max must be finite and nonnegative")
        if sigma and self.scalar:
            raise ValueError(f"modality {self.name!r} pre_flow_noise_max is only for patch modalities")
        if type(self.input_size) is not int or self.input_size < 1:
            raise ValueError(f"modality {self.name!r} input_size must be a positive integer")
        if self.family != "scalar":
            self._validate_patch_modality()
        if type(self.image_crop) is not int or self.image_crop < 0:
            raise ValueError(f"modality {self.name!r} image_crop must be a nonnegative integer")
        if type(self.image_resize) is not int or self.image_resize < 0:
            raise ValueError(f"modality {self.name!r} image_resize must be a nonnegative integer")
        if self.family == "image":
            self._validate_image()
        elif self.band is not None or self.image_format != "physical" or self.image_resize:
            raise ValueError(
                f"modality {self.name!r} may only declare band, image_format, or image_resize for images"
            )
        if fixed := FIXED_IMAGE_CATEGORIES.get(self.name):
            source, band = fixed
            image_format = "rgb" if band is None else "physical"
            if (self.family, self.source, self.band, self.image_format) != ("image", source, band, image_format):
                raise ValueError(f"modality {self.name!r} must use source {source!r} and "
                                 f"band {band!r} ({image_format} image)")
        if not self.source:
            raise ValueError(f"modality {self.name!r} is missing source provenance")
        self.record_keys = tuple(self.record_keys)
        if not self.record_keys:
            raise ValueError(f"modality {self.name!r} has no record_keys")
        if self.categories and (
            type(self.categories) is not int or self.categories < 2 or self.family != "scalar"
            or self.input_size != self.categories or len(self.record_keys) != 1
        ):
            raise ValueError(
                f"modality {self.name!r}: a categorical needs family scalar, one record key, "
                "and input_size == categories >= 2"
            )
        raw_token_ids = self.token_ids
        if raw_token_ids is None or len(raw_token_ids) != 3:
            raise ValueError(f"modality {self.name!r} needs three token_ids")
        try:
            first, second, third = (int(token_id) for token_id in raw_token_ids)
        except (TypeError, ValueError) as error:
            raise ValueError(f"modality {self.name!r} has invalid token_ids") from error
        token_ids = (first, second, third)
        if token_ids != tuple(range(token_ids[0], token_ids[0] + 3)):
            raise ValueError(f"modality {self.name!r} token_ids must be consecutive")
        self.token_ids = token_ids

    def _validate_patch_modality(self):
        if self.input_size % 2:
            raise ValueError("jetformer flows require an even input_size for patch modalities")
        if type(self.max_positions) is not int or self.max_positions < 1:
            raise ValueError(f"modality {self.name!r} max_positions must be a positive integer")

    def _validate_image(self):
        if self.image_format == "rgb":
            if self.band is not None:
                raise ValueError(f"RGB modality {self.name!r} cannot declare a band")
        elif self.image_format != "physical":
            raise ValueError(f"image modality {self.name!r} has invalid image_format {self.image_format!r}")
        elif not isinstance(self.band, str) or not self.band.strip() or self.band.startswith("rgb-"):
            raise ValueError(f"image modality {self.name!r} must declare one calibrated band")
        if type(self.patch_size) is not int or self.patch_size < 1:
            raise ValueError(f"image modality {self.name!r} patch_size must be a positive integer")
        if self.input_size != (3 if self.image_format == "rgb" else 1) * self.patch_size**2:
            raise ValueError(f"image modality {self.name!r} input_size does not match its patch dimensions")
        if self.image_resize:
            if self.image_resize % self.patch_size:
                raise ValueError(
                    f"image modality {self.name!r} image_resize ({self.image_resize}) "
                    f"must be divisible by patch_size ({self.patch_size})"
                )
            if (self.image_resize // self.patch_size) ** 2 > self.max_positions:
                raise ValueError(
                    f"image modality {self.name!r} image_resize ({self.image_resize}) "
                    f"exceeds max_positions ({self.max_positions})"
                )
        keys = self.record_keys
        if not isinstance(keys, (list, tuple)) or len(keys) != 1 or not isinstance(keys[0], str) or not keys[0].strip():
            raise ValueError(f"image modality {self.name!r} must declare one nonempty record key")

    @property
    def scalar(self) -> bool:
        return self.family == "scalar"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "input_size": self.input_size,
            "patch_size": self.patch_size,
            "max_positions": self.max_positions,
            "family": self.family,
            "source": self.source,
            "record_keys": list(self.record_keys),
            "token_ids": list(self.token_ids or ()),
            **({"band": self.band} if self.band is not None else {}),
            **({"image_format": "rgb"} if self.image_format == "rgb" else {}),
            "image_crop": self.image_crop,
            **({"image_resize": self.image_resize} if self.image_resize else {}),
            "categories": self.categories,
            "pre_flow_noise_max": self.pre_flow_noise_max,
        }


class ModalityRegistry:
    """Central registry for model modalities.

    ``names()`` returns modalities sorted alphabetically before span shuffling.
    """

    def __init__(self, modalities):
        mods = [
            m if isinstance(m, ModalityConfig) else ModalityConfig(**m)
            for m in modalities
        ]
        self.modalities = {m.name: m for m in mods}

    def get_config(self, name: str) -> ModalityConfig:
        return self.modalities[name]

    def names(self) -> list[str]:
        return sorted(self.modalities.keys())

    def to_list(self) -> list[dict]:
        return [self.modalities[n].to_dict() for n in self.names()]


class Encoder(nn.Module):
    """Data space -> embedding space: a single linear projection."""

    def __init__(self, hidden_size: int, in_size: int, bias: bool = False):
        super().__init__()
        self.c_fc = nn.Linear(in_size, hidden_size, bias=bias)

    def forward(self, x):
        return self.c_fc(x)


def unpack_gmm_params(pred: torch.Tensor, k: int, d: int):
    """[n, K*(1+2D)] raw projection -> ``(logits_pi, mu, log_sigma)``."""
    out = pred.view(*pred.shape[:-1], k, 1 + 2 * d)
    logits_pi = out[..., 0]
    mu = out[..., 1 : 1 + d]
    log_sigma = out[..., 1 + d :].clamp(-7.0, 2.0)
    return logits_pi, mu, log_sigma


class GMMHead(nn.Module):
    """Embedding space -> diagonal Gaussian-mixture parameters per token."""

    def __init__(
        self, hidden_size: int, out_size: int, k: int, bias: bool = False, unpack: bool = True
    ):
        super().__init__()
        self.k = k
        self.d = out_size
        self.unpack = unpack
        self.proj = nn.Linear(hidden_size, k * (1 + 2 * out_size), bias=bias)

    def forward(self, h):
        raw = self.proj(h)
        return unpack_gmm_params(raw, self.k, self.d) if self.unpack else raw


class CategoricalHead(nn.Module):
    """Embedding space -> class logits for a categorical scalar."""

    def __init__(self, hidden_size: int, categories: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, categories, bias=False)

    def forward(self, h):
        return self.proj(h)


def gmm_nll(y, logits_pi, mu, log_sigma):
    """Per-token negative log-likelihood of y under the predicted GMM.

    y: (..., D); logits_pi: (..., K); mu/log_sigma: (..., K, D) -> (...,).
    """
    diff = y.unsqueeze(-2) - mu
    logp = (
        -0.5 * (diff.pow(2) * torch.exp(-2 * log_sigma)).sum(dim=-1)
        - log_sigma.sum(dim=-1)
        - 0.5 * mu.size(-1) * math.log(2 * math.pi)
    )
    return -torch.logsumexp(F.log_softmax(logits_pi, dim=-1) + logp, dim=-1)


FAMILY_WEIGHTS = {"image": 1.0, "spectrum": 1.0, "scalar": 0.1}


@dataclass
class ModalityPlan:
    """Normalized modality partition shared by HF, Nanotron, and weight conversion."""

    names: list[str]
    groups: dict[str, str | None]
    group_members: dict[str, list[str]]
    standalone_names: list[str]
    families: dict[str, str]
    input_sizes: dict[str, int]
    scalar_names: set[str]
    categorical_names: set[str]
    pre_flow_noise_max: dict[str, float]
    module_specs: list[tuple[str, dict, bool]]


def modality_plan(modalities: list[dict] | tuple[dict, ...] | None) -> ModalityPlan:
    """Partition config modalities into shared 4D photon groups and standalone specs."""
    by_name = {m["name"]: m for m in (modalities or ())}
    names = sorted(by_name)
    groups = {n: photon_group(by_name[n]) for n in names}
    group_members = {g: m for g in PHOTON_GROUPS if (m := [n for n in names if groups[n] == g])}
    standalone = [n for n in names if groups[n] is None]
    families = {n: by_name[n]["family"] for n in names}
    scalars = {n for n, fam in families.items() if fam == "scalar"}
    specs = [
        *((g, by_name[m[0]], True) for g, m in group_members.items()),
        *((n, by_name[n], False) for n in standalone),
    ]
    return ModalityPlan(
        names,
        groups,
        group_members,
        standalone,
        families,
        {n: by_name[n]["input_size"] for n in names},
        scalars,
        {n for n in scalars if by_name[n].get("categories", 0)},
        {n: by_name[n].get("pre_flow_noise_max", 0.0) for n in names if n not in scalars},
        specs,
    )


def noise_sigmas(frac: float, noise_max: float, noise_min: float, training: bool) -> tuple[float, float]:
    """Return ``(pre_flow_scale, latent_sigma)`` for the current curriculum position."""
    if not training:
        return 0.0, 0.0
    from .flows import pre_flow_noise_scale

    return pre_flow_noise_scale(frac), noise_max + (noise_min - noise_max) * frac


def resolve_module_key(
    name: str,
    modality_groups: dict[str, str | None],
    flows: nn.ModuleDict,
    input_ids: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
) -> str:
    """Resolve a configured modality (or zero-shot held-out photon span) to its module key."""
    if name in modality_groups:
        return modality_groups[name] or name
    if input_ids is not None and mask is not None and mask.any():
        if (group := PHOTON_PLACEHOLDER_TO_GROUP.get(int(input_ids[mask][0].item()))) in flows:
            return group
    raise KeyError(name)


def build_modality_inputs(
    config, *, checkpoint_couplings: bool = True
) -> tuple[FourSpaceEmbedder | None, nn.ModuleDict, nn.ModuleDict, nn.ModuleDict]:
    """Build ``(box_embedder, encoders, flows, pos_embeds)`` for HF, Nanotron, or meta conversion."""
    from .flows import JetFormerFlow

    plan = modality_plan(config.modalities)
    box_embedder = (
        FourSpaceEmbedder(config.hidden_size, config.jetformer_flow_hidden)
        if plan.group_members
        else None
    )
    encoders, flows, pos_embeds = nn.ModuleDict(), nn.ModuleDict(), nn.ModuleDict()
    for key, mod, is_photon in plan.module_specs:
        encoders[key] = Encoder(config.hidden_size, mod["input_size"])
        if mod["family"] == "scalar":
            continue
        max_pos = mod.get("max_positions", 1024)
        flows[key] = JetFormerFlow(
            mod["input_size"],
            steps=config.jetformer_flow_steps,
            hidden_dim=config.jetformer_flow_hidden,
            depth=config.jetformer_flow_depth,
            num_heads=config.jetformer_flow_heads,
            pos_type="continuous" if is_photon else "index",
            max_positions=max_pos,
            pos_input_size=config.jetformer_flow_hidden if is_photon else 1,
            checkpoint_couplings=checkpoint_couplings,
        )
        if not is_photon:
            pos_embeds[key] = nn.Embedding(max_pos, config.hidden_size)
    return box_embedder, encoders, flows, pos_embeds


def build_modality_decoders(config, *, unpack: bool = True) -> nn.ModuleDict:
    """Build shared photon + standalone regression/categorical heads."""
    return nn.ModuleDict(
        {
            key: (
                CategoricalHead(config.hidden_size, cats)
                if (cats := mod.get("categories", 0))
                else GMMHead(
                    config.hidden_size,
                    mod["input_size"],
                    config.scalar_gmm_k if mod["family"] == "scalar" else config.jetformer_gmm_k,
                    unpack=unpack,
                )
            )
            for key, mod, _ in modality_plan(config.modalities).module_specs
        }
    )


def embed_modalities(
    owner,
    embeds: torch.Tensor,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor | None,
    modality_values: dict[str, torch.Tensor],
    modality_masks: dict[str, torch.Tensor] | None,
    modality_positions: dict[str, torch.Tensor],
    *,
    modality_indices: dict[str, torch.Tensor] | None = None,
    pre_flow_scale: float = 0.0,
    latent_sigma: float = 0.0,
    add_noise=None,
    values_are_latents: bool = False,
    keep_empty_in_graph: bool = False,
    check_col0: bool = False,
    next_query_box: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Flow patch values, encode 4D boxes / standalone positions, and scatter-add onto ``embeds``."""
    if modality_indices is None and modality_masks is None:
        raise ValueError("embed_modalities requires modality_indices or modality_masks")
    if modality_indices is not None:
        modality_masks = None
    plan: ModalityPlan = owner.modality_plan
    box_embedder, encoders, flows, pos_embeds = owner.box_embedder, owner.encoders, owner.flows, owner.pos_embeds
    if add_noise is None:
        add_noise = lambda v, s: v + s * torch.randn_like(v) if s > 0 and v.numel() else v  # noqa: E731

    dtype = embeds.dtype
    flat_embeds = embeds.reshape(-1, embeds.shape[-1])
    flow_targets: dict[str, torch.Tensor] = {}
    flow_logdets: dict[str, torch.Tensor] = {}
    doc_ids = (position_ids.reshape(-1) == 0).cumsum(0) if not values_are_latents and position_ids is not None else None
    derived_indices: dict[str, torch.Tensor] = {}

    def index_for(name: str) -> torch.Tensor:
        if modality_indices is not None:
            return modality_indices[name]
        if name not in derived_indices:
            assert modality_masks is not None
            derived_indices[name] = modality_masks[name].reshape(-1).nonzero(as_tuple=True)[0]
        return derived_indices[name]

    def span_object_ids(name: str) -> torch.Tensor:
        expected_shape = modality_masks[name].shape if modality_masks is not None else input_ids.shape
        if doc_ids is None or position_ids is None or position_ids.shape != expected_shape:
            raise ValueError("JetFormer flows require packed position_ids matching the modality mask")
        return doc_ids.index_select(0, index_for(name))

    # Include zero-shot held-out photon spans so they flow and embed identically to configured bands.
    extra_by_group: dict[str, list[str]] = {}
    if modality_masks is not None:
        for name, mask in modality_masks.items():
            if name not in plan.groups and name in modality_values and modality_values[name].shape[0] > 0:
                extra_by_group.setdefault(resolve_module_key(name, plan.groups, flows, input_ids, mask), []).append(name)

    obs_indices: list[torch.Tensor] = []
    obs_vals: list[torch.Tensor] = []
    qry_indices: list[torch.Tensor] = []
    qry_vals: list[torch.Tensor] = []

    for group, members in plan.group_members.items():
        active = [n for n in members if n in modality_values and modality_values[n].shape[0] > 0] + extra_by_group.get(group, [])
        if keep_empty_in_graph:
            for name in members:
                if modality_values[name].shape[0] == 0:
                    flow_targets[name] = modality_values[name]
                    flow_logdets[name] = modality_values[name].new_empty((0,))
        if not active:
            if not keep_empty_in_graph:
                continue
            active = [members[0]]
        assert box_embedder is not None
        lengths = [modality_values[n].shape[0] for n in active]
        has_tokens = lengths[0] > 0
        group_idx = torch.cat([index_for(n) for n in active], dim=0)
        if has_tokens and check_col0:
            col0 = (
                torch.stack([modality_masks[n][:, 0] for n in active]).any()
                if modality_masks is not None
                else (group_idx % input_ids.shape[1] == 0).any()
            )
            if col0:
                raise ValueError(
                    f"photon group '{group}' token at sequence position 0 has no "
                    "preceding token to query it from (missing <|bos|>?)"
                )
        boxes_g = torch.cat([modality_positions[n] for n in active], dim=0)
        vals_g = torch.cat(
            [
                modality_values[n] if values_are_latents
                else add_noise(modality_values[n], plan.pre_flow_noise_max.get(n, 0.0) * pre_flow_scale)
                for n in active
            ],
            dim=0,
        )
        if values_are_latents:
            obs_g, query_g = box_embedder.encode_obs_query(boxes_g)
            embed_z_g = vals_g
        else:
            obs_g, query_g, flow_cond_g = box_embedder(boxes_g)
            if has_tokens:
                ids_list, offset = [], None
                for name in active:
                    span_ids = span_object_ids(name)
                    span_ids = span_ids if offset is None else span_ids + offset
                    ids_list.append(span_ids)
                    offset = span_ids[-1] + 1
                ids_g = torch.cat(ids_list, dim=0)
            else:
                ids_g = vals_g.new_empty((0,), dtype=torch.long)
            # Keep observations/latents fp32 through the flow and loss; cast only the embedded copy.
            z_g, logdet_g = flows[group](vals_g, flow_cond_g, ids_g)
            embed_z_g = add_noise(z_g, latent_sigma)
            for name, z_m, ld_m in zip(active, z_g.split(lengths), logdet_g.split(lengths), strict=True):
                flow_targets[name], flow_logdets[name] = z_m, ld_m
        enc_g = encoders[group](embed_z_g.to(dtype)) + obs_g.to(dtype)
        obs_indices.append(group_idx)
        obs_vals.append(enc_g.to(dtype))
        qry_indices.append(group_idx - 1)
        qry_vals.append(query_g.to(dtype))

    for name in plan.standalone_names:
        if not keep_empty_in_graph and (name not in modality_values or modality_values[name].shape[0] == 0):
            continue
        values = modality_values[name]
        if name not in plan.scalar_names and not values_are_latents:
            values = add_noise(values, plan.pre_flow_noise_max.get(name, 0.0) * pre_flow_scale)
            ids = span_object_ids(name) if values.shape[0] else values.new_empty((0,), dtype=torch.long)
            z, logdet = flows[name](values, modality_positions[name], ids)
            flow_targets[name], flow_logdets[name] = z, logdet
            values = add_noise(z, latent_sigma)
        content = encoders[name](values.to(dtype))
        if name in pos_embeds:
            content = content + pos_embeds[name](modality_positions[name]).to(dtype)
        obs_indices.append(index_for(name))
        obs_vals.append(content.to(dtype))

    # Separate obs and query scatters: each set has unique flat indices (deterministic, no atomic races).
    if obs_vals or qry_vals:
        delta = torch.zeros_like(flat_embeds)
        if obs_vals:
            delta = delta.index_add(0, torch.cat(obs_indices, dim=0), torch.cat(obs_vals, dim=0))
        if qry_vals:
            delta = delta.index_add(0, torch.cat(qry_indices, dim=0), torch.cat(qry_vals, dim=0))
        out = (flat_embeds + delta).view_as(embeds)
    else:
        out = flat_embeds.view_as(embeds)
    if next_query_box is not None:
        assert box_embedder is not None
        q = box_embedder.encode_query(next_query_box).to(dtype)
        out = torch.cat((out[:, :-1], (out[:, -1] + q).unsqueeze(1)), dim=1)
    return out, flow_targets, flow_logdets


def compute_modality_losses(
    plan: ModalityPlan,
    preds: dict[str, torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    targets: dict[str, torch.Tensor],
    logdets: dict[str, torch.Tensor],
    *,
    gmm_k: int = 0,
    scalar_gmm_k: int = 0,
    families: dict[str, str] | None = None,
    return_predictions: bool = False,
    keep_empty_in_graph: bool = False,
    zero_template: torch.Tensor | None = None,
) -> dict:
    """Per-modality token losses and family-balanced total shared by HF and Nanotron."""
    family_map = plan.families if families is None else families
    graph_zero, sums, counts = None, [], []
    modality_losses, predictions, family_sums, family_losses = {}, {}, {}, {}
    family_counts = dict.fromkeys(FAMILY_WEIGHTS, 0)

    for name, pred in preds.items():
        count = pred[0].shape[0] if isinstance(pred, tuple) else pred.shape[0]
        counts.append(count)
        if not count:
            if keep_empty_in_graph:
                assert isinstance(pred, torch.Tensor)
                mod_loss = pred.sum().float()
                graph_zero = mod_loss if graph_zero is None else graph_zero + mod_loss
                sums.append(mod_loss.detach())
            continue
        is_scalar = name in plan.scalar_names
        if name in plan.categorical_names:
            assert isinstance(pred, torch.Tensor)
            logits = pred.float()
            token_loss = F.cross_entropy(logits, targets[name].argmax(dim=-1), reduction="none")
            if return_predictions:
                predictions[name] = torch.softmax(logits, dim=-1)
        else:
            if isinstance(pred, tuple):
                logits_pi, mu, log_sigma = (t.float() for t in pred)
            else:
                k = scalar_gmm_k if is_scalar else gmm_k
                logits_pi, mu, log_sigma = unpack_gmm_params(pred.float(), k, plan.input_sizes[name])
            token_loss = gmm_nll(targets[name].float(), logits_pi, mu, log_sigma)
            if not is_scalar:
                token_loss = token_loss - logdets[name].float()
            if return_predictions:
                predictions[name] = (torch.softmax(logits_pi, dim=-1).unsqueeze(-1) * mu).sum(dim=-2)

        token_sum = token_loss.sum()
        sums.append(token_sum.detach())
        modality_losses[name] = token_loss.mean()
        family = family_map[name]
        pooled = token_sum if family == "scalar" else token_sum / plan.input_sizes.get(name, targets[name].shape[-1])
        family_sums[family] = pooled if family not in family_sums else family_sums[family] + pooled
        family_counts[family] += count

    total, weight_sum = graph_zero, 0.0
    for family, weight in FAMILY_WEIGHTS.items():
        if family in family_sums:
            family_losses[family] = family_sums[family] / family_counts[family]
            weighted = weight * family_losses[family]
            total = weighted if total is None else total + weighted
            weight_sum += weight
    if total is None:
        if zero_template is None:
            raise ValueError("AstroPT3 loss received no modality predictions")
        total = zero_template.new_zeros(())
    return {
        "loss": total / weight_sum if weight_sum else total,
        "modality_losses": modality_losses,
        "family_losses": family_losses,
        "predictions": predictions,
        "sums": sums,
        "counts": counts,
        "family_sums": family_sums,
        "family_counts": family_counts,
    }
