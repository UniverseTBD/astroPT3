"""Special-token vocabulary and patchification.

Existing special-token ids are FROZEN: released checkpoints depend on them.
Layout: 0 <|pad|>, 1 <|bos|>, and three consecutive IDs per modality:
<|begin_m|>, <|m|> (placeholder), <|end_m|>. Built-ins own fixed blocks;
automatically allocated modalities take free blocks below 64 first.

Patchification is pinned to the verified MMU schemas:
- images:  float32 (3, 160, 160) cubes, center-cropped to 96x96 by the
  sequencer -> 144 patch-8 tokens of 64 floats per band
- spectra: float32 (7781,) flux -> pad to 7808 -> 122 patches of 64 floats
"""

from __future__ import annotations

from functools import lru_cache
import math

import einops
import numpy as np
import torch
import torch.nn.functional as F

VOCAB_SIZE = 64
PAD_ID = 0
BOS_ID = 1

# Survey-wide and retired per-band image/spectrum bases stay reserved so
# auto-allocated scalars never collide with historical frozen blocks.
_RESERVED_BASES = (2, 5, 20, 53, *range(160, 196, 3))
# name -> (source, payload band or None for display RGB)
FIXED_IMAGE_CATEGORIES = {
    "galaxies": ("galaxies_with_hats", None),
    "legacy_north_g": ("legacy_north", "des-g"),
    "legacy_north_r": ("legacy_north", "des-r"),
    "legacy_north_z": ("legacy_north", "des-z"),
    "legacy_south_g": ("legacy_south", "des-g"),
    "legacy_south_r": ("legacy_south", "des-r"),
    "legacy_south_i": ("legacy_south", "des-i"),
    "legacy_south_z": ("legacy_south", "des-z"),
    "hsc_g": ("hsc", "hsc-g"),
    "hsc_r": ("hsc", "hsc-r"),
    "hsc_i": ("hsc", "hsc-i"),
    "hsc_z": ("hsc", "hsc-z"),
    "hsc_y": ("hsc", "hsc-y"),
    "euclid_vis": ("euclid", "euclid-vis"),
    "euclid_y": ("euclid", "euclid-y"),
    "euclid_j": ("euclid", "euclid-j"),
    "euclid_h": ("euclid", "euclid-h"),
}
# Frozen shared-interface blocks for unified 4D physical-coordinate flows (#119).
# Placed above the 160-216 per-band/scalar range and inside the 256-row ladder vocab.
PHOTON_GROUPS = ("photon_2d", "photon_1d")
PHOTON_TOKEN_IDS: dict[str, tuple[int, int, int]] = {
    "photon_2d": (220, 221, 222),
    "photon_1d": (223, 224, 225),
}
PHOTON_PLACEHOLDER_TO_GROUP: dict[int, str] = {
    ids[1]: group for group, ids in PHOTON_TOKEN_IDS.items()
}
_MODALITY_ID_BLOCKS = {
    # ADR 0008 scalar modalities (one-token spans, GMM heads) and display RGB
    "Z": 8,  # begin=8, placeholder=9, end=10
    "ebv": 11,  # begin=11, placeholder=12, end=13
    "photometry": 14,  # begin=14, placeholder=15, end=16
    "galaxies": 23,  # begin=23, placeholder=24, end=25
    # Calibrated 2D bands and 1D spectra share the frozen photon delimiter blocks.
    "spectra": PHOTON_TOKEN_IDS["photon_1d"][0],
    "sdss_spectra": PHOTON_TOKEN_IDS["photon_1d"][0],
    **{
        name: PHOTON_TOKEN_IDS["photon_2d"][0]
        for name, (_, band) in FIXED_IMAGE_CATEGORIES.items()
        if band is not None
    },
}


def photon_group(modality) -> str | None:
    """Return the shared 4D photon interface name for a modality, or None if standalone."""
    if isinstance(modality, dict):
        family = modality.get("family")
        image_format = modality.get("image_format", "physical")
    else:
        family = modality.family
        image_format = modality.image_format
    if family == "image" and image_format == "physical":
        return "photon_2d"
    if family == "spectrum":
        return "photon_1d"
    return None


def assign_modality_token_ids(modalities: list[dict]) -> list[dict]:
    """Return config dicts with stable three-id blocks.

    Calibrated 2D image bands and 1D spectra share the frozen ``PHOTON_TOKEN_IDS``
    blocks; standalone modalities own non-overlapping blocks, with built-ins and
    retired bases reserved regardless of which modalities are enabled.
    """
    if not modalities:
        raise ValueError("at least one modality is required")
    names = [str(modality.get("name")) for modality in modalities]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate modality names: {names}")

    used = {PAD_ID, BOS_ID}
    used.update(
        token_id
        for base in (
            *_RESERVED_BASES,
            *_MODALITY_ID_BLOCKS.values(),
            *(ids[0] for ids in PHOTON_TOKEN_IDS.values()),
        )
        for token_id in range(base, base + 3)
    )
    out = []
    next_reserved, next_appended = 17, VOCAB_SIZE
    for raw in modalities:
        modality = dict(raw)
        name = str(modality["name"])
        raw_ids = modality.get("token_ids")
        if (group := photon_group(modality)) is not None:
            expected = PHOTON_TOKEN_IDS[group]
            if raw_ids is not None:
                try:
                    parsed = tuple(int(token_id) for token_id in raw_ids)
                except (TypeError, ValueError) as error:
                    raise ValueError(f"modality {name!r} has invalid token_ids") from error
                if parsed != expected:
                    raise ValueError(f"modality {name!r} must use {group} token_ids {expected}")
            modality["token_ids"] = list(expected)
            out.append(modality)
            continue
        if raw_ids is None and name in _MODALITY_ID_BLOCKS:
            base = _MODALITY_ID_BLOCKS[name]
            token_ids = (base, base + 1, base + 2)
        elif raw_ids is None:
            while next_reserved <= 59 and any(
                token_id in used for token_id in range(next_reserved, next_reserved + 3)
            ):
                next_reserved += 3
            if next_reserved <= 59:
                base = next_reserved
                next_reserved += 3
            else:
                while any(
                    token_id in used
                    for token_id in range(next_appended, next_appended + 3)
                ):
                    next_appended += 3
                base = next_appended
                next_appended += 3
            token_ids = (base, base + 1, base + 2)
        else:
            try:
                token_ids = tuple(int(token_id) for token_id in raw_ids)
            except (TypeError, ValueError) as error:
                raise ValueError(f"modality {name!r} has invalid token_ids") from error
            if len(token_ids) != 3 or token_ids != tuple(
                range(token_ids[0], token_ids[0] + 3)
            ):
                raise ValueError(
                    f"modality {name!r} token_ids must be three consecutive ids"
                )
        if name in _MODALITY_ID_BLOCKS:
            if token_ids != modality_token_ids(name):
                raise ValueError(f"modality {name!r} must use token_ids {modality_token_ids(name)}")
        elif overlap := used.intersection(token_ids):
            raise ValueError(
                f"modality {name!r} token_ids collide at "
                f"{sorted(overlap)}"
            )
        used.update(token_ids)
        modality["token_ids"] = list(token_ids)
        out.append(modality)
    return out


def required_vocab_size(modalities: list[dict]) -> int:
    """Embedding rows required by an explicitly tokenized modality config."""
    return max(
        VOCAB_SIZE, 1 + max(max(modality["token_ids"]) for modality in modalities)
    )


def modality_token_ids(name: str) -> tuple[int, int, int]:
    """Return the frozen block for a built-in modality."""
    base = _MODALITY_ID_BLOCKS[name]
    return base, base + 1, base + 2


def special_token_map(modalities: list[dict] | None = None) -> dict[str, int]:
    """Human-readable token map for built-in or config-carried modalities."""
    tokens = {"<|pad|>": PAD_ID, "<|bos|>": BOS_ID}
    if modalities is None:
        blocks = {
            **PHOTON_TOKEN_IDS,
            **{
                name: (base, base + 1, base + 2)
                for name, base in _MODALITY_ID_BLOCKS.items()
                if (base, base + 1, base + 2) not in PHOTON_TOKEN_IDS.values()
            },
        }
    else:
        blocks = {}
        for modality in modalities:
            if (group := photon_group(modality)) is not None:
                blocks[group] = PHOTON_TOKEN_IDS[group]
            else:
                blocks[str(modality["name"])] = tuple(modality["token_ids"])
    for name, (begin, placeholder, end) in blocks.items():
        tokens[f"<|begin_{name}|>"] = begin
        tokens[f"<|{name}|>"] = placeholder
        tokens[f"<|end_{name}|>"] = end
    return tokens


def patchify_image(flux: torch.Tensor, patch_size: int) -> torch.Tensor:
    """(c, h, w) image cube -> (n_patches, patch_size*patch_size*c) tokens."""
    c, h, w = flux.shape
    if h % patch_size or w % patch_size:
        raise ValueError(
            f"image size {(h, w)} not divisible by patch size {patch_size}"
        )
    return einops.rearrange(
        flux, "c (h p1) (w p2) -> (h w) (p1 p2 c)", p1=patch_size, p2=patch_size
    )


def unpatchify_image(
    patches: torch.Tensor, patch_size: int, channels: int, side: int
) -> torch.Tensor:
    """Inverse of :func:`patchify_image`."""
    n_side = side // patch_size
    return einops.rearrange(
        patches,
        "(h w) (p1 p2 c) -> c (h p1) (w p2)",
        h=n_side,
        w=n_side,
        p1=patch_size,
        p2=patch_size,
        c=channels,
    )


def patchify_spectrum(
    flux: torch.Tensor, lam: torch.Tensor, patch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-D spectrum -> (n_patches, patch_size) tokens + per-patch mean wavelength.

    Flux is zero-padded up to a multiple of patch_size (as in astroPT); the
    per-patch position is the mean of the *unpadded* wavelengths in the patch
    (padded bins would drag the last patch's position toward zero).
    """
    (w,) = flux.shape
    pad_w = (patch_size - w % patch_size) % patch_size
    padded_flux = F.pad(flux, (0, pad_w))
    padded_lam = F.pad(lam, (0, pad_w))
    patches = einops.rearrange(padded_flux, "(n p) -> n p", p=patch_size)
    lam_patches = einops.rearrange(padded_lam, "(n p) -> n p", p=patch_size)
    counts = einops.rearrange(
        F.pad(torch.ones_like(lam), (0, pad_w)), "(n p) -> n p", p=patch_size
    ).sum(dim=1)
    lam_mean = lam_patches.sum(dim=1) / counts.clamp(min=1)
    return patches, lam_mean


def unpatchify_spectrum(patches: torch.Tensor, length: int) -> torch.Tensor:
    """Inverse of :func:`patchify_spectrum` (drops the zero padding)."""
    return einops.rearrange(patches, "n p -> (n p)")[:length]


def spiral_index(n: int) -> np.ndarray:
    """Spiral index array of side length n (astroPT local_datasets._spiral)."""
    a = np.arange(n * n)
    b = a.reshape((n, n))
    indices = []
    for _ in range(n, 0, -2):
        indices.extend(b[0, :])
        indices.extend(b[1:, -1])
        indices.extend(b[-1, :-1][::-1])
        indices.extend(b[1:-1, 0][::-1])
        b = b[1:-1, 1:-1]
    a[indices] = a.copy()
    a = abs(a - n * n + 1)
    return a.reshape((n, n))


@lru_cache(maxsize=32)
def _spiral_indices(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached ``(scatter_idx, gather_idx)`` for ``spiralise`` / ``antispiralise``."""
    order = spiral_index(n).reshape(-1)
    scatter = torch.from_numpy(order.copy())
    gather = torch.empty_like(scatter)
    gather[scatter] = torch.arange(n * n, dtype=scatter.dtype)
    return scatter, gather


def spiralise(patches: torch.Tensor) -> torch.Tensor:
    """Reorder raster-order ViT patches into spiral order (astroPT Fig. 8)."""
    n = math.isqrt(len(patches))
    assert n * n == len(patches), "spiralise needs a square-rootable patch count"
    _, gather = _spiral_indices(n)
    return patches[gather.to(patches.device)]


def antispiralise(patches: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`spiralise`."""
    n = math.isqrt(len(patches))
    assert n * n == len(patches), "antispiralise needs a square-rootable patch count"
    scatter, _ = _spiral_indices(n)
    return patches[scatter.to(patches.device)]
