"""High-level inference pipeline and record I/O for AstroPTv3.

Exposes the six core ML primitives over a uniform ``(given, targets)`` span
contract, keeping survey preprocessing and inversion of the learned flow inside
the boundary:

- ``inspect``  checkpoint capability manifest (no weights needed)
- ``nll``      normalized-token NLL (total, per-modality, per-token, optional grad)
- ``predict``  zero-shot scalar GMM/categorical readout or full-span teacher-forced
               reconstruction (optional grad)
- ``generate`` autoregressive ancestral sampling into physical units
- ``embed``    hidden-state extraction (scalar-free by default) & query states
- ``encode`` / ``decode`` invertible mapping between preprocessed tokens and JetFormerFlow latents
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from .configuration_astropt3 import AstroPT3Config
from .data.band_registry import RGB_CHANNELS, physical_inverse, validate_physical_bands
from .data.nanotron_loader import (
    _stack_nested,
    decode_rgb_bytes,
    legacy_south_flux,
    trim_sdss_padding,
    validate_hsc_calibration,
)
from .data.packing import ObjectSeq, ObjectSequencer, PackedCollator, has_modality
from .data.scalar_registry import (
    _ZERO_WARNING_FLAGS,
    QUALITY_GATES,
    VALID_RANGES,
    constrain_scalar_sample,
    scalar_inverse,
)
from .data.spectral import (
    DESI_LAMBDA_GRID,
    _check_grid,
    spectral_inverse,
)
from .eval.samples import save_image_png, save_spectra_png
from .flows import flow_object_ids
from .generation import generate, sample_gmm
from .modalities import ModalityConfig, gmm_nll
from .modeling_astropt3 import AstroPT3Model, left_shift_mask
from .tokenization import (
    BOS_ID,
    antispiralise,
    denormalize_wavelength,
    normalize_wavelength,
    patchify_spectrum,
    unpatchify_image,
    unpatchify_spectrum,
)

# Default SDSS log10 wavelength grid (3800-9200 A, 1e-4 dex step) used only when
# generating an SDSS spectrum without a template wavelength grid on the record.
_SDSS_DEFAULT_LOG_MIN = 3.58
_SDSS_DEFAULT_LOG_STEP = 1e-4
_SDSS_DEFAULT_BINS = 3840
_SDSS_DEFAULT_LAMBDA_GRID = torch.pow(
    10.0,
    _SDSS_DEFAULT_LOG_MIN
    + _SDSS_DEFAULT_LOG_STEP * torch.arange(_SDSS_DEFAULT_BINS, dtype=torch.float64),
).to(torch.float32)


# ---------------------------------------------------------------------------
# Checkpoint introspection
# ---------------------------------------------------------------------------


def inspect_checkpoint(checkpoint_or_config: str | Path | AstroPT3Config) -> dict[str, Any]:
    """Return a JSON-serializable capability manifest without loading weights."""
    if isinstance(checkpoint_or_config, AstroPT3Config):
        config = checkpoint_or_config
    else:
        from transformers import AutoConfig

        import astropt3  # noqa: F401  -- registers Auto classes

        loaded = AutoConfig.from_pretrained(checkpoint_or_config)
        if not isinstance(loaded, AstroPT3Config):
            raise TypeError(f"expected AstroPT3Config, got {type(loaded).__name__}")
        config = loaded

    registry = config.modality_registry()
    modalities_info = []
    families: dict[str, list[str]] = {"image": [], "spectrum": [], "scalar": []}
    for name in registry.names():
        mod = registry.get_config(name)
        assert mod.family is not None
        families[mod.family].append(name)
        entry: dict[str, Any] = {
            "name": mod.name,
            "family": mod.family,
            "source": mod.source,
            "record_keys": list(mod.record_keys),
            "input_size": mod.input_size,
            "patch_size": mod.patch_size,
            "pos_type": mod.pos_type,
            "max_positions": mod.max_positions,
            "token_ids": list(mod.token_ids or ()),
        }
        if mod.family == "image":
            entry["image_format"] = mod.image_format
            entry["band"] = mod.band
            entry["image_crop"] = mod.image_crop
            entry["image_resize"] = mod.image_resize
        elif mod.family == "scalar":
            is_cat = bool(mod.categories)
            entry["kind"] = "categorical" if is_cat else "continuous"
            if is_cat:
                entry["categories"] = mod.categories
            if name in VALID_RANGES:
                low, high = VALID_RANGES[name]
                entry["valid_range"] = [
                    None if math.isinf(low) else low,
                    None if math.isinf(high) else high,
                ]
            if name in QUALITY_GATES:
                entry["quality_gates"] = dict(QUALITY_GATES[name])
        modalities_info.append(entry)

    return {
        "model_type": config.model_type,
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "max_position_embeddings": config.max_position_embeddings,
        "vocab_size": config.vocab_size,
        "spiral": config.spiral,
        "image_norm_divisor": config.image_norm_divisor,
        "spectra_norm_divisor": config.spectra_norm_divisor,
        "jetformer_gmm_k": config.jetformer_gmm_k,
        "scalar_gmm_k": config.scalar_gmm_k,
        "families": families,
        "modalities": modalities_info,
    }


# ---------------------------------------------------------------------------
# Record I/O (Parquet, NPZ, JSON/JSONL, DataFrames, mappings)
# ---------------------------------------------------------------------------


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    return False


def _normalize_payload(value: Any, source: str | None, object_id: str) -> Any:
    """Normalize Arrow/nested-pandas/Parquet structs into ObjectSequencer payloads."""
    if _is_missing(value):
        return None
    if hasattr(value, "as_py"):
        value = value.as_py()
        if _is_missing(value):
            return None
    # nested-pandas / DataFrame nested cell -> columnar dict
    if hasattr(value, "to_dict") and not isinstance(value, Mapping):
        if getattr(value, "empty", False):
            return None
        try:
            value = value.to_dict(orient="list")
        except TypeError:
            value = value.to_dict()
    # list or 1-D object array of uniform dicts (nested-pandas Parquet serialization) -> columnar dict
    if isinstance(value, np.ndarray) and value.ndim == 1:
        if value.size == 0:
            return None
        if value.dtype == object and isinstance(value[0], Mapping):
            keys = value[0].keys()
            value = {k: [item.get(k) for item in value] for k in keys}
    elif isinstance(value, list):
        if not value:
            return None
        if isinstance(value[0], Mapping):
            keys = value[0].keys()
            value = {k: [item.get(k) for item in value] for k in keys}
    if not isinstance(value, Mapping):
        return value
    if not value or all(
        _is_missing(v) or (isinstance(v, list) and not v) or (isinstance(v, np.ndarray) and v.size == 0)
        for v in value.values()
    ):
        return None

    # HF / galaxies-with-hats PNG bytes struct
    if isinstance(raw_bytes := value.get("bytes"), (bytes, bytearray)) and _is_missing(value.get("flux")):
        return decode_rgb_bytes(raw_bytes, object_id, seed=0)

    out = dict(value)
    if "flux" in out and out["flux"] is not None:
        flux = out["flux"]
        if not isinstance(flux, torch.Tensor):
            out["flux"] = _stack_nested(flux).astype(np.float32, copy=False)
    if "band" in out and out["band"] is not None:
        out["band"] = [str(b) for b in out["band"]]
    if "lambda" in out and out["lambda"] is not None:
        lam = out["lambda"]
        if not isinstance(lam, torch.Tensor):
            out["lambda"] = np.asarray(lam, dtype=np.float32)
    if "mask" in out and out["mask"] is not None:
        mask = out["mask"]
        if not isinstance(mask, torch.Tensor):
            out["mask"] = np.asarray(mask, dtype=bool)
    if "fill_mask" in out:
        fm = out["fill_mask"]
        if _is_missing(fm):
            del out["fill_mask"]
        elif not isinstance(fm, torch.Tensor):
            out["fill_mask"] = _stack_nested(fm).astype(bool, copy=False)
    if source == "hsc" and out.get("flux") is not None:
        validate_hsc_calibration(out["flux"], out.get("scale"))
    if source == "legacy_south" and out.get("flux") is not None:
        out["flux"] = legacy_south_flux(out["flux"])
    if source == "sdss" and out.get("lambda") is not None:
        return trim_sdss_padding(out)
    return out


def _needed_record_keys(registry, modalities: Iterable[str]) -> set[str]:
    keys = {"object_id"}
    for name in modalities:
        mod = registry.get_config(name)
        keys.update(mod.record_keys)
        keys.update(QUALITY_GATES.get(name, ()))
    return keys


def _validate_and_project_columns(
    available: Collection[str],
    column_map: Mapping[str, str] | None,
    needed_keys: Collection[str] | None,
) -> tuple[list[str], dict[str, str] | None]:
    avail_set = set(available)
    if column_map:
        for target_key, source_col in column_map.items():
            if source_col not in avail_set:
                raise KeyError(
                    f"column_map requested source column {source_col!r} for {target_key!r}, "
                    f"but input only has {sorted(avail_set)}"
                )
    if needed_keys is None:
        return list(available), dict(column_map) if column_map else None
    needed = set(needed_keys)
    removed = (set(column_map.values()) - set(column_map.keys())) if column_map else set()
    projected_map = {k: v for k, v in column_map.items() if k in needed} if column_map else None
    read_cols: list[str] = []
    seen_cols: set[str] = set()
    for key in needed:
        src = projected_map[key] if projected_map and key in projected_map else (
            None if key in removed else key
        )
        if src is not None and src in avail_set and src not in seen_cols:
            seen_cols.add(src)
            read_cols.append(src)
    return read_cols, projected_map or None


def _record_batch_to_rows(batch: pa.RecordBatch) -> list[dict[str, Any]]:
    if batch.num_columns == 0:
        return [{} for _ in range(batch.num_rows)]
    return batch.to_pandas(integer_object_nulls=True).to_dict(orient="records")


def _normalize_record(
    raw: Mapping[str, Any],
    index: int,
    sources_by_key: Mapping[str, str],
    column_map: Mapping[str, str] | None = None,
    needed_keys: Collection[str] | None = None,
) -> dict[str, Any]:
    if column_map:
        for target_key, source_col in column_map.items():
            if source_col not in raw:
                raise KeyError(
                    f"column_map requested source column {source_col!r} for {target_key!r}, "
                    f"but record {index} only has {sorted(raw.keys())}"
                )
    if needed_keys is None:
        record = dict(raw)
        if column_map:
            for target_key, source_col in column_map.items():
                record[target_key] = raw[source_col]
            for source_col in set(column_map.values()) - column_map.keys():
                del record[source_col]
    else:
        removed = (set(column_map.values()) - set(column_map.keys())) if column_map else set()
        record = {}
        for key in needed_keys:
            if column_map and key in column_map:
                record[key] = raw[column_map[key]]
            elif key not in removed and key in raw:
                record[key] = raw[key]
    oid = record.get("object_id")
    object_id = f"obj_{index}" if _is_missing(oid) or str(oid) == "" else str(oid)
    record["object_id"] = object_id
    for key, val in list(record.items()):
        if key == "object_id":
            continue
        if _is_missing(val):
            record[key] = None
        elif (
            isinstance(val, (Mapping, list, np.ndarray))
            or hasattr(val, "as_py")
            or hasattr(val, "to_dict")
        ):
            record[key] = _normalize_payload(val, sources_by_key.get(key), object_id)
    return record


def _load_npz_records(path: Path, *, id_column: str) -> list[dict[str, Any]]:
    """Load one or more MMU records from flat dotted or double-underscore ``.npz`` keys.

    Keys such as ``image.flux`` / ``image__flux``, ``image.band``, or
    ``spectrum.flux`` group into nested dicts. When the ID column is 1-D,
    nested arrays with ``ndim >= 2`` (and 1-D ``bytes`` payloads) with leading
    axis ``len(object_id)`` are sliced per object, while shared 1-D metadata
    (bands, wavelengths) stay whole.
    """
    with np.load(path, allow_pickle=False) as archive:
        # Flat / grouped keys: support single object or batched when the IDs are 1-D.
        grouped: dict[str, Any] = {}
        for key in archive.files:
            arr = archive[key].copy()
            if "__" in key:
                parent, child = key.split("__", 1)
                grouped.setdefault(parent, {})[child] = arr
            elif "." in key:
                parent, child = key.split(".", 1)
                grouped.setdefault(parent, {})[child] = arr
            else:
                grouped[key] = arr

        oid = grouped.get(id_column)
        if isinstance(oid, np.ndarray) and oid.ndim == 1:
            n = len(oid)
            records = []
            for i in range(n):
                rec = {}
                for k, v in grouped.items():
                    if isinstance(v, dict):
                        sub = {}
                        for sk, sv in v.items():
                            if (sv.ndim >= 2 or (sv.ndim == 1 and sk == "bytes")) and len(sv) == n:
                                val = sv[i]
                                sub[sk] = val.item() if isinstance(val, np.generic) else val
                            elif sv.ndim == 0:
                                sub[sk] = sv.item()
                            else:
                                sub[sk] = sv
                        rec[k] = sub
                    elif isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n:
                        val = v[i]
                        rec[k] = val.item() if isinstance(val, np.generic) else val
                    elif isinstance(v, np.ndarray) and v.ndim == 0:
                        rec[k] = v.item()
                    else:
                        rec[k] = v
                records.append(rec)
            return records

        rec = {}
        for k, v in grouped.items():
            if isinstance(v, dict):
                rec[k] = {
                    sk: sv.item() if isinstance(sv, np.ndarray) and sv.ndim == 0 else sv
                    for sk, sv in v.items()
                }
            elif isinstance(v, np.ndarray) and v.ndim == 0:
                rec[k] = v.item()
            else:
                rec[k] = v
        return [rec]


def _iter_raw_chunks(
    source: Any,
    *,
    column_map: Mapping[str, str] | None,
    needed_keys: Collection[str] | None,
    chunk_size: int,
) -> Iterator[tuple[list[Mapping[str, Any]], Mapping[str, str] | None]]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix in (".parquet", ".pq"):
            pf = pq.ParquetFile(path)
            read_cols, projected_map = _validate_and_project_columns(
                pf.schema_arrow.names, column_map, needed_keys
            )
            for rb in pf.iter_batches(batch_size=chunk_size, columns=read_cols):
                yield _record_batch_to_rows(rb), projected_map
            return
        if suffix == ".npz":
            id_column = (column_map or {}).get("object_id", "object_id")
            raw_rows: Sequence[Mapping[str, Any]] = _load_npz_records(path, id_column=id_column)
            for start in range(0, len(raw_rows), chunk_size):
                yield list(raw_rows[start : start + chunk_size]), column_map
            return
        if suffix == ".jsonl":
            buf: list[Mapping[str, Any]] = []
            with path.open() as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    buf.append(json.loads(line))
                    if len(buf) >= chunk_size:
                        yield buf, column_map
                        buf = []
            if buf:
                yield buf, column_map
            return
        if suffix == ".json":
            loaded = json.loads(path.read_text())
            raw_rows = [loaded] if isinstance(loaded, Mapping) else list(loaded)
            for start in range(0, len(raw_rows), chunk_size):
                yield list(raw_rows[start : start + chunk_size]), column_map
            return
        raise ValueError(
            f"unsupported record file format {path.suffix!r} "
            "(expected .parquet, .npz, .jsonl, or .json)"
        )
    if isinstance(source, pa.Table):
        read_cols, projected_map = _validate_and_project_columns(
            source.column_names, column_map, needed_keys
        )
        for rb in source.select(read_cols).to_batches(max_chunksize=chunk_size):
            yield _record_batch_to_rows(rb), projected_map
        return
    if isinstance(source, Mapping):
        yield [source], column_map
        return
    if hasattr(source, "to_dict") and hasattr(source, "columns"):
        # pandas.DataFrame or nested_pandas.NestedFrame
        read_cols, projected_map = _validate_and_project_columns(
            list(source.columns), column_map, needed_keys
        )
        total = len(source)
        for start in range(0, total, chunk_size):
            end = min(total, start + chunk_size)
            if read_cols:
                chunk = source[read_cols].iloc[start:end].to_dict(orient="records")
            else:
                chunk = [{} for _ in range(end - start)]
            yield chunk, projected_map
        return
    buf = []
    for row in source:
        buf.append(row)
        if len(buf) >= chunk_size:
            yield buf, column_map
            buf = []
    if buf:
        yield buf, column_map


def _iter_record_chunks(
    source: Any,
    *,
    config: AstroPT3Config | None = None,
    column_map: Mapping[str, str] | None = None,
    needed_keys: Collection[str] | None = None,
    chunk_size: int = 64,
) -> Iterator[list[dict[str, Any]]]:
    sources_by_key = {
        m["record_keys"][0]: m["source"] for m in (config.modalities if config else ())
        if m["family"] in ("spectrum", "image")
    }
    seen: dict[str, int] = {}
    index = 0
    for raw_chunk, effective_map in _iter_raw_chunks(
        source, column_map=column_map, needed_keys=needed_keys, chunk_size=chunk_size
    ):
        records: list[dict[str, Any]] = []
        for row in raw_chunk:
            record = _normalize_record(
                row, index, sources_by_key, column_map=effective_map, needed_keys=needed_keys
            )
            oid = record["object_id"]
            if oid in seen:
                raise ValueError(
                    f"duplicate object_id {oid!r} after normalization (rows {seen[oid]} and {index})"
                )
            seen[oid] = index
            index += 1
            records.append(record)
        if records:
            yield records


def load_records(
    source: Any,
    *,
    config: AstroPT3Config | None = None,
    column_map: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Load a local file, mapping, sequence of records, Arrow table, or DataFrame.

    Pass the checkpoint config for source-specific survey decoding.
    """
    return [
        record
        for chunk in _iter_record_chunks(
            source, config=config, column_map=column_map, needed_keys=None
        )
        for record in chunk
    ]


def _to_pyarrow_friendly(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _to_pyarrow_friendly(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_pyarrow_friendly(v) for v in value]
    return value


def save_records_parquet(records: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    """Write MMU-schema record dicts to a Parquet file readable by :func:`load_records`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = dict.fromkeys(key for row in records for key in row)
    table = pa.table({key: [_to_pyarrow_friendly(row.get(key)) for row in records] for key in columns})
    pq.write_table(table, out)
    return out


def save_table_parquet(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    """Write tabular inference outputs (keyed by ``object_id``) to Parquet."""
    return save_records_parquet(rows, path)


# ---------------------------------------------------------------------------
# Internal helpers (device transfer, overrides, skeletons, GMM statistics)
# ---------------------------------------------------------------------------


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    # Observations are density coordinates; only cast inputs to learned projections.
    return {
        k: {m: tensor.to(device) for m, tensor in v.items()} if isinstance(v, dict) else v.to(device)
        for k, v in batch.items()
    }


def _flag_passes(record: Mapping[str, Any], flag: str, limit: float) -> bool:
    raw = record.get(flag)
    if raw is None:
        return False
    val = float(raw.detach() if isinstance(raw, torch.Tensor) else raw)
    return val == limit if flag in _ZERO_WARNING_FLAGS else val <= limit


def _apply_overrides(
    record: dict[str, Any],
    overrides: Mapping[str, Any] | None,
    registry,
) -> dict[str, Any]:
    if not overrides:
        return record
    rec = dict(record)
    touched_flags: set[str] = set()
    overridden_keys: set[str] = set()
    for name, raw_val in overrides.items():
        if name not in registry.modalities:
            raise ValueError(f"override modality {name!r} is not in checkpoint config")
        mod = registry.get_config(name)
        if mod.family != "scalar":
            raise ValueError(
                f"overrides only support scalar modalities; {name!r} has family {mod.family!r}"
            )
        overridden_keys.update(mod.record_keys)
        if len(mod.record_keys) == 1:
            rec[mod.record_keys[0]] = raw_val
        else:
            is_vector = (
                isinstance(raw_val, Sequence) and not isinstance(raw_val, (str, bytes))
            ) or (
                isinstance(raw_val, (torch.Tensor, np.ndarray)) and raw_val.ndim == 1
            )
            if not is_vector or len(raw_val) != len(mod.record_keys):
                raise ValueError(
                    f"override for {name!r} needs {len(mod.record_keys)} values "
                    f"for keys {list(mod.record_keys)}"
                )
            for key, val in zip(mod.record_keys, raw_val, strict=True):
                rec[key] = val
        for flag, limit in QUALITY_GATES.get(name, {}).items():
            rec[flag] = 0.0 if flag in _ZERO_WARNING_FLAGS else float(limit)
            touched_flags.add(flag)
        if not has_modality(mod, rec):
            raise ValueError(
                f"override {name}={raw_val!r} failed valid range or category constraints"
            )
    if touched_flags:
        # Resetting a shared quality flag for an override must not un-gate sibling scalars.
        for other_name, other_mod in registry.modalities.items():
            if other_name in overrides:
                continue
            gates = QUALITY_GATES.get(other_name, {})
            if any(flag in touched_flags and not _flag_passes(record, flag, limit) for flag, limit in gates.items()):
                for key in other_mod.record_keys:
                    if key not in overridden_keys:
                        rec[key] = None
    return rec


def _observed(mod: ModalityConfig, record: dict) -> bool:
    if not has_modality(mod, record):
        return False
    if mod.family == "image" and mod.band is not None:
        bands = record[mod.record_keys[0]]["band"]
        validate_physical_bands(bands)
        return mod.band in bands
    return True


def _validate_positive_int(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_modalities(names: Sequence[str], registry) -> list[str]:
    result = []
    seen = set()
    for name in names:
        if name not in registry.modalities:
            raise ValueError(
                f"unknown modality {name!r}; checkpoint supports {registry.names()}"
            )
        if name in seen:
            raise ValueError(f"duplicate modality {name!r}")
        seen.add(name)
        result.append(name)
    return result


def _append_begin_token(seq: ObjectSeq | None, begin_id: int, object_id: str) -> ObjectSeq:
    """Append ``<|begin_{target}|>`` to a conditioning sequence (or ``<|bos|>``)."""
    if seq is None:
        return ObjectSeq(
            input_ids=torch.tensor([BOS_ID, begin_id], dtype=torch.long),
            masks={},
            values={},
            positions={},
            object_id=object_id,
        )
    new_ids = torch.cat([seq.input_ids, torch.tensor([begin_id], dtype=torch.long)])
    false_one = torch.zeros(1, dtype=torch.bool)
    new_masks = {m: torch.cat([mask, false_one]) for m, mask in seq.masks.items()}
    return ObjectSeq(
        input_ids=new_ids,
        masks=new_masks,
        values=dict(seq.values),
        positions=dict(seq.positions),
        object_id=seq.object_id,
    )


def _image_bands(mod: ModalityConfig) -> list[str]:
    return [*RGB_CHANNELS] if mod.band is None else [mod.band]


def _default_image_side(mod: ModalityConfig) -> int:
    if mod.image_resize > 0:
        return mod.image_resize
    if mod.image_crop > 0:
        return mod.image_crop
    n_side = math.isqrt(mod.max_positions)
    if n_side * n_side != mod.max_positions:
        raise ValueError(
            f"cannot infer default square side for image modality {mod.name!r} "
            f"(max_positions={mod.max_positions})"
        )
    return n_side * mod.patch_size


def _default_spectrum_grid(mod: ModalityConfig) -> torch.Tensor:
    if mod.source == "desi":
        return DESI_LAMBDA_GRID.to(torch.float32)
    if mod.source == "sdss":
        return _SDSS_DEFAULT_LAMBDA_GRID.clone()
    raise NotImplementedError(
        f"no default wavelength grid for spectrum source {mod.source!r}; "
        "pass wavelength_grids={modality: array}"
    )


def _unpatchify_to_physical_image(
    tokens: torch.Tensor,
    mod: ModalityConfig,
    *,
    spiral: bool,
    image_norm_divisor: float,
    image_shape: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, list[str]]:
    """Invert ``[..., T, D]`` normalized image tokens to physical ``[..., C, H, W]``."""
    bands = _image_bands(mod)
    single = tokens.ndim == 2
    batch_tokens = tokens.unsqueeze(0) if single else tokens
    if image_shape is None:
        n_patches = batch_tokens.shape[1]
        n_side = math.isqrt(n_patches)
        if n_side * n_side != n_patches:
            raise ValueError(f"{mod.name!r} needs image_shape metadata for {n_patches} patches")
        side = n_side * mod.patch_size
        image_shape = (side, side)
    if spiral and image_shape[0] != image_shape[1]:
        raise ValueError(f"spiral ordering requires a square image, got {image_shape}")
    channels = len(bands)
    pixels = torch.stack(
        [
            unpatchify_image(
                antispiralise(t) if spiral else t, mod.patch_size, channels, image_shape
            )
            for t in batch_tokens
        ]
    )
    phys = physical_inverse(pixels, bands, divisor=image_norm_divisor)
    return (phys[0] if single else phys), bands


def _unpatchify_to_physical_spectrum(
    tokens: torch.Tensor,
    mod: ModalityConfig,
    lam: torch.Tensor,
    *,
    spectra_norm_divisor: float,
) -> torch.Tensor:
    """Invert ``[..., T, D]`` normalized spectrum tokens to physical ``[..., W]`` f_lambda."""
    single = tokens.ndim == 2
    batch_tokens = tokens.unsqueeze(0) if single else tokens
    unpatched = torch.stack([unpatchify_spectrum(t, len(lam)) for t in batch_tokens])
    phys = spectral_inverse(
        unpatched, lam.to(unpatched.dtype), divisor=spectra_norm_divisor, source=mod.source or ""
    )
    return phys[0] if single else phys


def _count_separated_components(
    pi: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    *,
    weight_thresh: float = 0.1,
    sep_sigma: float = 2.0,
) -> int:
    """Estimate modality from component weights and separation, not density peaks."""
    order = np.argsort(pi)[::-1]
    kept: list[int] = []
    for idx in order:
        if pi[idx] < weight_thresh:
            continue
        is_distinct = True
        for prev in kept:
            scale = np.minimum(sigma[idx], sigma[prev]).clip(min=1e-6)
            dist = float(np.linalg.norm((mu[idx] - mu[prev]) / scale))
            if dist <= sep_sigma:
                is_distinct = False
                break
        if is_distinct:
            kept.append(int(idx))
    return max(1, len(kept))


@torch.no_grad()
def _summarize_gmm_scalar(
    name: str,
    logits_pi: torch.Tensor,
    mu: torch.Tensor,
    log_sigma: torch.Tensor,
    *,
    n_mc: int,
    seed: int,
) -> dict[str, Any]:
    """Summarize one scalar GMM posterior in normalized and physical units."""
    logits_f = logits_pi.detach().float().cpu()  # [K]
    mu_f = mu.detach().float().cpu()  # [K, D]
    log_s_f = log_sigma.detach().float().cpu()  # [K, D]
    pi_f = torch.softmax(logits_f, dim=-1)
    sigma_f = log_s_f.exp()
    dim = mu_f.shape[-1]

    gen = torch.Generator().manual_seed(seed)
    draws_norm = sample_gmm(
        logits_f.unsqueeze(0).expand(n_mc, -1),
        mu_f.unsqueeze(0).expand(n_mc, -1, -1),
        log_s_f.unsqueeze(0).expand(n_mc, -1, -1),
        temperature=1.0,
        argmax=False,
        generator=gen,
    )  # [n_mc, D]
    entropy = float(
        gmm_nll(
            draws_norm,
            logits_f.unsqueeze(0).expand(n_mc, -1),
            mu_f.unsqueeze(0).expand(n_mc, -1, -1),
            log_s_f.unsqueeze(0).expand(n_mc, -1, -1),
        ).mean().item()
    )

    constrained_draws = constrain_scalar_sample(name, draws_norm)
    draws_phys = scalar_inverse(name, constrained_draws).numpy()  # [n_mc, D]
    centers_phys = scalar_inverse(name, constrain_scalar_sample(name, mu_f)).numpy()  # [K, D]
    top = int(pi_f.argmax().item())
    n_modes = _count_separated_components(pi_f.numpy(), mu_f.numpy(), sigma_f.numpy())
    mean_phys = draws_phys.mean(axis=0)
    std_phys = draws_phys.std(axis=0)
    q16, q50, q84 = np.percentile(draws_phys, [16.0, 50.0, 84.0], axis=0)

    def _collapse(arr: np.ndarray) -> float | list[float]:
        return float(arr[0]) if dim == 1 else [float(x) for x in arr]

    return {
        "kind": "continuous",
        "dim": dim,
        "mean": _collapse(mean_phys),
        "std": _collapse(std_phys),
        "q16": _collapse(q16),
        "median": _collapse(q50),
        "q84": _collapse(q84),
        "highest_weight_component_center": _collapse(centers_phys[top]),
        "entropy": entropy,
        "n_modes": n_modes,
        "multimodal": n_modes >= 2,
        "weights": [float(x) for x in pi_f.numpy()],
        "component_centers_phys": [_collapse(row) for row in centers_phys],
        "means_norm": [
            float(row[0]) if dim == 1 else [float(x) for x in row] for row in mu_f.numpy()
        ],
        "stds_norm": [
            float(row[0]) if dim == 1 else [float(x) for x in row] for row in sigma_f.numpy()
        ],
    }


@torch.no_grad()
def _summarize_categorical_scalar(logits: torch.Tensor) -> dict[str, Any]:
    logits_f = logits.detach().float().cpu()
    probs = torch.softmax(logits_f, dim=-1)
    log_probs = F.log_softmax(logits_f, dim=-1)
    entropy = float(-(probs * log_probs).sum().item())
    pred_class = int(probs.argmax().item())
    return {
        "kind": "categorical",
        "pred_class": pred_class,
        "confidence": float(probs[pred_class].item()),
        "entropy": entropy,
        "probs": [float(x) for x in probs.numpy()],
    }


def _select_layer_index(layer: str | int, num_hidden_layers: int) -> int:
    if layer == "middle":
        return max(1, num_hidden_layers // 2) if num_hidden_layers else 0
    if layer == "last":
        return num_hidden_layers
    if isinstance(layer, int) and not isinstance(layer, bool):
        total = num_hidden_layers + 1  # embeddings at 0 .. final block at num_hidden_layers
        idx = layer if layer >= 0 else total + layer
        if not 0 <= idx < total:
            raise ValueError(f"layer {layer} out of range for {num_hidden_layers} layers")
        return idx
    raise ValueError(f"unsupported layer specifier {layer!r} (use 'middle', 'last', or int)")


# ---------------------------------------------------------------------------
# AstroPTPipeline
# ---------------------------------------------------------------------------


class AstroPTPipeline:
    """High-level inference interface over a loaded :class:`AstroPT3Model`."""

    def __init__(self, model: AstroPT3Model):
        self.model = model.eval()
        self.config = cast(AstroPT3Config, model.config)
        self.registry = self.config.modality_registry()
        self.sequencer = ObjectSequencer(self.config)

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | Path,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | str | None = None,
    ) -> AstroPTPipeline:
        from transformers import AutoModel

        import astropt3  # noqa: F401  -- registers Auto classes

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        device_str = str(device)
        if dtype is None:
            resolved_dtype = torch.bfloat16 if device_str.startswith("cuda") else torch.float32
        elif isinstance(dtype, str):
            dtype_map = {
                "float32": torch.float32,
                "fp32": torch.float32,
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float16": torch.float16,
                "fp16": torch.float16,
            }
            if dtype not in dtype_map:
                raise ValueError(f"unsupported dtype {dtype!r}")
            resolved_dtype = dtype_map[dtype]
        else:
            resolved_dtype = dtype

        model = AutoModel.from_pretrained(checkpoint).to(device=device, dtype=resolved_dtype).eval()
        return cls(model)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    def _collate_chunk(
        self, chunk: list[ObjectSeq], seq_len: int
    ) -> tuple[list[list[ObjectSeq]], dict[str, Any]]:
        collator = PackedCollator(self.config, seq_len=max(seq_len, max(len(o) for o in chunk)))
        packed_rows = collator.pack_rows(chunk)
        row_len = max(sum(len(obj) for obj in row) for row in packed_rows)
        trimmed = PackedCollator(self.config, seq_len=row_len) if row_len < collator.seq_len else collator
        return packed_rows, _move_batch(trimmed.collate_rows(packed_rows), self.device)

    # ------------------------------------------------------------------
    # 0. inspect
    # ------------------------------------------------------------------

    def inspect(self) -> dict[str, Any]:
        """Return the checkpoint capability manifest."""
        return inspect_checkpoint(self.config)

    # ------------------------------------------------------------------
    # 1. nll
    # ------------------------------------------------------------------

    def nll(
        self,
        records: Any,
        targets: Sequence[str] | None = None,
        given: Sequence[str] | None = None,
        *,
        overrides: Mapping[str, Any] | None = None,
        column_map: Mapping[str, str] | None = None,
        per_token: bool = False,
        grad: bool = False,
        seq_len: int = 4096,
        batch_size: int = 8,
    ) -> dict[str, Any]:
        """Score normalized target tokens conditioned on ``given``.

        Patch NLL includes the flow log-determinant and every dimension of each
        patch, including filled pixels/bins and spectral tail padding. It is not
        a density on raw physical flux: there is no preprocessing Jacobian or
        marginalization over missing measurements. Continuous scalars are also
        scored in normalized units; categorical scalars use cross-entropy.
        Use ``grad=True`` for attribution, or compare ``nll_total`` across
        contexts for identical target tokens.
        """
        _validate_positive_int(batch_size, "batch_size")
        self.model.eval()
        explicit_targets = _validate_modalities(targets, self.registry) if targets is not None else None
        explicit_given = _validate_modalities(given, self.registry) if given is not None else None
        override_names = _validate_modalities(list(overrides.keys()), self.registry) if overrides else []

        if explicit_targets is not None and explicit_given is not None:
            overlap = set(explicit_targets) & set(explicit_given)
            if overlap:
                raise ValueError(f"modalities cannot be in both given and targets: {sorted(overlap)}")

        active = (
            [*explicit_targets, *(explicit_given or ()), *override_names]
            if explicit_targets is not None
            else self.registry.names()
        )
        needed_keys = _needed_record_keys(self.registry, active)

        rows: list[dict[str, Any]] = []
        per_token_out: dict[str, dict[str, dict[str, Any]]] = {}
        total_tensors: list[torch.Tensor] = []

        with torch.set_grad_enabled(grad):
            for rec_chunk in _iter_record_chunks(
                records,
                config=self.config,
                column_map=column_map,
                needed_keys=needed_keys,
                chunk_size=batch_size,
            ):
                chunk_objs: list[ObjectSeq] = []
                chunk_targets: list[list[str]] = []
                for raw_rec in rec_chunk:
                    rec = _apply_overrides(raw_rec, overrides, self.registry)
                    obj_given = list(explicit_given) if explicit_given is not None else []
                    for name in override_names:
                        if name not in obj_given and (explicit_targets is None or name not in explicit_targets):
                            obj_given.append(name)
                    if explicit_targets is not None:
                        obj_targets = list(explicit_targets)
                    else:
                        obj_given_set = set(obj_given)
                        obj_targets = [
                            name
                            for name in self.registry.names()
                            if name not in obj_given_set and _observed(self.registry.get_config(name), rec)
                        ]
                    if not obj_targets:
                        raise ValueError(f"record {rec['object_id']!r} has no target modalities to score")
                    order = [*obj_given, *obj_targets]
                    missing = [m for m in order if not _observed(self.registry.get_config(m), rec)]
                    if missing:
                        raise ValueError(
                            f"record {rec['object_id']!r} is missing required modalities {missing}"
                        )
                    seq = self.sequencer.build(
                        rec,
                        modality_order=order,
                        include_scalars=any(self.registry.get_config(m).scalar for m in order),
                        only_modalities=order,
                    )
                    chunk_objs.append(seq)
                    chunk_targets.append(obj_targets)

                _, batch = self._collate_chunk(chunk_objs, seq_len)

                # Flow patch modalities once to recover exact z and logdet without
                # duplicating flow compute inside model.forward().
                latents = dict(batch["modality_values"])
                logdets: dict[str, torch.Tensor] = {}
                for name, flow in self.model.flows.items():
                    if name not in latents:
                        continue
                    z, ld = flow(
                        latents[name],
                        batch["modality_positions"][name],
                        flow_object_ids(batch["position_ids"], batch["modality_masks"][name]),
                    )
                    latents[name] = z
                    logdets[name] = ld

                out = self.model(
                    input_ids=batch["input_ids"],
                    position_ids=batch["position_ids"],
                    modality_masks=batch["modality_masks"],
                    modality_values=latents,
                    modality_positions=batch["modality_positions"],
                    compute_loss=False,
                    values_are_latents=True,
                )
                hidden = out.last_hidden_state

                # Compute flat per-token NLL for every modality present in this batch.
                needed = {m for tlist in chunk_targets for m in tlist}
                token_nlls: dict[str, torch.Tensor] = {}
                for name in sorted(needed):
                    mask = batch["modality_masks"][name]
                    h_pred = hidden[left_shift_mask(mask)]
                    if name in self.model.categorical_names:
                        logits = self.model.decoders[name](h_pred).float()
                        target_idx = latents[name].argmax(dim=-1)
                        token_nlls[name] = F.cross_entropy(logits, target_idx, reduction="none")
                    else:
                        logits_pi, mu, log_sigma = self.model.decoders[name](h_pred)
                        nll = gmm_nll(latents[name], logits_pi, mu, log_sigma)
                        if name in logdets:
                            nll = nll - logdets[name].to(nll.dtype)
                        token_nlls[name] = nll

                # Slice flat modality token NLLs back to individual objects (row-major order).
                offsets = dict.fromkeys(batch["modality_masks"], 0)
                for obj, obj_targets in zip(chunk_objs, chunk_targets, strict=True):
                    obj_slices: dict[str, torch.Tensor] = {}
                    for m in obj.values:
                        count = len(obj.values[m])
                        if m in token_nlls:
                            obj_slices[m] = token_nlls[m][offsets[m] : offsets[m] + count]
                        offsets[m] += count

                    row: dict[str, Any] = {"object_id": obj.object_id}
                    obj_total = hidden.new_zeros((), dtype=torch.float32)
                    n_tok_total = 0
                    for m in obj_targets:
                        tok_loss = obj_slices[m]
                        mod = self.registry.get_config(m)
                        m_sum = tok_loss.sum()
                        m_mean = tok_loss.mean()
                        obj_total = obj_total + m_sum
                        n_tok_total += int(tok_loss.numel())
                        row[f"nll_{m}"] = float(m_mean.detach().item())
                        row[f"nll_sum_{m}"] = float(m_sum.detach().item())
                        if mod.family != "scalar":
                            row[f"nll_per_dim_{m}"] = float(
                                (m_mean / mod.input_size).detach().item()
                            )
                        row[f"n_tokens_{m}"] = int(tok_loss.numel())

                        if per_token:
                            arr = tok_loss.detach().cpu().numpy().astype(np.float32)
                            detail: dict[str, Any] = {"token_nll": arr}
                            if mod.family == "image":
                                height, width = obj.image_shapes[m]
                                unsp = (
                                    antispiralise(torch.from_numpy(arr)).numpy()
                                    if self.config.spiral
                                    else arr
                                )
                                detail["map_2d"] = unsp.reshape(height // mod.patch_size, width // mod.patch_size)
                            elif mod.family == "spectrum":
                                detail["lambda_patch"] = (
                                    denormalize_wavelength(obj.positions[m].detach().cpu())
                                    .numpy()
                                    .reshape(-1)
                                    .astype(np.float32)
                                )
                            per_token_out.setdefault(obj.object_id, {})[m] = detail

                    row["nll_total"] = float(obj_total.detach().item())
                    row["n_target_tokens"] = n_tok_total
                    rows.append(row)
                    total_tensors.append(obj_total)

        if not rows:
            raise ValueError("no records provided")

        result: dict[str, Any] = {"rows": rows}
        if per_token:
            result["per_token"] = per_token_out
        if grad:
            result["nll_total_tensors"] = total_tensors
            with torch.enable_grad():
                result["loss"] = torch.stack(total_tensors).mean()
        return result

    # ------------------------------------------------------------------
    # 2. predict
    # ------------------------------------------------------------------

    def _predict_conditioning(
        self,
        rec: dict[str, Any],
        target_names: Sequence[str],
        explicit_given: Sequence[str] | None,
        override_names: Sequence[str],
    ) -> list[str]:
        if explicit_given is not None:
            cond = list(explicit_given)
            for name in override_names:
                if name not in cond and name not in target_names:
                    cond.append(name)
            return cond
        return [
            name
            for name in self.registry.names()
            if name not in target_names
            and (not self.registry.get_config(name).scalar or name in override_names)
            and _observed(self.registry.get_config(name), rec)
        ]

    def _readout_scalar_head(
        self,
        target: str,
        head: Any,
        *,
        n_mc: int,
        seed: int,
        grad: bool,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor] | None]:
        if target in self.model.categorical_names:
            summary = _summarize_categorical_scalar(head)
            tensors = (
                {"logits": head.float(), "probs": torch.softmax(head.float(), dim=-1)}
                if grad
                else None
            )
            return summary, tensors
        logits_pi, mu, log_sigma = head
        summary = _summarize_gmm_scalar(target, logits_pi, mu, log_sigma, n_mc=n_mc, seed=seed)
        if not grad:
            return summary, None
        pi = torch.softmax(logits_pi.float(), dim=-1)
        return summary, {
            "logits_pi": logits_pi.float(),
            "mu": mu.float(),
            "log_sigma": log_sigma.float(),
            "mean_norm": (pi.unsqueeze(-1) * mu.float()).sum(dim=-2),
        }

    def predict(
        self,
        records: Any,
        targets: Sequence[str],
        given: Sequence[str] | None = None,
        *,
        overrides: Mapping[str, Any] | None = None,
        column_map: Mapping[str, str] | None = None,
        teacher_forced: bool = False,
        n_mc: int = 512,
        seed: int = 0,
        grad: bool = False,
        seq_len: int = 4096,
        batch_size: int = 8,
    ) -> dict[str, Any]:
        """Predictive head readout: zero-shot scalar posteriors or teacher-forced recon.

        - ``teacher_forced=False`` (default): zero-shot marginal posterior at
          ``<|begin_t|>`` for each scalar target (continuous GMM quantiles,
          component centers, entropy and a weight/separation heuristic for
          multimodality; or categorical probabilities).
        - ``teacher_forced=True``: read out the next latent token given observed
          latents. Patch predictions are inverted over the whole span: physical
          residuals are reconstructions, not causal next-patch forecast errors.
        """
        _validate_positive_int(batch_size, "batch_size")
        _validate_positive_int(n_mc, "n_mc")
        self.model.eval()

        target_names = _validate_modalities(targets, self.registry)
        if not target_names:
            raise ValueError("targets must contain at least one modality")
        explicit_given = _validate_modalities(given, self.registry) if given is not None else None
        override_names = _validate_modalities(list(overrides.keys()), self.registry) if overrides else []
        if overridden_targets := set(override_names) & set(target_names):
            raise ValueError(
                f"cannot predict overridden targets {sorted(overridden_targets)}; "
                "use them as conditioning modalities instead"
            )

        if explicit_given is not None:
            overlap = set(target_names) & set(explicit_given)
            if overlap:
                raise ValueError(f"modalities cannot be in both given and targets: {sorted(overlap)}")

        active = (
            [*target_names, *explicit_given, *override_names]
            if explicit_given is not None
            else [
                *(m for m in self.registry.names() if not self.registry.get_config(m).scalar),
                *target_names,
                *override_names,
            ]
        )
        needed_keys = _needed_record_keys(self.registry, active)

        if teacher_forced:
            return self._predict_teacher_forced(
                records,
                target_names,
                explicit_given,
                override_names,
                overrides=overrides,
                column_map=column_map,
                needed_keys=needed_keys,
                n_mc=n_mc,
                seed=seed,
                grad=grad,
                seq_len=seq_len,
                batch_size=batch_size,
            )

        non_scalar = [t for t in target_names if not self.registry.get_config(t).scalar]
        if non_scalar:
            raise ValueError(
                f"zero-shot predict only supports scalar targets, got {non_scalar}; "
                "pass teacher_forced=True for full-span reconstruction or use generate() for rollout"
            )

        object_ids: list[str] = []
        predictions: dict[str, dict[str, dict[str, Any]]] = {}
        tensors_out: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
        record_idx = 0

        with torch.set_grad_enabled(grad):
            for rec_chunk in _iter_record_chunks(
                records,
                config=self.config,
                column_map=column_map,
                needed_keys=needed_keys,
                chunk_size=batch_size,
            ):
                # Build independent marginal query sequences ending in <|begin_{target}|>.
                query_seqs: list[ObjectSeq] = []
                query_meta: list[tuple[int, str, str]] = []  # (record_idx, object_id, target)
                for raw_rec in rec_chunk:
                    rec = _apply_overrides(raw_rec, overrides, self.registry)
                    oid = rec["object_id"]
                    object_ids.append(oid)
                    predictions[oid] = {}
                    cond = self._predict_conditioning(rec, target_names, explicit_given, override_names)
                    if explicit_given is not None:
                        missing = [m for m in cond if not _observed(self.registry.get_config(m), rec)]
                        if missing:
                            raise ValueError(
                                f"record {oid!r} is missing conditioning modalities {missing}"
                            )
                    base_seq: ObjectSeq | None = None
                    if cond:
                        base_seq = self.sequencer.build(
                            rec,
                            modality_order=cond,
                            include_scalars=any(self.registry.get_config(m).scalar for m in cond),
                            only_modalities=cond,
                        )
                    for target in target_names:
                        token_ids = self.registry.get_config(target).token_ids
                        assert token_ids is not None
                        query_seqs.append(_append_begin_token(base_seq, token_ids[0], oid))
                        query_meta.append((record_idx, oid, target))
                    record_idx += 1

                for start in range(0, len(query_seqs), batch_size):
                    chunk_seqs = query_seqs[start : start + batch_size]
                    chunk_meta = query_meta[start : start + batch_size]
                    packed_rows, batch = self._collate_chunk(chunk_seqs, seq_len)
                    out = self.model(**batch, compute_loss=False)
                    hidden = out.last_hidden_state

                    # Extract hidden state at the final <|begin_t|> token of each packed object.
                    cursor = 0
                    for b, row_objs in enumerate(packed_rows):
                        pos = 0
                        for obj in row_objs:
                            idx, oid, target = chunk_meta[cursor]
                            cursor += 1
                            h_last = hidden[b, pos + len(obj) - 1]
                            pos += len(obj)
                            summary, grad_tensors = self._readout_scalar_head(
                                target,
                                self.model.decoders[target](h_last),
                                n_mc=n_mc,
                                seed=seed + idx * 1009 + target_names.index(target),
                                grad=grad,
                            )
                            predictions[oid][target] = summary
                            if grad_tensors is not None:
                                tensors_out.setdefault(oid, {})[target] = grad_tensors

        if not object_ids:
            raise ValueError("no records provided")

        rows = self._flatten_scalar_predictions(object_ids, target_names, predictions)
        result: dict[str, Any] = {"rows": rows, "predictions": predictions}
        if grad:
            result["tensors"] = tensors_out
        return result

    def _predict_teacher_forced(
        self,
        records: Any,
        target_names: list[str],
        explicit_given: list[str] | None,
        override_names: list[str],
        *,
        overrides: Mapping[str, Any] | None,
        column_map: Mapping[str, str] | None,
        needed_keys: Collection[str],
        n_mc: int,
        seed: int,
        grad: bool,
        seq_len: int,
        batch_size: int,
    ) -> dict[str, Any]:
        object_ids: list[str] = []
        predictions: dict[str, dict[str, dict[str, Any]]] = {}
        reconstructed: dict[str, dict[str, dict[str, Any]]] = {}
        tensors_out: dict[str, dict[str, Any]] = {}
        record_idx = 0

        with torch.set_grad_enabled(grad):
            for rec_chunk in _iter_record_chunks(
                records,
                config=self.config,
                column_map=column_map,
                needed_keys=needed_keys,
                chunk_size=batch_size,
            ):
                chunk_objs: list[ObjectSeq] = []
                chunk_recs: list[dict[str, Any]] = []
                for raw_rec in rec_chunk:
                    rec = _apply_overrides(raw_rec, overrides, self.registry)
                    oid = rec["object_id"]
                    object_ids.append(oid)
                    predictions[oid] = {}
                    chunk_recs.append(rec)
                    cond = self._predict_conditioning(rec, target_names, explicit_given, override_names)
                    order = [*cond, *target_names]
                    missing = [m for m in order if not _observed(self.registry.get_config(m), rec)]
                    if missing:
                        raise ValueError(
                            f"record {oid!r} is missing required modalities {missing}"
                        )
                    chunk_objs.append(
                        self.sequencer.build(
                            rec,
                            modality_order=order,
                            include_scalars=any(self.registry.get_config(m).scalar for m in order),
                            only_modalities=order,
                        )
                    )

                _, batch = self._collate_chunk(chunk_objs, seq_len)
                out = self.model(**batch, compute_loss=False)
                hidden = out.last_hidden_state

                # Decode all requested targets across this batch.
                decoded_heads: dict[str, Any] = {}
                for target in target_names:
                    mask = batch["modality_masks"][target]
                    decoded_heads[target] = self.model.decoders[target](
                        hidden[left_shift_mask(mask)]
                    )

                offsets = dict.fromkeys(batch["modality_masks"], 0)
                for obj, rec in zip(chunk_objs, chunk_recs, strict=True):
                    idx = record_idx
                    record_idx += 1
                    obj_spans = {}
                    for m in obj.values:
                        cnt = len(obj.values[m])
                        obj_spans[m] = (offsets[m], offsets[m] + cnt)
                        offsets[m] += cnt

                    for target in target_names:
                        s, e = obj_spans[target]
                        mod = self.registry.get_config(target)
                        if target in self.model.scalar_names:
                            head = (
                                decoded_heads[target][s:e][0]
                                if target in self.model.categorical_names
                                else tuple(t[s:e][0] for t in decoded_heads[target])
                            )
                            summary, grad_tensors = self._readout_scalar_head(
                                target,
                                head,
                                n_mc=n_mc,
                                seed=seed + idx * 1009 + target_names.index(target),
                                grad=grad,
                            )
                            predictions[obj.object_id][target] = summary
                            if grad_tensors is not None:
                                tensors_out.setdefault(obj.object_id, {})[target] = grad_tensors
                        else:
                            lpi, mu, _ = (t[s:e] for t in decoded_heads[target])
                            pi = torch.softmax(lpi, dim=-1)
                            z_pred = (pi.unsqueeze(-1) * mu).sum(dim=-2)
                            pos = obj.positions[target].to(self.device)
                            flow = self.model.flows[target]
                            tok_pred, _ = flow(
                                z_pred.to(next(flow.parameters()).dtype),
                                pos,
                                torch.zeros(len(z_pred), device=self.device, dtype=torch.long),
                                reverse=True,
                            )
                            tok_pred_f = tok_pred.float()
                            tok_obs_f = obj.values[target].to(self.device).float()
                            if mod.family == "image":
                                pred_phys, bands = _unpatchify_to_physical_image(
                                    tok_pred_f,
                                    mod,
                                    spiral=self.config.spiral,
                                    image_norm_divisor=self.config.image_norm_divisor,
                                    image_shape=obj.image_shapes[target],
                                )
                                obs_phys, _ = _unpatchify_to_physical_image(
                                    tok_obs_f,
                                    mod,
                                    spiral=self.config.spiral,
                                    image_norm_divisor=self.config.image_norm_divisor,
                                    image_shape=obj.image_shapes[target],
                                )
                                entry = {
                                    "predicted": pred_phys.detach().cpu().numpy(),
                                    "observed": obs_phys.detach().cpu().numpy(),
                                    "residual": (obs_phys - pred_phys).detach().cpu().numpy(),
                                    "bands": bands,
                                }
                            else:
                                lam = torch.as_tensor(
                                    rec[mod.record_keys[0]]["lambda"],
                                    dtype=torch.float32,
                                    device=self.device,
                                )
                                pred_phys = _unpatchify_to_physical_spectrum(
                                    tok_pred_f,
                                    mod,
                                    lam,
                                    spectra_norm_divisor=self.config.spectra_norm_divisor,
                                )
                                obs_phys = _unpatchify_to_physical_spectrum(
                                    tok_obs_f,
                                    mod,
                                    lam,
                                    spectra_norm_divisor=self.config.spectra_norm_divisor,
                                )
                                entry = {
                                    "predicted": pred_phys.detach().cpu().numpy(),
                                    "observed": obs_phys.detach().cpu().numpy(),
                                    "residual": (obs_phys - pred_phys).detach().cpu().numpy(),
                                    "lambda": lam.detach().cpu().numpy(),
                                }
                            reconstructed.setdefault(obj.object_id, {})[target] = entry
                            if grad:
                                tensors_out.setdefault(obj.object_id, {})[target] = {
                                    "predicted": pred_phys,
                                    "residual": obs_phys - pred_phys,
                                }

        if not object_ids:
            raise ValueError("no records provided")

        scalar_targets = [t for t in target_names if self.registry.get_config(t).scalar]
        rows = (
            self._flatten_scalar_predictions(object_ids, scalar_targets, predictions)
            if scalar_targets
            else [{"object_id": oid} for oid in object_ids]
        )
        result: dict[str, Any] = {"rows": rows}
        if scalar_targets:
            result["predictions"] = predictions
        if reconstructed:
            result["reconstructed"] = reconstructed
        if grad:
            result["tensors"] = tensors_out
        return result

    @staticmethod
    def _flatten_scalar_predictions(
        object_ids: Sequence[str],
        target_names: Sequence[str],
        predictions: Mapping[str, Mapping[str, dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        rows = []
        for oid in object_ids:
            row: dict[str, Any] = {"object_id": oid}
            for t in target_names:
                summary = predictions[oid][t]
                if summary["kind"] == "categorical":
                    row[f"{t}_pred_class"] = summary["pred_class"]
                    row[f"{t}_confidence"] = summary["confidence"]
                    row[f"{t}_entropy"] = summary["entropy"]
                    row[f"{t}_probs"] = summary["probs"]
                else:
                    for key in (
                        "mean",
                        "std",
                        "q16",
                        "median",
                        "q84",
                        "highest_weight_component_center",
                        "entropy",
                        "n_modes",
                        "multimodal",
                        "weights",
                        "component_centers_phys",
                    ):
                        row[f"{t}_{key}"] = summary[key]
            rows.append(row)
        return rows

    # ------------------------------------------------------------------
    # 3. generate
    # ------------------------------------------------------------------

    def _build_generation_template(
        self,
        record: dict[str, Any],
        given: Sequence[str],
        targets: Sequence[str],
        *,
        wavelength_grids: Mapping[str, np.ndarray] | None,
    ) -> tuple[ObjectSeq, dict[str, dict[str, Any]]]:
        """Build a generation template without requiring absent target spans."""
        parts: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        meta: dict[str, dict[str, Any]] = {}

        if given:
            missing = [m for m in given if not _observed(self.registry.get_config(m), record)]
            if missing:
                raise ValueError(
                    f"record {record['object_id']!r} is missing conditioning modalities {missing}"
                )
            cond_seq = self.sequencer.build(
                record,
                modality_order=list(given),
                include_scalars=any(self.registry.get_config(m).scalar for m in given),
                only_modalities=list(given),
            )
            for name in given:
                parts[name] = (cond_seq.values[name], cond_seq.positions[name])

        for name in targets:
            mod = self.registry.get_config(name)
            has_custom_grid = mod.family == "spectrum" and bool(wavelength_grids and name in wavelength_grids)
            has_rec = False if has_custom_grid else _observed(mod, record)

            if has_rec:
                tgt_seq = self.sequencer.build(
                    record,
                    modality_order=[name],
                    include_scalars=mod.scalar,
                    only_modalities=[name],
                )
                vals, pos = tgt_seq.values[name], tgt_seq.positions[name]
                if mod.family == "spectrum":
                    lam = torch.as_tensor(record[mod.record_keys[0]]["lambda"], dtype=torch.float32, device="cpu")
                    meta[name] = {"lambda": lam.detach(), "has_truth": True}
                elif mod.family == "image":
                    meta[name] = {"image_shape": tgt_seq.image_shapes[name], "has_truth": True}
                else:
                    meta[name] = {"has_truth": True}
            elif mod.family == "scalar":
                vals = torch.zeros((1, mod.input_size), dtype=torch.float32)
                pos = torch.zeros(1, dtype=torch.long)
                meta[name] = {"has_truth": False}
            elif mod.family == "image":
                side = _default_image_side(mod)
                n_patches = (side // mod.patch_size) ** 2
                vals = torch.zeros((n_patches, mod.input_size), dtype=torch.float32)
                pos = torch.arange(n_patches, dtype=torch.long)
                meta[name] = {"image_shape": (side, side), "has_truth": False}
            else:
                if has_custom_grid:
                    assert wavelength_grids is not None
                    lam = torch.as_tensor(wavelength_grids[name], dtype=torch.float32, device="cpu").detach()
                    _check_grid(mod.source or "", lam)
                else:
                    lam = _default_spectrum_grid(mod)
                dummy_patches, lam_mean = patchify_spectrum(
                    torch.zeros_like(lam), lam, mod.patch_size
                )
                vals = dummy_patches
                pos = normalize_wavelength(lam_mean).unsqueeze(-1)
                meta[name] = {"lambda": lam, "has_truth": False}

            if len(vals) == 0:
                raise ValueError(f"target {name!r} has an empty span")
            parts[name] = (vals, pos)

        order = [*given, *targets]
        ids = [BOS_ID]
        spans: dict[str, tuple[int, int]] = {}
        for name in order:
            vals, _ = parts[name]
            token_ids = self.registry.get_config(name).token_ids
            assert token_ids is not None
            begin_id, placeholder_id, end_id = token_ids
            ids.append(begin_id)
            spans[name] = (len(ids), len(ids) + len(vals))
            ids.extend([placeholder_id] * len(vals))
            ids.append(end_id)

        input_ids = torch.tensor(ids, dtype=torch.long)
        masks, values, positions = {}, {}, {}
        for name in order:
            vals, pos = parts[name]
            start, stop = spans[name]
            m = torch.zeros(len(ids), dtype=torch.bool)
            m[start:stop] = True
            masks[name] = m
            values[name] = vals
            positions[name] = pos
        return (
            ObjectSeq(
                input_ids=input_ids,
                masks=masks,
                values=values,
                positions=positions,
                object_id=record["object_id"],
            ),
            meta,
        )

    @torch.no_grad()
    def generate(
        self,
        records: Any,
        targets: Sequence[str],
        given: Sequence[str] | None = None,
        *,
        overrides: Mapping[str, Any] | None = None,
        column_map: Mapping[str, str] | None = None,
        n: int = 1,
        temperature: float = 1.0,
        argmax: bool = False,
        seed: int = 0,
        wavelength_grids: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Sample complete target spans in physical units, conditioned only on ``given`` and overrides."""
        _validate_positive_int(n, "n")
        self.model.eval()

        target_names = _validate_modalities(targets, self.registry)
        if not target_names:
            raise ValueError("targets must contain at least one modality")
        cond_names = _validate_modalities(given, self.registry) if given is not None else []
        override_names = _validate_modalities(list(overrides.keys()), self.registry) if overrides else []
        if overridden_targets := set(override_names) & set(target_names):
            raise ValueError(f"cannot generate overridden targets {sorted(overridden_targets)}; "
                             "use them as conditioning modalities instead")
        for name in override_names:
            if name not in cond_names:
                cond_names.append(name)

        overlap = set(cond_names) & set(target_names)
        if overlap:
            raise ValueError(f"modalities cannot be in both given and targets: {sorted(overlap)}")
        if wavelength_grids:
            for name in _validate_modalities(list(wavelength_grids.keys()), self.registry):
                if self.registry.get_config(name).family != "spectrum":
                    raise ValueError(
                        f"wavelength_grids only supports spectrum modalities; {name!r} is not a spectrum"
                    )
                if name not in target_names:
                    raise ValueError(f"wavelength_grids key {name!r} is not in targets {target_names}")

        active = [
            *cond_names,
            *(
                t
                for t in target_names
                if not (wavelength_grids and t in wavelength_grids and self.registry.get_config(t).family == "spectrum")
            ),
        ]
        needed_keys = _needed_record_keys(self.registry, active)

        samples_out: dict[str, dict[str, dict[str, Any]]] = {}
        scalar_rows: list[dict[str, Any]] = []
        idx = 0

        for rec_chunk in _iter_record_chunks(
            records,
            config=self.config,
            column_map=column_map,
            needed_keys=needed_keys,
            chunk_size=16,
        ):
            for raw_rec in rec_chunk:
                rec = _apply_overrides(raw_rec, overrides, self.registry)
                oid = rec["object_id"]
                template, meta = self._build_generation_template(
                    rec,
                    cond_names,
                    target_names,
                    wavelength_grids=wavelength_grids,
                )
                gen = torch.Generator(device=self.device).manual_seed(seed + idx)
                idx += 1
                raw_samples = generate(
                    self.model,
                    template,
                    target_names,
                    n=n,
                    temperature=temperature,
                    argmax=argmax,
                    generator=gen,
                )

                obj_out: dict[str, dict[str, Any]] = {}
                for name in target_names:
                    mod = self.registry.get_config(name)
                    toks = raw_samples[name].detach().cpu().float()  # [n, T, D]
                    if mod.family == "image":
                        phys, bands = _unpatchify_to_physical_image(
                            toks,
                            mod,
                            spiral=self.config.spiral,
                            image_norm_divisor=self.config.image_norm_divisor,
                            image_shape=meta[name]["image_shape"],
                        )
                        entry: dict[str, Any] = {
                            "family": "image",
                            "values": phys.numpy(),  # [n, C, H, W]
                            "bands": bands,
                        }
                        if meta[name]["has_truth"]:
                            truth, _ = _unpatchify_to_physical_image(
                                template.values[name].float(),
                                mod,
                                spiral=self.config.spiral,
                                image_norm_divisor=self.config.image_norm_divisor,
                                image_shape=meta[name]["image_shape"],
                            )
                            entry["truth"] = truth.numpy()
                        obj_out[name] = entry
                    elif mod.family == "spectrum":
                        lam = meta[name]["lambda"]
                        phys = _unpatchify_to_physical_spectrum(
                            toks,
                            mod,
                            lam,
                            spectra_norm_divisor=self.config.spectra_norm_divisor,
                        )
                        entry = {
                            "family": "spectrum",
                            "values": phys.numpy(),  # [n, W]
                            "lambda": lam.numpy(),
                        }
                        if meta[name]["has_truth"]:
                            truth = _unpatchify_to_physical_spectrum(
                                template.values[name].float(),
                                mod,
                                lam,
                                spectra_norm_divisor=self.config.spectra_norm_divisor,
                            )
                            entry["truth"] = truth.numpy()
                        obj_out[name] = entry
                    elif name in self.model.categorical_names:
                        classes = toks[:, 0, :].argmax(dim=-1).numpy().astype(np.int64)
                        obj_out[name] = {"family": "scalar", "kind": "categorical", "values": classes}
                    else:
                        phys = scalar_inverse(name, toks[:, 0, :]).numpy()  # [n, D]
                        vals = phys[:, 0] if mod.input_size == 1 else phys
                        obj_out[name] = {"family": "scalar", "kind": "continuous", "values": vals}

                samples_out[oid] = obj_out
                scalar_targets = [t for t in target_names if self.registry.get_config(t).scalar]
                if scalar_targets:
                    for sample_i in range(n):
                        row: dict[str, Any] = {"object_id": oid, "sample_idx": sample_i}
                        for name in scalar_targets:
                            val = obj_out[name]["values"][sample_i]
                            row[name] = (
                                val.tolist()
                                if isinstance(val, np.ndarray)
                                else (int(val) if isinstance(val, np.integer) else float(val))
                            )
                        scalar_rows.append(row)

        if not samples_out:
            raise ValueError("no records provided")

        result: dict[str, Any] = {
            "samples": samples_out,
            "given": cond_names,
            "targets": target_names,
            "n": n,
        }
        if scalar_rows:
            result["scalar_rows"] = scalar_rows
        return result

    # ------------------------------------------------------------------
    # 4. embed
    # ------------------------------------------------------------------

    @torch.no_grad()
    def embed(
        self,
        records: Any,
        given: Sequence[str] | None = None,
        *,
        modality: str | None = None,
        query_modality: str | None = None,
        layer: str | int = "middle",
        pool: str | None = "mean",
        include_scalars: bool = False,
        overrides: Mapping[str, Any] | None = None,
        column_map: Mapping[str, str] | None = None,
        seq_len: int = 4096,
        batch_size: int = 8,
    ) -> dict[str, Any]:
        """Extract hidden-state representations (scalar-free by default)."""
        _validate_positive_int(batch_size, "batch_size")
        self.model.eval()

        explicit_given = _validate_modalities(given, self.registry) if given is not None else None
        override_names = _validate_modalities(list(overrides.keys()), self.registry) if overrides else []
        if modality is not None:
            _validate_modalities([modality], self.registry)
        if query_modality is not None:
            _validate_modalities([query_modality], self.registry)
            if modality is not None:
                raise ValueError("pass either modality or query_modality, not both")
        requested = set(explicit_given or ()) | set(override_names)
        if not include_scalars and any(self.registry.get_config(m).scalar for m in requested):
            raise ValueError("scalar embedding context requires include_scalars=True")
        if query_modality in requested:
            raise ValueError("query_modality cannot also be in the embedding context")
        if pool not in ("mean", "last", None, "none"):
            raise ValueError(f"unsupported pool {pool!r} (expected 'mean', 'last', or None)")

        layer_idx = _select_layer_index(layer, self.config.num_hidden_layers)

        active = (
            [*explicit_given, *override_names]
            if explicit_given is not None
            else [
                m
                for m in self.registry.names()
                if m != query_modality and (include_scalars or not self.registry.get_config(m).scalar)
            ]
        )
        needed_keys = _needed_record_keys(self.registry, active)

        features: list[np.ndarray] = []
        object_ids: list[str] = []

        for rec_chunk in _iter_record_chunks(
            records,
            config=self.config,
            column_map=column_map,
            needed_keys=needed_keys,
            chunk_size=batch_size,
        ):
            chunk: list[ObjectSeq] = []
            for raw_rec in rec_chunk:
                rec = _apply_overrides(raw_rec, overrides, self.registry)
                if explicit_given is not None:
                    cond = list(explicit_given)
                    for name in override_names:
                        if name not in cond:
                            cond.append(name)
                    missing = [m for m in cond if not _observed(self.registry.get_config(m), rec)]
                    if missing:
                        raise ValueError(
                            f"record {rec['object_id']!r} is missing requested modalities {missing}"
                        )
                else:
                    cond = [
                        name
                        for name in self.registry.names()
                        if name != query_modality
                        and (include_scalars or not self.registry.get_config(name).scalar)
                        and _observed(self.registry.get_config(name), rec)
                    ]
                if not cond and query_modality is None:
                    raise ValueError(f"record {rec['object_id']!r} has no modalities to embed")
                if modality is not None and modality not in cond:
                    raise ValueError(
                        f"record {rec['object_id']!r} has no {modality!r} span to pool"
                    )
                base_seq = (
                    self.sequencer.build(
                        rec,
                        modality_order=cond,
                        include_scalars=any(self.registry.get_config(m).scalar for m in cond),
                        only_modalities=cond,
                    )
                    if cond
                    else None
                )
                if query_modality is not None:
                    token_ids = self.registry.get_config(query_modality).token_ids
                    assert token_ids is not None
                    seq = _append_begin_token(base_seq, token_ids[0], rec["object_id"])
                else:
                    assert base_seq is not None
                    seq = base_seq
                chunk.append(seq)

            packed_rows, batch = self._collate_chunk(chunk, seq_len)
            out = self.model(**batch, compute_loss=False, output_hidden_states=True)
            hidden = out.hidden_states[layer_idx]  # [B, T, H]

            for b, row_objs in enumerate(packed_rows):
                pos = 0
                for obj in row_objs:
                    length = len(obj)
                    h_obj = hidden[b, pos : pos + length].float()
                    pos += length
                    object_ids.append(obj.object_id)

                    if query_modality is not None:
                        vec = h_obj[-1]
                        features.append(vec.cpu().numpy())
                        continue

                    if modality is not None:
                        sel = obj.masks[modality].to(h_obj.device)
                    else:
                        sel = torch.zeros(length, dtype=torch.bool, device=h_obj.device)
                        for m_mask in obj.masks.values():
                            sel |= m_mask.to(h_obj.device)
                    toks = h_obj[sel]
                    if pool == "mean":
                        features.append(toks.mean(dim=0).cpu().numpy())
                    elif pool == "last":
                        features.append(toks[-1].cpu().numpy())
                    else:
                        features.append(toks.cpu().numpy())

        if not object_ids:
            raise ValueError("no records provided")

        is_pooled = query_modality is not None or pool in ("mean", "last")
        embeddings: np.ndarray | list[np.ndarray] = (
            np.asarray(features, dtype=np.float32) if is_pooled else features
        )
        result: dict[str, Any] = {
            "object_ids": object_ids,
            "embeddings": embeddings,
            "layer_index": layer_idx,
            "hidden_size": self.config.hidden_size,
        }
        if is_pooled:
            assert isinstance(embeddings, np.ndarray)
            result["rows"] = [
                {"object_id": oid, "embedding": vec.tolist()}
                for oid, vec in zip(object_ids, embeddings, strict=True)
            ]
        return result

    # ------------------------------------------------------------------
    # 5. encode / decode (direct JetFormerFlow bijection)
    # ------------------------------------------------------------------

    def encode(
        self,
        records: Any,
        modality: str,
        *,
        column_map: Mapping[str, str] | None = None,
        grad: bool = False,
    ) -> list[dict[str, Any]]:
        """Map physical observations of a patch modality to JetFormerFlow latent ``z``."""
        self.model.eval()
        _validate_modalities([modality], self.registry)
        if modality not in self.model.flows:
            raise ValueError(
                f"modality {modality!r} has no JetFormerFlow (scalar modalities bypass the flow)"
            )

        mod = self.registry.get_config(modality)
        flow = self.model.flows[modality]
        needed_keys = _needed_record_keys(self.registry, [modality])
        out_list: list[dict[str, Any]] = []

        with torch.set_grad_enabled(grad):
            for rec_chunk in _iter_record_chunks(
                records,
                config=self.config,
                column_map=column_map,
                needed_keys=needed_keys,
                chunk_size=16,
            ):
                for rec in rec_chunk:
                    if not _observed(mod, rec):
                        raise ValueError(f"record {rec['object_id']!r} is missing {modality!r}")
                    seq = self.sequencer.build(
                        rec,
                        modality_order=[modality],
                        include_scalars=False,
                        only_modalities=[modality],
                    )
                    vals = seq.values[modality].to(self.device)
                    pos = seq.positions[modality].to(self.device)
                    obj_ids = torch.zeros(len(vals), device=self.device, dtype=torch.long)
                    z, logdet = flow(vals, pos, obj_ids, reverse=False)
                    meta: dict[str, Any]
                    if mod.family == "image":
                        meta = {"bands": _image_bands(mod), "image_shape": seq.image_shapes[modality]}
                    else:
                        meta = {
                            "lambda": torch.as_tensor(
                                rec[mod.record_keys[0]]["lambda"], dtype=torch.float32
                            )
                        }
                    out_list.append(
                        {
                            "object_id": rec["object_id"],
                            "z": z,
                            "logdet": logdet,
                            "positions": pos,
                            "meta": meta,
                        }
                    )
        if not out_list:
            raise ValueError("no records provided")
        return out_list

    def decode(
        self,
        z: torch.Tensor,
        modality: str,
        *,
        positions: torch.Tensor | None = None,
        meta: Mapping[str, Any] | None = None,
        grad: bool = False,
    ) -> torch.Tensor:
        """Decode ``[T, D]`` or ``[B, T, D]`` latents to preprocessed flux in physical units.

        For SDSS, pass the original wavelength grid in ``meta['lambda']``.
        For rectangular images, pass ``meta['image_shape']`` from :meth:`encode`.
        Cropped, clamped or noise-filled measurements cannot be recovered.
        """
        self.model.eval()
        _validate_modalities([modality], self.registry)
        if modality not in self.model.flows:
            raise ValueError(
                f"modality {modality!r} has no JetFormerFlow (scalar modalities bypass the flow)"
            )
        mod = self.registry.get_config(modality)
        flow = self.model.flows[modality]

        single = z.ndim == 2
        with torch.set_grad_enabled(grad):
            z_batch = z.unsqueeze(0) if single else z
            if z_batch.ndim != 3 or z_batch.shape[-1] != mod.input_size:
                raise ValueError(
                    f"expected z shaped [T, {mod.input_size}] or [B, T, {mod.input_size}], "
                    f"got {tuple(z.shape)}"
                )
            batch_n, length, _ = z_batch.shape

            lam = None
            if mod.family == "spectrum":
                if mod.source == "sdss" and (meta is None or meta.get("lambda") is None):
                    raise ValueError("SDSS decode requires the original meta['lambda'] wavelength grid")
                grid = meta["lambda"] if meta and meta.get("lambda") is not None else _default_spectrum_grid(mod)
                lam = torch.as_tensor(grid, dtype=torch.float32, device=self.device)
                if lam.ndim != 1 or (len(lam) + mod.patch_size - 1) // mod.patch_size != length:
                    raise ValueError("wavelength grid does not match the latent span length")

            if positions is not None:
                pos = positions.to(self.device)
                expected_single = (length,) if mod.pos_type == "index" else (length, mod.pos_input_size)
                expected_batched = (batch_n, *expected_single)
                if pos.shape == expected_single:
                    pos_flat = pos.repeat(batch_n) if pos.ndim == 1 else pos.repeat(batch_n, 1)
                elif pos.shape == expected_batched:
                    pos_flat = pos.reshape(batch_n * length, *expected_single[1:])
                else:
                    raise ValueError(
                        f"expected positions shaped {expected_single} or {expected_batched}, "
                        f"got {tuple(pos.shape)}"
                    )
            elif lam is not None:
                _, lam_mean = patchify_spectrum(torch.zeros_like(lam), lam, mod.patch_size)
                pos_flat = normalize_wavelength(lam_mean).unsqueeze(-1).repeat(batch_n, 1)
            else:
                pos_flat = torch.arange(length, device=self.device, dtype=torch.long).repeat(batch_n)

            toks, _ = flow(
                z_batch.reshape(batch_n * length, -1).to(self.device),
                pos_flat,
                torch.arange(batch_n, device=self.device).repeat_interleave(length),
                reverse=True,
            )
            toks = toks.reshape(batch_n, length, -1).float()
            if mod.family == "image":
                phys, _ = _unpatchify_to_physical_image(
                    toks,
                    mod,
                    spiral=self.config.spiral,
                    image_norm_divisor=self.config.image_norm_divisor,
                    image_shape=meta.get("image_shape") if meta else None,
                )
            else:
                assert lam is not None
                phys = _unpatchify_to_physical_spectrum(
                    toks,
                    mod,
                    lam,
                    spectra_norm_divisor=self.config.spectra_norm_divisor,
                )
            return phys[0] if single else phys


# ---------------------------------------------------------------------------
# Artifact writers (used by CLI and Python callers alike)
# ---------------------------------------------------------------------------


def save_generation_outputs(
    result: Mapping[str, Any],
    out_dir: str | Path,
    *,
    plot: bool = False,
) -> dict[str, Any]:
    """Write ``generate()`` outputs to ``samples.npz`` (+ optional Parquet & PNGs)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, Any] = {}
    manifest: dict[str, Any] = {
        "given": list(result["given"]),
        "targets": list(result["targets"]),
        "n": int(result["n"]),
        "objects": {},
    }
    plots: dict[str, str] = {}

    for i, (oid, target_map) in enumerate(result["samples"].items()):
        obj_meta: dict[str, Any] = {}
        for j, (name, entry) in enumerate(target_map.items()):
            key = f"obj_{i}_mod_{j}"
            arrays[key] = np.asarray(entry["values"])
            item_meta: dict[str, Any] = {"family": entry["family"], "npz_key": key}
            if "bands" in entry:
                item_meta["bands"] = list(entry["bands"])
            if "lambda" in entry:
                lam_key = f"{key}__lambda"
                arrays[lam_key] = np.asarray(entry["lambda"])
                item_meta["lambda_key"] = lam_key
            if "truth" in entry:
                truth_key = f"{key}__truth"
                arrays[truth_key] = np.asarray(entry["truth"])
                item_meta["truth_key"] = truth_key
            obj_meta[name] = item_meta

            if plot and entry["family"] == "image":
                png = out / f"{key}.png"
                save_image_png(
                    entry["values"],
                    png,
                    f"{name} ({oid})",
                    truth=entry.get("truth"),
                )
                plots[f"{oid}/{name}"] = str(png)
            elif plot and entry["family"] == "spectrum":
                png = out / f"{key}.png"
                save_spectra_png(
                    entry["values"],
                    entry["lambda"],
                    png,
                    f"{name} ({oid})",
                    truth=entry.get("truth"),
                )
                plots[f"{oid}/{name}"] = str(png)
        manifest["objects"][oid] = obj_meta

    npz_path = out / "samples.npz"
    np.savez(npz_path, **arrays)
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    written: dict[str, Any] = {
        "npz": str(npz_path),
        "manifest": str(manifest_path),
    }
    if "scalar_rows" in result:
        pq_path = save_table_parquet(result["scalar_rows"], out / "scalars.parquet")
        written["scalars_parquet"] = str(pq_path)
    if plots:
        written["plots"] = plots
    return written
