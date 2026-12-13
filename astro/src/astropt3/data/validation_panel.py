"""A replayable held-out panel; only its ID manifest is written to disk."""

import json
import os
import time
from contextlib import closing
from itertools import islice
from pathlib import Path

import yaml

from .catalog_stream import CatalogStream
from .nanotron_loader import _retryable, flatten_packed_batch, hf_config_from_modalities
from .packing import ObjectSequencer, PackedCollator

PANEL_FILENAME = "validation-panel.json"
PANEL_SEED = 76
_ROWS_PER_DRAW = 128
# Few full replays: the other ranks wait at most 30 minutes for rank zero.
_RETRIES = 2


def _hsc_anchor_spec(spec):
    """Derive an HSC-anchored spec from ``validation_catalogs.yaml`` keeping all partners."""
    hsc = next((c for c in spec["catalogs"] if c["name"] == "hsc"), None)
    if hsc is None:
        return None
    anchors = [{k: v for k, v in a.items() if k not in ("draw_weight", "group_order")} for a in spec["anchors"]]
    partners = [c for c in spec["catalogs"] if c["name"] != "hsc"]
    return {**spec, "anchors": [{**hsc, "draw_weight": 1}], "catalogs": [*anchors, *partners]}


def _survey_streams(config, objects):
    """Build the fixed Hub draws, with cumulative targets for each anchor mix."""
    spec = yaml.safe_load(Path(__file__).with_name("validation_catalogs.yaml").read_text())
    registry = config.modality_registry()
    has_hsc = any(registry.get_config(name).source == "hsc" for name in registry.names())
    hsc_objects = min(_ROWS_PER_DRAW, objects // 8) if has_hsc else 0
    # Cap rows/draw on small panels (e.g. 256 -> 32) so they still span ~7 sky tiles, while 1024 keeps 128.
    main_rows = min(_ROWS_PER_DRAW, max(32, (objects - hsc_objects) // 7))
    if hsc_objects and (hsc_spec := _hsc_anchor_spec(spec)) is not None:
        return [
            (CatalogStream(spec, config), objects - hsc_objects, main_rows, None),
            # Outer joins emit unmatched partner rows inside HSC pixels; keep only rows with HSC imagery.
            (CatalogStream(hsc_spec, config), objects, _ROWS_PER_DRAW * 4, hsc_spec["anchors"][0]["record_key"]),
        ]
    return [(CatalogStream(spec, config), objects, main_rows, None)]


def _panel_streams(config, objects):
    """Validate each independent source against the modalities it supplies."""
    if path := os.environ.get("ASTROPT3_VALIDATION_CATALOGS"):
        spec = yaml.safe_load(Path(path).read_text())
        if not isinstance(spec, dict) or spec.get("split") != "validation":
            raise ValueError("ASTROPT3_VALIDATION_CATALOGS requires split: validation")
        return [(CatalogStream(spec, config), objects, min(_ROWS_PER_DRAW, objects), None)]

    euclid, other = [], []
    for mod in config.modalities:
        if mod["family"] == "image" and mod["source"] == "roman":
            raise ValueError("Roman validation requires a held-out catalog spec in ASTROPT3_VALIDATION_CATALOGS")
        if mod["family"] == "image" and mod["source"] == "euclid":
            euclid.append(mod)
        else:
            other.append(mod)
    if not euclid:
        return _survey_streams(config, objects)

    # Read Euclid independently so its footprint cannot change the Hub crossmatches.
    quota = min(_ROWS_PER_DRAW, max(1, objects // 8)) if other else objects
    streams = _survey_streams(hf_config_from_modalities(other), objects - quota) if objects > quota else []
    spec = yaml.safe_load(Path(__file__).with_name("validation_euclid.yaml").read_text())
    anchor = spec["anchors"][0]
    anchor["record_key"] = euclid[0]["record_keys"][0]
    anchor["mosaic"]["bands"] = list(dict.fromkeys(mod["band"] for mod in euclid))
    stream = CatalogStream(spec, hf_config_from_modalities(euclid))
    streams.append((stream, objects, min(_ROWS_PER_DRAW, quota), None))
    return streams


def load_validation_panel(model_config, objects, seq_len, batch_size, dp_size):
    """Load one fixed sample and pack all rows, including the last partial batch."""
    config = hf_config_from_modalities(
        model_config.modalities,
        spiral=model_config.spiral,
        image_norm_divisor=model_config.image_norm_divisor,
        spectra_norm_divisor=model_config.spectra_norm_divisor,
    )
    streams = _panel_streams(config, objects)
    sequencer = ObjectSequencer(config)
    panel = {}
    for attempt in range(_RETRIES + 1):
        panel.clear()
        seen_hsc_ids = set()
        try:
            for stream, target, draw_rows, require_key in streams:
                # Bound the scan if the footprint is sparse or objects repeat across draws.
                limit = max(target - len(panel), 1)
                with closing(stream.draws(seed=PANEL_SEED, rank=0, worker_id=0, rows_per_draw=draw_rows)) as draws:
                    for _, records in islice(draws, limit):
                        for record in records:
                            hsc_id = (record.get("source_ids") or {}).get("hsc")
                            if require_key and (record.get(require_key) is None or hsc_id in seen_hsc_ids):
                                continue
                            object_id = record["object_id"]
                            if object_id in panel:
                                continue
                            # Independent draws can reuse a record key for different surveys.
                            panel[object_id] = sequencer.build(
                                record, epoch=PANEL_SEED, only_modalities=stream.modality_names
                            )
                            if hsc_id is not None:
                                seen_hsc_ids.add(hsc_id)
                            if len(panel) == target:
                                break
                        if len(panel) == target:
                            break
                if len(panel) != target:
                    break
            break
        except Exception as error:
            # A fresh stream replays the same draws from the start; the manifest catches drift.
            if attempt == _RETRIES or not _retryable(error):
                raise
            time.sleep(5 * 2**attempt)
    if len(panel) != objects:
        raise ValueError(f"Validation panel found only {len(panel)} of {objects} unique objects")

    rows = PackedCollator(config, seq_len).pack_rows(list(panel.values()))
    shards = []
    for rank in range(dp_size):
        local_rows = rows[rank::dp_size]
        batches = []
        for start in range(0, len(local_rows), batch_size):
            batch_rows = local_rows[start:start + batch_size]
            length = max(sum(map(len, row)) for row in batch_rows)
            packed = PackedCollator(config, length).collate_rows(batch_rows)
            batches.append(flatten_packed_batch(packed, config, length))
        shards.append(batches)
    return list(panel), shards


def save_validation_manifest(path, object_ids, *, reference=None):
    """Fail on changed membership/order rather than comparing different panels."""
    manifest = {"seed": PANEL_SEED, "object_ids": object_ids}
    for existing in (reference, path if path.exists() else None):
        if existing is None:
            continue
        try:
            previous = json.loads(existing.read_text())
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot read validation panel manifest {existing}") from error
        if previous != manifest:
            raise ValueError(f"Validation panel does not match {existing}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(path)
