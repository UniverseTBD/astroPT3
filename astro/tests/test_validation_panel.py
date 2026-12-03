"""The held-out sample is independent of training settings and DP sharding."""

import json
from pathlib import Path

import pytest
import torch
import yaml
from astropt3.data import validation_panel as panel
from astropt3.data.nanotron_loader import hf_config_from_modalities
from legacy_fixture import make_record


@pytest.fixture
def panel_config():
    config_path = Path(__file__).parents[1] / "configs/nanotron/astropt3-85m.yaml"
    recipe = yaml.safe_load(config_path.read_text())
    return hf_config_from_modalities(recipe["model"]["model_config"]["modalities"])


def test_validation_panel_replays_and_keeps_every_target(monkeypatch, tmp_path, panel_config):
    records = [make_record(i, image_only_fraction=0.0) for i in range(3)]
    closed = []

    def draws(self, *, seed, rank, worker_id, rows_per_draw):
        assert self.spec["split"] == "validation"
        assert (seed, rank, worker_id) == (panel.PANEL_SEED, 0, 0)
        assert rows_per_draw > 1
        try:
            yield 9, records[:2]
            yield 42, records[1:]
            pytest.fail("read beyond the fixed panel")
        finally:
            closed.append(True)

    monkeypatch.setattr(panel.CatalogStream, "draws", draws)
    ids, shards = panel.load_validation_panel(panel_config, 3, 640, 2, 1)
    other_ids, other_shards = panel.load_validation_panel(panel_config, 3, 640, 1, 4)
    assert ids == other_ids == [record["object_id"] for record in records]
    assert closed == [True, True]
    assert [batch["input_ids"].shape[0] for batch in shards[0]] == [2, 1]
    assert [len(shard) for shard in other_shards] == [1, 1, 1, 0]
    def values(by_rank, name):
        return torch.cat([batch[f"{name}_values"] for shard in by_rank for batch in shard])

    for name in ("legacy_north_g", "spectra", "ebv"):
        torch.testing.assert_close(values(shards, name), values(other_shards, name), rtol=0, atol=0)
        assert values(shards, name).shape[0] > 0
    for row_idx, shard in enumerate(other_shards[:3]):
        longer = shards[0][row_idx // 2]["input_ids"][row_idx % 2]
        shorter = shard[0]["input_ids"][0]
        torch.testing.assert_close(longer[:len(shorter)], shorter)

    reference = tmp_path / "first" / panel.PANEL_FILENAME
    destination = tmp_path / "later" / panel.PANEL_FILENAME
    panel.save_validation_manifest(reference, ids)
    panel.save_validation_manifest(destination, ids, reference=reference)
    assert json.loads(destination.read_text()) == {"seed": panel.PANEL_SEED, "object_ids": ids}
    with pytest.raises(ValueError, match="does not match"):
        panel.save_validation_manifest(destination, ids[::-1], reference=reference)


def test_validation_panel_replays_after_transport_error(monkeypatch, panel_config):
    records = [make_record(i) for i in range(2)]
    errors = [OSError("connection reset"), ValueError("bad row")]

    def draws(self, **kwargs):
        yield 0, records[:1]
        if errors:
            raise errors.pop(0)
        yield 1, records[1:]

    monkeypatch.setattr(panel.CatalogStream, "draws", draws)
    monkeypatch.setattr(panel.time, "sleep", lambda seconds: None)
    with pytest.raises(ValueError, match="bad row"):  # replays the OSError, not a decode error
        panel.load_validation_panel(panel_config, 2, 640, 1, 1)
    ids, _ = panel.load_validation_panel(panel_config, 2, 640, 1, 1)
    assert ids == [record["object_id"] for record in records]


def test_validation_panel_fails_if_too_few_unique_objects(monkeypatch, panel_config):
    def draws(self, **kwargs):
        for epoch in range(2):
            yield epoch, [make_record(0)]

    monkeypatch.setattr(panel.CatalogStream, "draws", draws)
    with pytest.raises(ValueError, match="only 1 of 2 unique objects"):
        panel.load_validation_panel(panel_config, 2, 640, 1, 1)


def test_validation_panel_includes_hsc_anchor_draw_and_deduplicates_sources(monkeypatch, panel_config):
    seen_anchors = []

    def draws(self, *, seed, rank, worker_id, rows_per_draw):
        anchor_names = [a["name"] for a in self.spec["anchors"]]
        partner_names = [c["name"] for c in self.spec["catalogs"]]
        seen_anchors.append((anchor_names, partner_names))
        assert self.spec["split"] == "validation"
        assert (seed, rank, worker_id) == (panel.PANEL_SEED, 0, 0)
        if anchor_names == ["hsc"]:
            # First record lacks HSC imagery (outer-join partner-only row); second duplicates a south object
            # via shared source_ids["hsc"]; third is a unique HSC object.
            no_hsc = make_record(5, image_only_fraction=0.0)
            no_hsc["object_id"] = "legacy_south:no_hsc"
            no_hsc["source_ids"] = {"legacy_south": "no_hsc"}
            no_hsc.pop("hsc_image", None)
            dup = make_record(6, image_only_fraction=0.0)
            dup["object_id"] = "hsc:h6"
            dup["source_ids"] = {"hsc": "h6", "legacy_south": "s6"}
            dup["hsc_image"] = {"flux": torch.ones((5, 96, 96)), "band": ["hsc-g", "hsc-r", "hsc-i", "hsc-z", "hsc-y"]}
            fresh = make_record(7, image_only_fraction=0.0)
            fresh["object_id"] = "hsc:h7"
            fresh["source_ids"] = {"hsc": "h7", "legacy_south": "s7"}
            fresh["hsc_image"] = {"flux": torch.ones((5, 96, 96)), "band": ["hsc-g", "hsc-r", "hsc-i", "hsc-z", "hsc-y"]}
            yield 0, [no_hsc, dup, fresh]
            return
        primary = []
        for i in range(7):
            rec = make_record(i, image_only_fraction=0.0)
            rec["object_id"] = f"legacy_south:s{i}"
            rec["source_ids"] = {"legacy_south": f"s{i}", **({"hsc": "h6"} if i == 6 else {})}
            primary.append(rec)
        yield 0, primary

    monkeypatch.setattr(panel.CatalogStream, "draws", draws)
    ids, _ = panel.load_validation_panel(panel_config, 8, 2048, 2, 1)
    assert len(ids) == 8
    assert ids[-1] == "hsc:h7"
    assert "hsc:h6" not in ids
    assert "legacy_south:no_hsc" not in ids
    assert seen_anchors[0][0] == ["legacy", "legacy_south"]
    assert seen_anchors[1][0] == ["hsc"]
    assert {"legacy", "legacy_south", "desi", "sdss", "galaxies", "provabgs"} <= set(seen_anchors[1][1])

    # Models without HSC modalities skip the dedicated HSC draw.
    seen_anchors.clear()
    no_hsc = hf_config_from_modalities([m for m in panel_config.modalities if m.get("source") != "hsc"])
    def north_draws(self, **kwargs):
        seen_anchors.append([a["name"] for a in self.spec["anchors"]])
        yield 0, [make_record(i, image_only_fraction=0.0) for i in range(8)]
    monkeypatch.setattr(panel.CatalogStream, "draws", north_draws)
    ids_no_hsc, _ = panel.load_validation_panel(no_hsc, 8, 640, 2, 1)
    assert len(ids_no_hsc) == 8
    assert seen_anchors == [["legacy", "legacy_south"]]
