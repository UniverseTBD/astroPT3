"""The held-out sample is independent of training settings and DP sharding."""

import json
from pathlib import Path

import pytest
import torch
import yaml
from astropt3.data import validation_panel as panel
from astropt3.data.nanotron_loader import hf_config_from_modalities
from legacy_fixture import make_record


@pytest.fixture(autouse=True)
def _default_panel(monkeypatch):
    monkeypatch.delenv("ASTROPT3_VALIDATION_CATALOGS", raising=False)


@pytest.fixture
def panel_config():
    config_path = Path(__file__).parents[1] / "configs/nanotron/astropt3-85m.yaml"
    recipe = yaml.safe_load(config_path.read_text())
    return hf_config_from_modalities(recipe["model"]["model_config"]["modalities"])


@pytest.mark.parametrize("mixed", [False, True])
def test_euclid_validation_packs_active_bands_and_replays_across_shards(monkeypatch, mixed):
    recipe = yaml.safe_load((Path(__file__).parents[1] / "configs/nanotron/astropt3-15m.yaml").read_text())
    modalities = recipe["model"]["model_config"]["modalities"] if mixed else []
    modalities.append({
        "name": "euclid_vis", "family": "image", "source": "euclid", "band": "euclid-vis",
        "record_keys": ["mer"], "input_size": 64, "patch_size": 8, "max_positions": 144,
    })
    config = hf_config_from_modalities(modalities)
    seen = []

    def draws(self, *, seed, rank, worker_id, rows_per_draw):
        assert self.spec["split"] == "validation" and seed == panel.PANEL_SEED
        anchor = self.spec["anchors"][0]
        seen.append(anchor["name"])
        if anchor["name"] == "euclid":
            assert rows_per_draw == (2 if mixed else 16)
            assert anchor["record_key"] == "mer"
            assert anchor["mosaic"]["bands"] == ["euclid-vis"]
            image = {"band": ["euclid-vis"], "flux": torch.ones(1, 96, 96)}
            yield 0, [{"object_id": f"euclid:{i}", "mer": image} for i in range(16)]
        elif anchor["name"] == "hsc":
            image = {"band": [f"hsc-{b}" for b in "grizy"], "flux": torch.ones(5, 160, 160)}
            yield 0, [{"object_id": "hsc:1", "source_ids": {"hsc": "1"}, "hsc_image": image}]
        else:
            yield 0, [make_record(i, image_only_fraction=1.0) for i in range(16)]

    monkeypatch.setattr(panel.CatalogStream, "draws", draws)
    ids, shards = panel.load_validation_panel(config, 16, 2048, 2, 2)
    assert seen == (["legacy", "hsc", "euclid"] if mixed else ["euclid"])
    assert len(ids) == 16
    expected = 2 if mixed else 16
    assert ids[-expected:] == [f"euclid:{i}" for i in range(expected)]
    assert sum(len(batch["euclid_vis_values"]) for shard in shards for batch in shard) == expected * 144
    assert panel.load_validation_panel(config, 16, 2048, 1, 1)[0] == ids


def test_independent_surveys_can_reuse_image_key(monkeypatch, panel_config):
    spectra = next(m for m in panel_config.modalities if m["name"] == "spectra")
    config = hf_config_from_modalities([spectra, {
        "name": "euclid_vis", "family": "image", "source": "euclid", "band": "euclid-vis",
        "record_keys": ["image"], "input_size": 64, "patch_size": 8, "max_positions": 144,
    }])

    def draws(self, **kwargs):
        if self.spec["anchors"][0]["name"] == "euclid":
            yield 0, [{"object_id": "euclid:1", "image": {"band": ["euclid-vis"], "flux": torch.ones(1, 96, 96)}}]
        else:
            yield 0, [make_record(3, image_only_fraction=0.)]  # DESI + Legacy under "image"

    monkeypatch.setattr(panel.CatalogStream, "draws", draws)
    ids, shards = panel.load_validation_panel(config, 2, 1024, 1, 1)
    assert len(ids) == 2 and ids[-1] == "euclid:1"
    assert shards[0][0]["euclid_vis_values"].shape == (144, 64)
    assert len(shards[0][0]["spectra_values"]) > 0


def test_validation_catalog_override_rejects_training_split(tmp_path, monkeypatch, panel_config):
    path = tmp_path / "train.yaml"
    path.write_text("split: train\n")
    monkeypatch.setenv("ASTROPT3_VALIDATION_CATALOGS", str(path))
    with pytest.raises(ValueError, match="split: validation"):
        panel.load_validation_panel(panel_config, 16, 2048, 2, 1)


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

    for name in ("legacy_north_g", "spectra", "photometry"):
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


@pytest.mark.parametrize("with_hsc", [True, False])
def test_validation_panel_hsc_quota(monkeypatch, panel_config, with_hsc):
    seen_anchors = []

    def record(i, source="legacy", **partner_ids):
        row = make_record(i, image_only_fraction=1.0)
        row.update(object_id=f"{source}:{i}", source_ids={source: str(i), **partner_ids})
        if source == "hsc":
            flux = torch.as_tensor(row["image"]["flux"][:1]).expand(5, -1, -1)
            row["hsc_image"] = {"flux": flux, "band": [f"hsc-{band}" for band in "grizy"]}
        return row

    primary = [record(i, desi="shared") for i in range(8)]
    primary[6]["source_ids"]["hsc"] = "6"

    def draws(self, *, seed, rank, worker_id, rows_per_draw):
        anchors = [a["name"] for a in self.spec["anchors"]]
        seen_anchors.append(anchors)
        assert self.spec["split"] == "validation"
        assert (seed, rank, worker_id) == (panel.PANEL_SEED, 0, 0)
        if anchors == ["hsc"]:
            assert rows_per_draw == 512
            assert {c["name"] for c in self.spec["catalogs"]} == {
                "legacy", "legacy_south", "desi", "sdss", "galaxies", "provabgs",
            }
            # Skip the partner-only row and the repeat, but not the shared DESI match.
            yield 0, [record(8), record(6, "hsc"), record(9, "hsc", desi="shared")]
        else:
            assert rows_per_draw == 32
            yield 0, primary

    monkeypatch.setattr(panel.CatalogStream, "draws", draws)
    if not with_hsc:
        panel_config = hf_config_from_modalities([m for m in panel_config.modalities if m.get("source") != "hsc"])
    ids, shards = panel.load_validation_panel(panel_config, 8, 2048, 2, 1)
    primary_ids = [row["object_id"] for row in primary]
    assert ids == (primary_ids[:7] + ["hsc:9"] if with_hsc else primary_ids)
    assert seen_anchors == ([["legacy", "legacy_south"], ["hsc"]] if with_hsc else [["legacy", "legacy_south"]])
    if with_hsc:
        assert sum(batch["hsc_g_values"].shape[0] for batch in shards[0]) == 144


@pytest.mark.parametrize(("objects", "expected_rows"), [(256, 32), (512, 64), (1024, 128), (2048, 128)])
def test_validation_panel_scales_rows_per_draw(monkeypatch, panel_config, objects, expected_rows):
    seen = []

    class _Stop(Exception):
        pass

    def draws(self, *, seed, rank, worker_id, rows_per_draw):
        seen.append(rows_per_draw)
        raise _Stop
        yield

    monkeypatch.setattr(panel.CatalogStream, "draws", draws)
    with pytest.raises(_Stop):
        panel.load_validation_panel(panel_config, objects, 2048, 2, 1)
    assert seen == [expected_rows]


def test_hsc_anchor_spec_strips_anchor_only_fields(panel_config):
    spec = yaml.safe_load(Path(panel.__file__).with_name("validation_catalogs.yaml").read_text())
    spec["anchors"][0]["group_order"] = 7
    hsc_spec = panel._hsc_anchor_spec(spec)
    assert hsc_spec is not None
    assert all("draw_weight" not in cat and "group_order" not in cat for cat in hsc_spec["catalogs"])
    panel.CatalogStream(hsc_spec, panel_config)
