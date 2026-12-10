"""Keep every shipped training YAML on the current modality and catalog recipe."""

from pathlib import Path

import pytest
import yaml

from astropt3.configuration_astropt3 import (
    DEFAULT_MODALITIES,
    LEGACY_SOUTH_MODALITIES,
    AstroPT3Config,
)
from astropt3.data.catalog_stream import CatalogStream
from astropt3.modalities import ModalityRegistry

ASTRO_DIR = Path(__file__).resolve().parents[1]
CONTROL = ASTRO_DIR / "configs/controls/astropt3-70m-north.yaml"
CONFIGS = sorted((ASTRO_DIR / "configs/nanotron").glob("*.yaml"))


@pytest.mark.parametrize("backend", ["hf", "nanotron"])
@pytest.mark.parametrize(("overrides", "message"), [
    ({"band": "des-r"}, "legacy_north_g.*legacy_north.*des-g"),
    ({"source": "legacy_south"}, "legacy_north_g.*legacy_north.*des-g"),
    ({"record_keys": [""]}, "nonempty record key"),
])
def test_invalid_fixed_band_config_is_rejected(backend, overrides, message):
    config_cls = AstroPT3Config if backend == "hf" else pytest.importorskip("nanotron.config").AstroPT3Config
    modality = {**DEFAULT_MODALITIES[0], **overrides}
    with pytest.raises(ValueError, match=message):
        config_cls(modalities=[modality], vocab_size=256)


def test_catalog_cannot_feed_south_flux_to_north_marker():
    recipe = yaml.safe_load((ASTRO_DIR / "configs/nanotron/astropt3-85m.yaml").read_text())
    spec = recipe["data_stages"][0]["data"]["dataset"]["catalog_stream"]
    modality = {**DEFAULT_MODALITIES[0], "record_keys": ["legacy_south_image"]}
    with pytest.raises(ValueError, match="legacy_north_g.*source disagrees with its image decoder"):
        CatalogStream(spec, AstroPT3Config(modalities=[modality]))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: str(path.relative_to(ASTRO_DIR)))
def test_yaml_uses_current_modalities(path):
    control = yaml.safe_load(CONTROL.read_text())
    expected = control["model"]["model_config"]["modalities"]
    images = {m["name"]: m for m in expected if m["family"] == "image"}
    assert set(images) == {
        "legacy_north_g", "legacy_north_r", "legacy_north_z",
        "hsc_g", "hsc_r", "hsc_i", "hsc_z", "hsc_y", "galaxies",
    }
    rgb = images["galaxies"]
    assert rgb["image_format"] == "rgb" and "band" not in rgb
    assert rgb["token_ids"] == [23, 24, 25]
    assert (rgb["input_size"], rgb["patch_size"], rgb["max_positions"], rgb["image_resize"]) == (48, 4, 576, 96)
    assert rgb["pre_flow_noise_max"] == 0.20
    spectra = {m["name"]: m for m in expected if m["family"] == "spectrum"}
    assert set(spectra) == {"spectra", "sdss_spectra"}
    for spec_mod in spectra.values():
        assert (spec_mod["input_size"], spec_mod["patch_size"], spec_mod["max_positions"]) == (64, 64, 256)
    raw = yaml.safe_load(path.read_text())
    assert Path(raw["checkpoints"]["checkpoints_path"]).name == f"{path.stem}-dual-anchor"
    model = raw["model"]["model_config"]
    assert {
        m["name"]: m.get("pre_flow_noise_max")
        for m in model["modalities"]
        if m["name"] == "galaxies"
    } == {"galaxies": 0.20}
    # Noise amplitude is a training setting, not part of the data contract.
    expected_definitions = [
        {key: value for key, value in m.items() if key != "pre_flow_noise_max"}
        for m in expected
    ]
    definitions = [
        {key: value for key, value in m.items() if key != "pre_flow_noise_max"}
        for m in model["modalities"]
    ]
    assert len(definitions) == 55
    assert {"gz10_label", "gz10_images", "ebv", "legacy_south_ebv"}.isdisjoint(
        m["name"] for m in definitions
    )
    assert definitions[: len(expected_definitions)] == expected_definitions
    south = definitions[len(expected) :]
    assert ModalityRegistry(south[: len(LEGACY_SOUTH_MODALITIES)]).to_list() == (
        ModalityRegistry(LEGACY_SOUTH_MODALITIES).to_list()
    )
    assert [(m["name"], m["source"], m["record_keys"]) for m in south[len(LEGACY_SOUTH_MODALITIES) :]] == [
        ("legacy_south_photometry", "legacy_south", [f"legacy_south_flux_{band}" for band in "griz"]),
    ]
    assert model["vocab_size"] == control["model"]["model_config"]["vocab_size"] == 256
    assert model["vocab_size"] % raw["parallelism"]["tp"] == 0
    config = AstroPT3Config(**model)
    # Each record can carry at most one Legacy anchor's bands and scalars.
    for absent in ({"legacy_north", "legacy"}, {"legacy_south"}):
        worst_case = 1 + sum(m["max_positions"] + 2 for m in model["modalities"] if m["source"] not in absent)
        assert worst_case <= raw["tokens"]["sequence_length"]
    original = control["data_stages"][0]["data"]["dataset"]["catalog_stream"]
    assert original["split"] == "train"
    assert "gz10" not in {catalog["name"] for catalog in original["catalogs"]}
    sdss = next(catalog for catalog in original["catalogs"] if catalog["name"] == "sdss")
    assert sdss["repo"] == "UniverseTBD/mmu_sdss_dr17@091f56aa923837b7672586f6076fda490a6062dc"
    desi = next(catalog for catalog in original["catalogs"] if catalog["name"] == "desi")
    assert desi["repo"] == "hugging-science/mmu_desi_DR1@561be75c6fa84104205962a18034a8d53124fecf"
    # DR1's boolean ZWARN is inverted (True when bits == 0); Z must gate on raw ZWARN_BITS.
    assert desi["scalar_columns"] == {"Z": "Z", "ZWARN": "ZWARN_BITS"}
    val_spec = yaml.safe_load((ASTRO_DIR / "src/astropt3/data/validation_catalogs.yaml").read_text())
    val_desi = next(catalog for catalog in val_spec["catalogs"] if catalog["name"] == "desi")
    assert val_desi == desi
    assert {"ebv", "legacy_south_ebv"}.isdisjoint(
        key for anchor in val_spec["anchors"] for key in anchor["scalar_columns"]
    )
    val_north = next(anchor for anchor in val_spec["anchors"] if anchor["name"] == "legacy")
    for stage in raw["data_stages"]:
        stream = stage["data"]["dataset"]["catalog_stream"]
        north, south = stream["anchors"]
        assert "ebv" not in north["scalar_columns"]
        assert "legacy_south_ebv" not in south["scalar_columns"]
        assert north["repo"] == (
            "hugging-science/MMU_LegacySurvey_North_DR11@64525cfa0ae4716417125c137080d97e3386c241"
        )
        assert north["group_order"] == 7 and "group_order" not in south
        assert val_north == {k: v for k, v in north.items() if k != "group_order"} | {"draw_weight": 1}
        assert [{**north, "draw_weight": 1}] == original["anchors"] and north["draw_weight"] == 2
        assert south["draw_weight"] == 3 and south["record_key"] == "legacy_south_image"
        assert stream == {**original, "anchors": [north, south]}
        CatalogStream(stream, config)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_recipes_share_alpha_noise_and_validation_panel(path):
    raw = yaml.safe_load(path.read_text())
    model = raw["model"]["model_config"]
    config = AstroPT3Config(**model)
    assert (config.jetformer_noise_max, config.jetformer_noise_min) == (0.1, 0.0)
    assert {
        m["name"]: m["pre_flow_noise_max"]
        for m in model["modalities"]
        if "pre_flow_noise_max" in m
    } == {"galaxies": 0.20}
    assert raw["tokens"]["validation_objects"] == 1024
    assert raw["tokens"]["val_check_interval"] == 100
