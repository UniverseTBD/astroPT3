"""Offline CPU tests for the `astropt` CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from astropt3 import cli
from astropt3.infer import save_records_parquet


@pytest.fixture(scope="module")
def cli_env(tmp_path_factory, tiny_model, full_record, image_only_record):
    root = tmp_path_factory.mktemp("astropt_cli")
    ckpt = root / "ckpt"
    tiny_model.save_pretrained(ckpt)

    full_pq = root / "full.parquet"
    save_records_parquet([full_record], full_pq)

    img_pq = root / "image_only.parquet"
    save_records_parquet([image_only_record], img_pq)

    return {"root": root, "ckpt": ckpt, "full_pq": full_pq, "img_pq": img_pq}


def _run_cli(capsys, argv: list[str]) -> dict:
    cli.main(argv)
    captured = capsys.readouterr()
    return json.loads(captured.out)


def test_cli_inspect_entrypoint_subprocess(cli_env):
    exe = Path(sys.executable).parent / "astropt"
    proc = subprocess.run(
        [str(exe), "inspect", "--checkpoint", str(cli_env["ckpt"])],
        check=True,
        capture_output=True,
        text=True,
    )
    manifest = json.loads(proc.stdout)
    assert manifest["model_type"] == "astropt3"
    assert "spectra" in manifest["families"]["spectrum"]


def test_cli_nll_and_per_token(capsys, tmp_path, cli_env):
    out_dir = tmp_path / "nll_out"
    payload = _run_cli(
        capsys,
        [
            "nll",
            "--checkpoint", str(cli_env["ckpt"]),
            "--input", str(cli_env["full_pq"]),
            "--given", "legacy_north_g",
            "--target", "spectra",
            "--per-token",
            "--out", str(out_dir),
            "--device", "cpu",
        ],
    )
    assert payload["command"] == "nll"
    assert payload["n_objects"] == 1
    table = pq.read_table(payload["outputs"]["parquet"]).to_pylist()
    assert len(table) == 1 and "nll_spectra" in table[0]
    with np.load(payload["outputs"]["per_token_npz"]) as arrs:
        assert len(arrs.files) >= 2


def test_cli_predict_zero_shot_and_teacher_forced(capsys, tmp_path, cli_env):
    pred_pq = tmp_path / "pred.parquet"
    payload = _run_cli(
        capsys,
        [
            "predict",
            "--checkpoint", str(cli_env["ckpt"]),
            "--input", str(cli_env["img_pq"]),
            "--given", "legacy_north_g,legacy_north_r",
            "--target", "Z,photometry",
            "--n-mc", "128",
            "--out", str(pred_pq),
            "--device", "cpu",
        ],
    )
    assert payload["command"] == "predict"
    assert payload["summary"]["Z"]["kind"] == "continuous"
    rows = pq.read_table(pred_pq).to_pylist()
    assert len(rows) == 1 and "Z_median" in rows[0] and "photometry_median" in rows[0]

    recon_dir = tmp_path / "recon"
    recon_payload = _run_cli(
        capsys,
        [
            "predict",
            "--checkpoint", str(cli_env["ckpt"]),
            "--input", str(cli_env["full_pq"]),
            "--given", "",
            "--target", "legacy_north_g",
            "--teacher-forced",
            "--plot",
            "--out", str(recon_dir),
            "--device", "cpu",
        ],
    )
    assert recon_payload["teacher_forced"] is True
    assert Path(recon_payload["outputs"]["reconstructed_npz"]).exists()
    assert len(recon_payload["outputs"]["plots"]) == 1


def test_cli_generate_cross_modal_and_counterfactual_without_input(capsys, tmp_path, cli_env):
    gen_dir = tmp_path / "gen"
    payload = _run_cli(
        capsys,
        [
            "generate",
            "--checkpoint", str(cli_env["ckpt"]),
            "--input", str(cli_env["img_pq"]),
            "--given", "legacy_north_g",
            "--target", "spectra",
            "--n", "2",
            "--temperature", "0.8",
            "--plot",
            "--out", str(gen_dir),
            "--device", "cpu",
        ],
    )
    assert payload["command"] == "generate"
    assert payload["n_samples"] == 2
    assert Path(payload["outputs"]["npz"]).exists()
    assert len(payload["outputs"]["plots"]) == 1

    # Pure counterfactual without --input
    cf_dir = tmp_path / "cf"
    cf_payload = _run_cli(
        capsys,
        [
            "generate",
            "--checkpoint", str(cli_env["ckpt"]),
            "--override", "Z=0.6",
            "--target", "legacy_north_g",
            "--n", "1",
            "--out", str(cf_dir),
            "--device", "cpu",
        ],
    )
    assert cf_payload["given"] == ["Z"]
    assert cf_payload["n_objects"] == 1


def test_cli_embed_parquet_and_unpooled_npz_and_column_map(capsys, tmp_path, cli_env, full_record):
    emb_pq = tmp_path / "emb.parquet"
    payload = _run_cli(
        capsys,
        [
            "embed",
            "--checkpoint", str(cli_env["ckpt"]),
            "--input", str(cli_env["img_pq"]),
            "--modality", "legacy_north_g",
            "--out", str(emb_pq),
            "--device", "cpu",
        ],
    )
    assert payload["command"] == "embed"
    rows = pq.read_table(emb_pq).to_pylist()
    assert len(rows) == 1 and len(rows[0]["embedding"]) == payload["hidden_size"]

    # Unpooled NPZ + --map column renaming
    renamed_pq = tmp_path / "renamed.parquet"
    save_records_parquet(
        [{"dr8_id": "src_99", "img_north": full_record["image"]}], renamed_pq
    )
    tok_npz = tmp_path / "toks.npz"
    payload2 = _run_cli(
        capsys,
        [
            "embed",
            "--checkpoint", str(cli_env["ckpt"]),
            "--input", str(renamed_pq),
            "--map", "object_id=dr8_id,image=img_north",
            "--given", "legacy_north_g",
            "--pool", "none",
            "--out", str(tok_npz),
            "--device", "cpu",
        ],
    )
    assert payload2["pool"] == "none"
    with np.load(tok_npz) as arrs:
        assert "src_99" in arrs and arrs["src_99"].shape == (144, payload2["hidden_size"])


def test_cli_exits_2_with_stderr_on_invalid_modality(capsys, cli_env):
    with pytest.raises(SystemExit) as err:
        cli.main(
            [
                "nll",
                "--checkpoint", str(cli_env["ckpt"]),
                "--input", str(cli_env["img_pq"]),
                "--target", "nonexistent_modality",
                "--device", "cpu",
            ]
        )
    assert err.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "nonexistent_modality" in captured.err
