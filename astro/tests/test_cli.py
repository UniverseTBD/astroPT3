"""Offline CPU tests for the `astropt` CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from legacy_fixture import make_record

from astropt3 import cli
from astropt3.infer import save_records_parquet

COLLIDING_IDS = ("survey/A", "survey_A")


@pytest.fixture(scope="module")
def cli_env(tmp_path_factory, tiny_model, full_record):
    root = tmp_path_factory.mktemp("astropt_cli")
    ckpt = root / "ckpt"
    tiny_model.save_pretrained(ckpt)
    records = [
        {**full_record, "object_id": COLLIDING_IDS[0]},
        {**make_record(5, image_only_fraction=0.0), "object_id": COLLIDING_IDS[1]},
    ]
    full_pq = save_records_parquet(records, root / "full.parquet")
    img_pq = save_records_parquet([{"object_id": r["object_id"], "image": r["image"]} for r in records], root / "image_only.parquet")
    return {"root": root, "ckpt": ckpt, "full_pq": full_pq, "img_pq": img_pq}


def _run_cli(capsys, argv: list[str]) -> dict:
    cli.main(argv)
    return json.loads(capsys.readouterr().out)


def test_cli_inspect_entrypoint_subprocess(cli_env):
    exe = Path(sys.executable).parent / "astropt"
    proc = subprocess.run([str(exe), "inspect", "--checkpoint", str(cli_env["ckpt"])], check=True, capture_output=True, text=True)
    manifest = json.loads(proc.stdout)
    assert manifest["model_type"] == "astropt3" and "spectra" in manifest["families"]["spectrum"]


def test_cli_nll_and_per_token(capsys, tmp_path, cli_env):
    out_dir = tmp_path / "nll_out"
    payload = _run_cli(capsys, [
        "nll", "--checkpoint", str(cli_env["ckpt"]), "--input", str(cli_env["full_pq"]),
        "--given", "legacy_north_g", "--target", "spectra", "--per-token", "--out", str(out_dir), "--device", "cpu",
    ])
    assert payload["command"] == "nll" and payload["n_objects"] == 2
    outputs = payload["outputs"]
    assert Path(outputs["parquet"]) == out_dir / "nll.parquet"
    assert Path(outputs["per_token_npz"]) == out_dir / "per_token.npz"
    assert Path(outputs["per_token_manifest"]) == out_dir / "per_token_manifest.json"
    table = pq.read_table(outputs["parquet"]).to_pylist()
    manifest = json.loads(Path(outputs["per_token_manifest"]).read_text())
    assert set(manifest) == set(COLLIDING_IDS)
    with np.load(outputs["per_token_npz"]) as arrs:
        keys = [manifest[row["object_id"]]["spectra"]["token_nll"] for row in table]
        assert len(set(keys)) == 2
        for row, key in zip(table, keys, strict=True):
            assert np.isclose(arrs[key].sum(), row["nll_sum_spectra"])


def test_cli_predict_zero_shot_and_teacher_forced(capsys, tmp_path, cli_env):
    pred_pq = tmp_path / "pred.parquet"
    payload = _run_cli(capsys, [
        "predict", "--checkpoint", str(cli_env["ckpt"]), "--input", str(cli_env["img_pq"]),
        "--given", "legacy_north_g,legacy_north_r", "--target", "Z,photometry",
        "--n-mc", "128", "--out", str(pred_pq), "--device", "cpu",
    ])
    assert payload["command"] == "predict" and payload["summary"]["Z"]["kind"] == "continuous"
    rows = pq.read_table(pred_pq).to_pylist()
    assert len(rows) == 2 and "Z_median" in rows[0] and "photometry_median" in rows[0]
    for t in ("Z", "photometry"):
        top = np.argmax(rows[0][f"{t}_weights"])
        assert rows[0][f"{t}_highest_weight_component_center"] == rows[0][f"{t}_component_centers_phys"][top]
        assert f"{t}_map_mode" not in rows[0] and f"{t}_modes_phys" not in rows[0]

    recon_dir = tmp_path / "recon"
    recon_payload = _run_cli(capsys, [
        "predict", "--checkpoint", str(cli_env["ckpt"]), "--input", str(cli_env["full_pq"]),
        "--given", "", "--target", "legacy_north_g", "--teacher-forced", "--plot", "--out", str(recon_dir), "--device", "cpu",
    ])
    assert recon_payload["teacher_forced"] is True
    outputs = recon_payload["outputs"]
    assert Path(outputs["parquet"]) == recon_dir / "predictions.parquet"
    assert Path(outputs["reconstructed_npz"]) == recon_dir / "reconstructed.npz"
    assert Path(outputs["reconstructed_manifest"]) == recon_dir / "reconstructed_manifest.json"
    manifest = json.loads(Path(outputs["reconstructed_manifest"]).read_text())
    with np.load(outputs["reconstructed_npz"]) as arrays:
        observed = [arrays[manifest[oid]["legacy_north_g"]["observed_key"]] for oid in COLLIDING_IDS]
        assert not np.array_equal(*observed)
    paths = [Path(outputs["plots"][f"{oid}/legacy_north_g"]) for oid in COLLIDING_IDS]
    assert len(set(paths)) == 2 and all(p.parent == recon_dir and p.is_file() for p in paths)


@pytest.mark.parametrize("command, flags", [("nll", ["--per-token"]), ("predict", ["--teacher-forced", "--plot"])])
def test_cli_parquet_sidecars_are_isolated(capsys, tmp_path, cli_env, command, flags):
    first_run: set[Path] = set()
    for filename in ("baseline.parquet", "conditioned.pq"):
        out = tmp_path / filename
        outputs = _run_cli(capsys, [
            command, "--checkpoint", str(cli_env["ckpt"]), "--input", str(cli_env["full_pq"]),
            "--target", "legacy_north_g", "--given", "", *flags, "--out", str(out), "--device", "cpu",
        ])["outputs"]
        assert Path(outputs["parquet"]) == out and out.is_file()
        sidecars = {Path(p) for k, p in outputs.items() if k not in ("parquet", "plots")} | {Path(p) for p in outputs.get("plots", {}).values()}
        assert len(sidecars) == (2 if command == "nll" else 2 + len(COLLIDING_IDS))
        assert sidecars.isdisjoint(first_run) and all(path.is_file() for path in sidecars | first_run)
        first_run = sidecars


def test_cli_generate_cross_modal_and_counterfactual_without_input(capsys, tmp_path, cli_env):
    gen_dir = tmp_path / "gen"
    payload = _run_cli(capsys, [
        "generate", "--checkpoint", str(cli_env["ckpt"]), "--input", str(cli_env["img_pq"]),
        "--given", "legacy_north_g", "--target", "spectra", "--n", "2", "--temperature", "0.8",
        "--plot", "--out", str(gen_dir), "--device", "cpu",
    ])
    assert payload["command"] == "generate" and payload["n_samples"] == 2
    outputs = payload["outputs"]
    manifest = json.loads(Path(outputs["manifest"]).read_text())
    with np.load(outputs["npz"]) as arrays:
        spectra = [arrays[manifest["objects"][oid]["spectra"]["npz_key"]] for oid in COLLIDING_IDS]
        assert not np.array_equal(*spectra)
    paths = [Path(outputs["plots"][f"{oid}/spectra"]) for oid in COLLIDING_IDS]
    assert len(set(paths)) == 2 and all(p.is_file() for p in paths)

    cf_payload = _run_cli(capsys, [
        "generate", "--checkpoint", str(cli_env["ckpt"]), "--override", "Z=0.6",
        "--target", "legacy_north_g", "--n", "1", "--out", str(tmp_path / "cf"), "--device", "cpu",
    ])
    assert cf_payload["given"] == ["Z"] and cf_payload["n_objects"] == 1


def test_cli_embed_parquet_and_unpooled_npz_and_column_map(capsys, tmp_path, cli_env, full_record):
    emb_pq = tmp_path / "emb.parquet"
    payload = _run_cli(capsys, [
        "embed", "--checkpoint", str(cli_env["ckpt"]), "--input", str(cli_env["img_pq"]),
        "--modality", "legacy_north_g", "--out", str(emb_pq), "--device", "cpu",
    ])
    assert payload["command"] == "embed"
    rows = pq.read_table(emb_pq).to_pylist()
    assert len(rows) == 2 and len(rows[0]["embedding"]) == payload["hidden_size"]

    emb_npz = tmp_path / "emb.NPZ"
    payload_npz = _run_cli(capsys, [
        "embed", "--checkpoint", str(cli_env["ckpt"]), "--input", str(cli_env["img_pq"]),
        "--modality", "legacy_north_g", "--out", str(emb_npz), "--device", "cpu",
    ])
    assert Path(payload_npz["outputs"]["embeddings"]) == emb_npz and emb_npz.is_file()
    assert not emb_npz.with_name("emb.NPZ.npz").exists()
    with np.load(emb_npz) as arrs:
        assert arrs["embeddings"].shape == (2, payload_npz["hidden_size"])

    renamed_pq = save_records_parquet([{"dr8_id": oid, "img_north": full_record["image"]} for oid in COLLIDING_IDS], tmp_path / "renamed.parquet")
    tok_npz = tmp_path / "toks.NPZ"
    payload2 = _run_cli(capsys, [
        "embed", "--checkpoint", str(cli_env["ckpt"]), "--input", str(renamed_pq),
        "--map", "object_id=dr8_id,image=img_north", "--given", "legacy_north_g",
        "--pool", "none", "--out", str(tok_npz), "--device", "cpu",
    ])
    assert payload2["pool"] == "none"
    assert Path(payload2["outputs"]["embeddings_npz"]) == tok_npz and tok_npz.is_file()
    assert not tok_npz.with_name("toks.NPZ.npz").exists()
    manifest = json.loads(Path(payload2["outputs"]["embeddings_manifest"]).read_text())
    with np.load(tok_npz) as arrs:
        assert set(manifest) == set(COLLIDING_IDS) and len(arrs.files) == 2 and set(manifest.values()) == set(arrs.files)
        assert all(arrs[key].shape == (144, payload2["hidden_size"]) for key in manifest.values())


def test_cli_error_exit_and_early_validation(capsys, monkeypatch, tmp_path, cli_env):
    with pytest.raises(SystemExit) as err:
        cli.main(["nll", "--checkpoint", str(cli_env["ckpt"]), "--input", str(cli_env["img_pq"]), "--target", "nonexistent_modality", "--device", "cpu"])
    captured = capsys.readouterr()
    assert err.value.code == 2 and captured.out == "" and "nonexistent_modality" in captured.err

    # Missing matplotlib fails before loading checkpoint weights or creating output dirs
    monkeypatch.setattr(cli, "find_spec", lambda _: None)
    for command, extra in (("generate", []), ("predict", ["--input", "unused.parquet", "--teacher-forced"])):
        out = tmp_path / f"no_mpl_{command}"
        with pytest.raises(SystemExit) as err:
            cli.main([command, "--checkpoint", "not-a-checkpoint", "--target", "spectra", "--plot", "--out", str(out), *extra])
        captured = capsys.readouterr()
        assert err.value.code == 2 and captured.out == "" and "--plot requires matplotlib" in captured.err and not out.exists()

    # Invalid output path combinations and input-overwrite collisions fail before loading weights
    monkeypatch.setattr(cli.AstroPTPipeline, "from_pretrained", staticmethod(lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not load"))))
    bad_pq = tmp_path / "unpooled.parquet"
    run_dir = tmp_path / "in_place"
    run_dir.mkdir()
    in_nll = run_dir / "nll.parquet"
    in_pred = run_dir / "predictions.parquet"
    in_gen = run_dir / "samples.npz"
    in_emb = run_dir / "emb.NPZ"
    for path in (in_nll, in_pred, in_gen, in_emb):
        path.write_bytes(b"original")
    for argv, expected in (
        (["nll", "--checkpoint", str(cli_env["ckpt"]), "--input", str(cli_env["full_pq"]), "--target", "legacy_north_g", "--per-token"], "--per-token requires --out"),
        (["predict", "--checkpoint", str(cli_env["ckpt"]), "--input", str(cli_env["full_pq"]), "--target", "legacy_north_g", "--teacher-forced"], "reconstructed.npz"),
        (["embed", "--checkpoint", str(cli_env["ckpt"]), "--input", str(cli_env["img_pq"]), "--given", "legacy_north_g", "--pool", "none", "--out", str(bad_pq)], "--pool none"),
        (["nll", "--checkpoint", str(cli_env["ckpt"]), "--input", str(in_nll), "--target", "legacy_north_g", "--out", str(run_dir)], "overwrite input"),
        (["predict", "--checkpoint", str(cli_env["ckpt"]), "--input", str(in_pred), "--target", "Z", "--out", str(run_dir)], "overwrite input"),
        (["generate", "--checkpoint", str(cli_env["ckpt"]), "--input", str(in_gen), "--target", "spectra", "--out", str(run_dir)], "overwrite input"),
        (["embed", "--checkpoint", str(cli_env["ckpt"]), "--input", str(in_emb), "--modality", "legacy_north_g", "--out", str(in_emb)], "overwrite input"),
    ):
        with pytest.raises(SystemExit) as err:
            cli.main(argv)
        captured = capsys.readouterr()
        assert err.value.code == 2 and captured.out == "" and expected in captured.err
    assert not bad_pq.exists()
    assert all(path.read_bytes() == b"original" for path in (in_nll, in_pred, in_gen, in_emb))
