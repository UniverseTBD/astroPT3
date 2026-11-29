"""Agent-friendly CLI for AstroPTv3 inference.

Exposes the five model-side inference verbs:

- ``astropt inspect``  checkpoint capabilities (modalities, units, norm knees)
- ``astropt nll``      normalized-token NLL (total, per-modality, per-token)
- ``astropt predict``  zero-shot scalar posteriors or full-span reconstruction
- ``astropt generate`` autoregressive sampling into physical units (+ plots)
- ``astropt embed``    hidden-state embeddings (scalar-free by default)

Stdout always receives compact JSON (summary stats + output file paths); bulk
results are written to Parquet / NPZ / PNG on disk.
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np

from .eval.samples import save_image_png, save_spectra_png
from .infer import (
    AstroPTPipeline,
    inspect_checkpoint,
    save_generation_outputs,
    save_table_parquet,
)


def _parse_csv_list(values: list[str] | None) -> list[str] | None:
    if values is None:
        return None
    items: list[str] = []
    for chunk in values:
        if chunk == "":
            continue
        for part in chunk.split(","):
            name = part.strip()
            if name:
                items.append(name)
    return items


def _parse_key_value_str(values: list[str] | None, flag_name: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for chunk in values or ():
        for pair in chunk.split(","):
            pair = pair.strip()
            if not pair:
                continue
            if "=" not in pair:
                raise ValueError(f"{flag_name} expects KEY=VALUE, got {pair!r}")
            key, val = pair.split("=", 1)
            key, val = key.strip(), val.strip()
            if not key or not val:
                raise ValueError(f"{flag_name} expects nonempty KEY=VALUE, got {pair!r}")
            result[key] = val
    return result


def _parse_overrides(values: list[str] | None) -> dict[str, float | list[float]]:
    result: dict[str, float | list[float]] = {}
    for pair in values or ():
        if "=" not in pair:
            raise ValueError(f"--override expects MODALITY=VALUE (or v1,v2,...), got {pair!r}")
        key, raw = pair.split("=", 1)
        key, raw = key.strip(), raw.strip()
        if not key or not raw:
            raise ValueError(f"--override expects nonempty MODALITY=VALUE, got {pair!r}")
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        try:
            nums = [float(p) for p in parts]
        except ValueError as err:
            raise ValueError(f"--override {key!r} has non-numeric value {raw!r}") from err
        result[key] = nums[0] if len(nums) == 1 else nums
    return result


def _parse_layer(raw: str) -> str | int:
    if raw in ("middle", "last"):
        return raw
    try:
        return int(raw)
    except ValueError as err:
        raise ValueError(f"--layer expects 'middle', 'last', or an integer, got {raw!r}") from err


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", required=True, help="HF checkpoint directory or repo id")
    parser.add_argument("--device", default=None, help="torch device (default: cuda if available else cpu)")
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["float32", "fp32", "bfloat16", "bf16", "float16", "fp16"],
        help="model dtype (default: bfloat16 on cuda, float32 on cpu)",
    )


def _add_common_io_args(parser: argparse.ArgumentParser, *, input_required: bool = True) -> None:
    parser.add_argument(
        "--input",
        required=input_required,
        default=None,
        help="input records (.parquet, .npz, .jsonl, .json)",
    )
    parser.add_argument(
        "--map",
        dest="column_map",
        action="append",
        default=None,
        help="rename columns: target_key=source_col (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=None,
        help="override scalar modality value: MODALITY=VAL (or v1,v2,... for vectors)",
    )


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2))


def _table_output_paths(out: Path, default_name: str) -> tuple[Path, Path]:
    """Return the table path and the directory for its optional sidecars."""
    if out.suffix.lower() in (".parquet", ".pq"):
        return out, out.with_name(f"{out.name}.artifacts")
    return out / default_name, out


def _save_per_token_npz(
    per_token: dict[str, dict[str, dict[str, Any]]],
    out_dir: Path,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    for i, (oid, mod_map) in enumerate(per_token.items()):
        manifest[oid] = {}
        for j, (m, detail) in enumerate(mod_map.items()):
            entry: dict[str, str] = {}
            for field, arr in detail.items():
                key = f"obj_{i}_mod_{j}__{field}"
                arrays[key] = np.asarray(arr)
                entry[field] = key
            manifest[oid][m] = entry
    npz_path = out_dir / "per_token.npz"
    manifest_path = out_dir / "per_token_manifest.json"
    np.savez(npz_path, **arrays)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return {"per_token_npz": str(npz_path), "per_token_manifest": str(manifest_path)}


def _save_reconstructed_outputs(
    reconstructed: dict[str, dict[str, dict[str, Any]]],
    out_dir: Path,
    *,
    plot: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    plots: dict[str, str] = {}

    for i, (oid, mod_map) in enumerate(reconstructed.items()):
        manifest[oid] = {}
        for j, (m, entry) in enumerate(mod_map.items()):
            key = f"obj_{i}_mod_{j}"
            key_pred = f"{key}__predicted"
            key_obs = f"{key}__observed"
            key_res = f"{key}__residual"
            arrays[key_pred] = np.asarray(entry["predicted"])
            arrays[key_obs] = np.asarray(entry["observed"])
            arrays[key_res] = np.asarray(entry["residual"])
            item: dict[str, Any] = {
                "predicted_key": key_pred,
                "observed_key": key_obs,
                "residual_key": key_res,
            }
            if "bands" in entry:
                item["bands"] = list(entry["bands"])
                if plot:
                    png = out_dir / f"{key}_reconstruct.png"
                    save_image_png(
                        np.stack([entry["predicted"], entry["residual"]], axis=0),
                        png,
                        f"{m} reconstruct ({oid}) [truth | pred | resid]",
                        truth=entry["observed"],
                    )
                    plots[f"{oid}/{m}"] = str(png)
            if "lambda" in entry:
                key_lam = f"{key}__lambda"
                arrays[key_lam] = np.asarray(entry["lambda"])
                item["lambda_key"] = key_lam
                if plot:
                    png = out_dir / f"{key}_reconstruct.png"
                    save_spectra_png(
                        np.stack([entry["predicted"], entry["residual"]], axis=0),
                        entry["lambda"],
                        png,
                        f"{m} reconstruct ({oid}) [truth | pred | resid]",
                        truth=entry["observed"],
                    )
                    plots[f"{oid}/{m}"] = str(png)
            manifest[oid][m] = item

    npz_path = out_dir / "reconstructed.npz"
    manifest_path = out_dir / "reconstructed_manifest.json"
    np.savez(npz_path, **arrays)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    written: dict[str, Any] = {
        "reconstructed_npz": str(npz_path),
        "reconstructed_manifest": str(manifest_path),
    }
    if plots:
        written["plots"] = plots
    return written


def _check_plot_dependency(plot: bool) -> None:
    if plot and find_spec("matplotlib") is None:
        raise ValueError("--plot requires matplotlib; from astro/, run uv sync --extra dev")


def _cmd_inspect(args: argparse.Namespace) -> None:
    _emit(inspect_checkpoint(args.checkpoint))


def _cmd_nll(args: argparse.Namespace) -> None:
    col_map = _parse_key_value_str(args.column_map, "--map") or None
    overrides = _parse_overrides(args.override) or None
    targets = _parse_csv_list(args.target)
    given = _parse_csv_list(args.given)
    if args.per_token and args.out is None:
        raise ValueError("--per-token requires --out to write per_token.npz")

    pipe = AstroPTPipeline.from_pretrained(args.checkpoint, device=args.device, dtype=args.dtype)
    res = pipe.nll(
        args.input,
        targets=targets,
        given=given,
        overrides=overrides,
        column_map=col_map,
        per_token=args.per_token,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
    )
    rows = res["rows"]
    outputs: dict[str, Any] = {}
    if args.out is not None:
        pq_path, aux_dir = _table_output_paths(Path(args.out), "nll.parquet")
        outputs["parquet"] = str(save_table_parquet(rows, pq_path))
        if args.per_token:
            outputs.update(_save_per_token_npz(res["per_token"], aux_dir))

    totals = np.array([row["nll_total"] for row in rows], dtype=np.float64)
    ranked = sorted(rows, key=lambda r: r["nll_total"], reverse=True)
    top_anomalies = [
        {"object_id": r["object_id"], "nll_total": r["nll_total"]}
        for r in ranked[:5]
    ]
    summary = {
        "command": "nll",
        "n_objects": len(rows),
        "nll_total_min": float(totals.min()),
        "nll_total_median": float(np.median(totals)),
        "nll_total_max": float(totals.max()),
        "top_nll": top_anomalies,
        "outputs": outputs,
    }
    if not outputs and len(rows) <= 20:
        summary["rows"] = rows
    _emit(summary)


def _cmd_predict(args: argparse.Namespace) -> None:
    _check_plot_dependency(args.plot)
    col_map = _parse_key_value_str(args.column_map, "--map") or None
    overrides = _parse_overrides(args.override) or None
    targets = _parse_csv_list(args.target)
    if not targets:
        raise ValueError("--target is required")
    given = _parse_csv_list(args.given)
    if args.teacher_forced and args.out is None:
        manifest = inspect_checkpoint(args.checkpoint)
        families = {m["name"]: m["family"] for m in manifest["modalities"]}
        if any(families.get(t) in ("image", "spectrum") for t in targets):
            raise ValueError(
                "--teacher-forced on patch targets requires --out to write reconstructed.npz"
            )

    pipe = AstroPTPipeline.from_pretrained(args.checkpoint, device=args.device, dtype=args.dtype)
    res = pipe.predict(
        args.input,
        targets=targets,
        given=given,
        overrides=overrides,
        column_map=col_map,
        teacher_forced=args.teacher_forced,
        n_mc=args.n_mc,
        seed=args.seed,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
    )
    rows = res["rows"]
    outputs: dict[str, Any] = {}
    if args.out is not None:
        pq_path, aux_dir = _table_output_paths(Path(args.out), "predictions.parquet")
        outputs["parquet"] = str(save_table_parquet(rows, pq_path))
        if "reconstructed" in res:
            outputs.update(
                _save_reconstructed_outputs(res["reconstructed"], aux_dir, plot=args.plot)
            )

    target_summary: dict[str, Any] = {}
    if "predictions" in res:
        for t in targets:
            if not pipe.registry.get_config(t).scalar:
                continue
            entries = [obj[t] for obj in res["predictions"].values() if t in obj]
            if entries and entries[0]["kind"] == "categorical":
                counts: dict[str, int] = {}
                for e in entries:
                    k = str(e["pred_class"])
                    counts[k] = counts.get(k, 0) + 1
                target_summary[t] = {
                    "kind": "categorical",
                    "class_counts": counts,
                    "mean_confidence": float(np.mean([e["confidence"] for e in entries])),
                }
            elif entries:
                n_multi = sum(1 for e in entries if e["multimodal"])
                target_summary[t] = {
                    "kind": "continuous",
                    "n_multimodal": n_multi,
                    "mean_entropy": float(np.mean([e["entropy"] for e in entries])),
                }

    payload: dict[str, Any] = {
        "command": "predict",
        "n_objects": len(rows),
        "targets": targets,
        "teacher_forced": bool(args.teacher_forced),
        "summary": target_summary,
        "outputs": outputs,
    }
    if not outputs and len(rows) <= 10:
        payload["rows"] = rows
    _emit(payload)


def _cmd_generate(args: argparse.Namespace) -> None:
    _check_plot_dependency(args.plot)
    col_map = _parse_key_value_str(args.column_map, "--map") or None
    overrides = _parse_overrides(args.override) or None
    targets = _parse_csv_list(args.target)
    if not targets:
        raise ValueError("--target is required")
    given = _parse_csv_list(args.given)

    records: Any = args.input if args.input is not None else [{"object_id": "generated_0"}]
    pipe = AstroPTPipeline.from_pretrained(args.checkpoint, device=args.device, dtype=args.dtype)
    res = pipe.generate(
        records,
        targets=targets,
        given=given,
        overrides=overrides,
        column_map=col_map,
        n=args.n,
        temperature=args.temperature,
        argmax=args.argmax,
        seed=args.seed,
    )
    written = save_generation_outputs(res, args.out, plot=args.plot)
    _emit(
        {
            "command": "generate",
            "n_objects": len(res["samples"]),
            "n_samples": res["n"],
            "given": res["given"],
            "targets": res["targets"],
            "outputs": written,
        }
    )


def _cmd_embed(args: argparse.Namespace) -> None:
    col_map = _parse_key_value_str(args.column_map, "--map") or None
    overrides = _parse_overrides(args.override) or None
    given = _parse_csv_list(args.given)
    layer = _parse_layer(args.layer)
    pool = None if args.pool == "none" else args.pool
    out_path = Path(args.out)
    if pool is None and not args.query_modality and out_path.suffix.lower() in (".parquet", ".pq"):
        raise ValueError(
            "--pool none writes per-token arrays to NPZ, not Parquet; "
            "pass an .npz path or output directory"
        )

    pipe = AstroPTPipeline.from_pretrained(args.checkpoint, device=args.device, dtype=args.dtype)
    res = pipe.embed(
        args.input,
        given=given,
        modality=args.modality,
        query_modality=args.query_modality,
        layer=layer,
        pool=pool,
        include_scalars=args.include_scalars,
        overrides=overrides,
        column_map=col_map,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
    )

    outputs: dict[str, Any] = {}
    if "rows" in res:
        if out_path.suffix.lower() in (".parquet", ".pq"):
            pq_path = save_table_parquet(res["rows"], out_path)
        elif out_path.suffix.lower() == ".npz":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                out_path,
                object_id=np.asarray(res["object_ids"]),
                embeddings=res["embeddings"],
            )
            pq_path = out_path
        else:
            out_path.mkdir(parents=True, exist_ok=True)
            pq_path = save_table_parquet(res["rows"], out_path / "embeddings.parquet")
        outputs["embeddings"] = str(pq_path)
    else:
        npz_path = out_path if out_path.suffix.lower() == ".npz" else (out_path / "embeddings.npz")
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        manifest = {oid: f"obj_{i}" for i, oid in enumerate(res["object_ids"])}
        arrays = dict(zip(manifest.values(), res["embeddings"], strict=True))
        np.savez(npz_path, **arrays)
        manifest_path = npz_path.with_name(f"{npz_path.stem}_manifest.json")
        manifest_path.write_text(json.dumps(manifest, indent=2))
        outputs["embeddings_npz"] = str(npz_path)
        outputs["embeddings_manifest"] = str(manifest_path)

    _emit(
        {
            "command": "embed",
            "n_objects": len(res["object_ids"]),
            "layer_index": res["layer_index"],
            "hidden_size": res["hidden_size"],
            "pool": "query" if args.query_modality else (pool or "none"),
            "outputs": outputs,
        }
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="astropt",
        description="AstroPTv3 multimodal inference CLI (inspect, nll, predict, generate, embed).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_inspect = sub.add_parser("inspect", help="Print checkpoint capability manifest JSON")
    p_inspect.add_argument("--checkpoint", required=True, help="HF checkpoint directory or repo id")
    p_inspect.set_defaults(func=_cmd_inspect)

    # nll
    p_nll = sub.add_parser(
        "nll",
        help="Compute normalized-token NLL",
        description="Score normalized target tokens, including fill values and spectral tail "
        "padding. This is not a density on raw physical flux.",
    )
    _add_model_args(p_nll)
    _add_common_io_args(p_nll, input_required=True)
    p_nll.add_argument("--target", action="append", default=None, help="target modality name(s)")
    p_nll.add_argument("--given", action="append", default=None, help="conditioning modality name(s); pass '' for unconditional")
    p_nll.add_argument("--per-token", action="store_true", help="also write per-token NLL & 2D/1D maps (.npz)")
    p_nll.add_argument("--out", default=None, help="output .parquet file or directory")
    p_nll.add_argument("--batch-size", type=int, default=8)
    p_nll.add_argument("--seq-len", type=int, default=4096)
    p_nll.set_defaults(func=_cmd_nll)

    # predict
    p_pred = sub.add_parser("predict", help="Zero-shot scalar posteriors or full-span reconstruction")
    _add_model_args(p_pred)
    _add_common_io_args(p_pred, input_required=True)
    p_pred.add_argument("--target", action="append", required=True, help="target modality name(s)")
    p_pred.add_argument("--given", action="append", default=None, help="conditioning modality name(s); pass '' for unconditional")
    p_pred.add_argument("--teacher-forced", action="store_true", help="use observed spans; patch predictions are decoded jointly, not physical next-patch forecasts")
    p_pred.add_argument("--n-mc", type=int, default=512, help="Monte Carlo draws for physical-space GMM quantiles")
    p_pred.add_argument("--seed", type=int, default=0)
    p_pred.add_argument("--plot", action="store_true", help="render quicklook PNGs for teacher-forced patch reconstructions")
    p_pred.add_argument("--out", default=None, help="output .parquet file or directory")
    p_pred.add_argument("--batch-size", type=int, default=8)
    p_pred.add_argument("--seq-len", type=int, default=4096)
    p_pred.set_defaults(func=_cmd_predict)

    # generate
    p_gen = sub.add_parser("generate", help="Autoregressive sampling into physical units")
    _add_model_args(p_gen)
    _add_common_io_args(p_gen, input_required=False)
    p_gen.add_argument("--target", action="append", required=True, help="target modality name(s) to generate")
    p_gen.add_argument("--given", action="append", default=None, help="conditioning modality name(s)")
    p_gen.add_argument("--n", type=int, default=1, help="samples per object")
    p_gen.add_argument("--temperature", type=float, default=1.0)
    p_gen.add_argument("--argmax", action="store_true", help="use mixture mean / mode instead of sampling")
    p_gen.add_argument("--seed", type=int, default=0)
    p_gen.add_argument("--plot", action="store_true", help="save quicklook PNGs for image/spectrum samples")
    p_gen.add_argument("--out", required=True, help="output directory")
    p_gen.set_defaults(func=_cmd_generate)

    # embed
    p_emb = sub.add_parser("embed", help="Extract hidden-state embeddings (scalar-free by default)")
    _add_model_args(p_emb)
    _add_common_io_args(p_emb, input_required=True)
    p_emb.add_argument("--given", action="append", default=None, help="modalities to include in sequence")
    p_emb.add_argument("--modality", default=None, help="modality span to pool over (default: all present)")
    p_emb.add_argument("--query-modality", default=None, help="append <|begin_M|> and extract its query state")
    p_emb.add_argument("--layer", default="middle", help="'middle', 'last', or integer layer index")
    p_emb.add_argument("--pool", default="mean", choices=["mean", "last", "none"])
    p_emb.add_argument("--include-scalars", action="store_true", help="allow scalar spans (off by default to prevent label leakage)")
    p_emb.add_argument("--out", required=True, help="output .parquet, .npz, or directory")
    p_emb.add_argument("--batch-size", type=int, default=8)
    p_emb.add_argument("--seq-len", type=int, default=4096)
    p_emb.set_defaults(func=_cmd_embed)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (OSError, ValueError, KeyError, TypeError, NotImplementedError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
