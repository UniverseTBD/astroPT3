---
name: astropt
description: >-
  Run AstroPTv3 multimodal astronomical foundation models on sky-survey records
  (LegacySurvey, HSC, DESI, SDSS, RGB cutouts, catalog scalars) for normalized-token
  NLL / anomaly / cross-match PMI scoring, zero-shot GMM and
  categorical posterior prediction, autoregressive image/spectrum/scalar
  generation, hidden-state embedding extraction, and invertible JetFormerFlow
  encoding/decoding. Use whenever analyzing astronomical cutouts, spectra, or
  survey Parquet/NPZ tables with AstroPT.
---

# AstroPT Inference Skill

AstroPTv3 models the likelihood of normalized tokens under uniform random
modality ordering. Upstream tools (LSDB, Hugging Face
Datasets, `astropy`) handle catalog querying and data fetching; AstroPT handles
model inference over local Parquet/NPZ files or in-memory MMU record dicts.

## Mandatory Pre-Flight

1. **Inspect the checkpoint first** (fast, loads config only — never guess modality names):
   ```bash
   astropt inspect --checkpoint <hf_ckpt_dir>
   ```
2. **Check GPU availability** (`nvidia-smi`). On shared hosts, pin your allocated GPU with
   `CUDA_VISIBLE_DEVICES` before using `--device cuda`. Use `--device cpu` if no GPU is allocated.
3. **Batch over objects**: pass a Parquet/NPZ table to one CLI call (or keep one
   `AstroPTPipeline` instance alive in Python). Never invoke the CLI inside a
   per-galaxy shell loop. Note that `--pool none`, `--per-token`, and
   `--teacher-forced` hold per-object output arrays in RAM until NPZ export
   regardless of `--batch-size`; split very large catalogs into shards for those
   modes.

## Core Primitives (`(given, targets)` Contract)

Every operation takes an ordered conditioning context (`--given` / `given`) and
target span(s) (`--target` / `targets`). All commands print compact JSON summaries
to stdout and write bulk outputs to Parquet/NPZ/PNG on disk.

| Primitive | CLI | Python (`AstroPTPipeline`) | What it computes |
| :--- | :--- | :--- | :--- |
| **Inspect** | `astropt inspect` | `pipe.inspect()` | Checkpoint modalities, `record_keys`, bands/grids, norm knees |
| **Token NLL** | `astropt nll` | `pipe.nll(..., per_token, grad)` | Conditional NLL of normalized target tokens per object and modality, with optional per-token contributions and gradients |
| **Predict** | `astropt predict` | `pipe.predict(..., teacher_forced, grad)` | Zero-shot scalar GMM/categorical posteriors at `<\|begin_t\|>`, or full-span teacher-forced reconstruction |
| **Generate** | `astropt generate` | `pipe.generate(...)` | Sample complete target spans in physical units (cross-modal, unconditional, counterfactual) |
| **Embed** | `astropt embed` | `pipe.embed(..., query_modality)` | Middle-layer (or chosen layer) representations, scalar-free by default |
| **Biject** | *(Python only)* | `pipe.encode()` / `pipe.decode()` | Invertible mapping between preprocessed tokens and flow latents. Decoding returns physical units, not discarded raw measurements. |

## CLI Quick Reference

The optional `--plot` flag needs Matplotlib. From `astro/`, run `uv sync --extra dev` to install it, or omit `--plot` to write only the numeric artifacts.

```bash
# 1. Zero-shot GMM posteriors (photo-z, mass, SFR, morphology) conditioned on imaging
astropt predict --checkpoint <ckpt> --input field.parquet \
  --given legacy_north_g,legacy_north_r,legacy_north_z \
  --target Z,photometry --out posteriors.parquet

# 2. Normalized-token NLL + cross-modal surprise (and 2D/1D per-token anomaly maps)
astropt nll --checkpoint <ckpt> --input field.parquet \
  --given legacy_north_g,legacy_north_r,legacy_north_z \
  --target spectra --per-token --out nll_out/

# 3. Embeddings (strictly scalar-free by default) or cross-modal query state
astropt embed --checkpoint <ckpt> --input field.parquet \
  --modality legacy_north_g --out embeddings.parquet
astropt embed --checkpoint <ckpt> --input field.parquet \
  --given legacy_north_g,legacy_north_r,legacy_north_z \
  --query-modality spectra --out query_emb.parquet

# 4. Cross-modal generation (target does NOT need to exist in --input)
astropt generate --checkpoint <ckpt> --input image_only.parquet \
  --given legacy_north_g,legacy_north_r,legacy_north_z \
  --target spectra --n 4 --temperature 0.8 --plot --out gen/

# 5. Counterfactual generation from scalar overrides (no --input required)
astropt generate --checkpoint <ckpt> --override Z=0.8 \
  --target legacy_north_g,spectra --n 4 --plot --out counterfactual/
```

Use `--map target_key=source_col` whenever an upstream LSDB crossmatch or HF
dataset uses suffixed columns (e.g., `--map spectrum=spectrum_desi,object_id=dr8_id`).
Pass `--given ""` to force unconditional `nll` or `predict`.

## Python API (Iterative Loops, Gradients, Latent Flow)

```python
from astropt3 import AstroPTPipeline

pipe = AstroPTPipeline.from_pretrained("<ckpt>", device="cuda")
spec = pipe.inspect()

post = pipe.predict(records, targets=["Z"], given=["legacy_north_g", "legacy_north_r", "legacy_north_z"])
nll  = pipe.nll(records, targets=["spectra"], given=["legacy_north_g"], per_token=True)
gen  = pipe.generate(records[:3], targets=["spectra"], given=["legacy_north_g"], n=4, temperature=0.8)
emb  = pipe.embed(records, modality="legacy_north_g")

# Attribute the token score to input flux (pass a torch.Tensor with requires_grad=True)
res = pipe.nll(records[:1], targets=["legacy_north_g"], grad=True)
res["loss"].backward()
```

## Hard Scientific Guardrails

1. **Raw physical units only — never pre-normalize**: Pass native survey fluxes
   with exact band names (`des-*`, `hsc-*`, `jwst-*`, or `[0, 1]` `rgb-*`) and
   $f_\lambda$ spectra in $10^{-17}\ \mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$ on
   the DESI or SDSS grid. Do **not** per-patch standardize, crop, or spiralise
   manually; `ObjectSequencer` handles cropping, physical `arcsinh` scaling,
   spiral ordering, and noise-filling. See [modalities-and-units.md](./references/modalities-and-units.md).
2. **Distinguish component centers from posterior peaks**: Inspect
   `{t}_component_centers_phys`, `{t}_weights`, and the posterior quantiles.
   `{t}_highest_weight_component_center` is not a MAP estimate. `{t}_n_modes`
   and `{t}_multimodal` flag separated, appreciably weighted components; use
   them to investigate ambiguity, not to infer the number of density peaks.
3. **NLL scores normalized tokens, not raw physical flux**: Continuous NLL
   can be negative. It includes the learned flow Jacobian for patches, not a
   Jacobian for survey preprocessing. Filled pixels/bins and padded spectral
   tail bins contribute to the score; they are not marginalized out. For
   context comparisons, keep the checkpoint and target tokens (including fill
   values and span order) fixed and compare `nll_total`, not per-token means.
4. **Prevent label leakage**: Keep `--include-scalars` off (the default) when
   extracting embeddings for downstream probes or clustering.
5. **Respect causal span order**: Conditioning spans (`--given`) always precede
   target spans (`--target`). To compare $p(B \mid A)$ vs. $p(B)$, run `nll`
   once with `--given A` and once with `--given ""`.

## Verification Checklist

- Confirm `n_objects` in stdout JSON matches the input table row count.
- Join tabular Parquet outputs back onto source catalogs on `object_id`.
- For top anomaly candidates or generated spectra/cutouts, inspect the rendered
  PNGs alongside numeric metrics to rule out bright stars, footprint edges, or
  masked spectral gaps.

## References

- Input/output schemas, band zeropoints, spectral grids, and scalar transforms:
  [modalities-and-units.md](./references/modalities-and-units.md)
- Multi-step astrophysics compositions (PMI cross-match check, modality
  conflicts, hypothesis profiling, EIG follow-up planning, neural residuals,
  attribution): [recipes.md](./references/recipes.md)
