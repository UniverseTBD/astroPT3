# AstroPTv3 Modalities, Physical Units, and I/O Schemas

Always run `astropt inspect --checkpoint <ckpt>` to obtain the authoritative
modality list, `record_keys`, `image_crop`, `image_resize`, `spiral`, and
normalization divisors for a specific checkpoint.

---

## Input Record / Parquet / NPZ Contract

Every record is an MMU-schema mapping (or Parquet row) keyed by `object_id`
(auto-assigned `obj_<i>` if missing or empty; multi-record `.npz` archives must
include a 1-D `object_id` array or map one via `--map object_id=<key>`). IDs must be unique within an input
after column mapping, default assignment, and conversion to strings: `42` and
`"42"` are the same ID. Use `--map target_key=source_col` (CLI) or
`column_map={...}` (Python) to rename LSDB crossmatch suffixes (e.g.,
`spectrum_desi` -> `spectrum`, `dr8_id` -> `object_id`) without rewriting files.

### Images
* **Record field:** matches the modality's `record_keys[0]` (e.g., `image`,
  `hsc_image`, `legacy_south_image`, `galaxy_image`).
* **Payload dict / Arrow struct:**
  * `flux`: float32 array shaped `(C, H, W)` in native survey flux units.
  * `band`: list of `C` band strings matching `BAND_REGISTRY` or `RGB_CHANNELS`.
  * `fill_mask` *(optional)*: bool array `(C, H, W)` marking invalid/no-data pixels.
  * For HSC Wide, flux must be finite. If `scale` is supplied, it must give 0.168 arcsec/pixel for each band. Omitting `scale` assumes native HSC sampling.
  * For Legacy South, nonfinite flux becomes zero (the survey's missing-pixel sentinel).
  * *Alternative for RGB composites:* HF-style `{"bytes": <png/jpeg bytes>}` structs
    decode to float32 `(3, H, W)` with bands `["rgb-r", "rgb-g", "rgb-b"]`.
    Each 8-bit level `k` becomes `(k + u) / 255`, where `u` is uniform on `[0, 1)`.
    Local inference seeds this noise by `object_id`. Decoded `flux` arrays are not dequantized again.
* **Supported bands (`data/band_registry.py`):**

| Survey | Band labels | Zeropoint | Pixel scale | Bright clamp ($m_{\text{bright}}$) |
| :--- | :--- | :---: | :---: | :---: |
| LegacySurvey / DES | `des-g`, `des-r`, `des-i`, `des-z` | 22.5 (nMgy) | 0.262″/pix | 16.0 |
| HSC PDR3 Wide | `hsc-g`, `hsc-r`, `hsc-i`, `hsc-z`, `hsc-y` | 27.0 | 0.168″/pix | 18.0 |
| JWST NIRCam SW | `jwst-f090w`, `f115w`, `f150w`, `f200w` | 28.9 | 0.02″/pix | 15.11–15.63 |
| JWST NIRCam LW | `jwst-f277w`, `f356w`, `f444w` | 28.9 | 0.04″/pix | 13.82–15.48 |
| Display RGB | `rgb-r`, `rgb-g`, `rgb-b` | dequantized float × `RGB_SCALE=5.0` | — | — |

Unknown bands (e.g., `euclid-*`) raise `NotImplementedError`. Per-band modalities
(e.g., `legacy_north_g`, `hsc_r`) select their single declared `band` from the
multi-band cube, center-crop to `image_crop`, optionally area-downsample to
`image_resize`, apply `arcsinh(flux_nMgy / image_norm_divisor)`, noise-fill
invalid/zero pixels, patchify, and spiralise when `config.spiral` is true (square images only).
For rectangular images, pass the `meta` returned by `encode` when decoding latents.

### Spectra
* **Record field:** matches `record_keys[0]` (e.g., `spectrum`, `spectrum_sdss`).
* **Payload dict / Arrow struct:**
  * `flux`: 1-D float32 $f_\lambda$ in $10^{-17}\ \mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$.
  * `lambda`: 1-D float32 wavelengths in $\AA$.
  * `mask`: 1-D bool bad-pixel mask (`True` = masked/invalid).
* **Supported grids (`data/spectral.py`):**
  * **DESI (`source="desi"`):** exact 7781-bin grid, 3600.0–9824.0 $\AA$, step 0.8 $\AA$.
  * **SDSS (`source="sdss"`):** increasing wavelengths in $[3500, 11000]\ \AA$ with
    constant $10^{-4}$ dex $\log_{10}\lambda$ spacing. Raw bins with nonpositive
    wavelengths are padding and are removed from all per-bin fields; NaNs are errors.
    When decoding SDSS latents, pass the `meta` returned by `encode`: patch-mean positions do not specify individual wavelengths.
* Converted via $f_\nu[\text{nMgy}] = f_\lambda \lambda^2 \times 9.19\times 10^{-8}$,
  clamped at $\pm 10^4\ \text{nMgy}$, compressed via `arcsinh(f_nu / spectra_norm_divisor)`.

The pipeline selects survey rules from the checkpoint's `source` and `record_keys`.
When loading records separately, use `load_records(..., config=checkpoint_config)`
for HSC, SDSS, and Legacy South payloads.

### Scalars (`data/scalar_registry.py`)
Flat numeric columns matching each scalar modality's `record_keys`. Values outside
`VALID_RANGES` or failing `QUALITY_GATES` are treated as absent spans.

| Modality family | Examples | Forward transform | Quality gate |
| :--- | :--- | :--- | :--- |
| Redshift | `Z`, `sdss_Z`, `gwh_redshift`, `provabgs_Z_HP` | $\log(1 + z)$ | `ZWARN == 0` / `sdss_ZWARNING == 0` |
| Extinction | `ebv`, `legacy_south_ebv` | $\text{ebv} / 0.1$ | — |
| Flux / photometry | `photometry`, `fiberflux` | $\operatorname{arcsinh}(f / 0.01)$ | — |
| Stellar mass (photo-z) | `gwh_mass_med_photoz` | $(x - 10) / 2$ | $> -99$ |
| Stellar mass / gas | `provabgs_LOG_MSTAR`, `gwh_logMH` | $(x - 10) / 2$ | — |
| SFR / sSFR | `gwh_total_sfr_median`, `gwh_total_ssfr_median` | identity / $x + 11$ | $> -99$, `gwh_total_sfr_flag == 0` |
| Galaxy Zoo votes | `gwh_gz_<question>` (joint vector, null answer omitted) | $2x - 1$ | simplex-constrained on sample |
| Categorical | Any modality with `categories >= 2` | one-hot vector | integer class in $[0, C)$ |

---

## Output Schemas

NPZ member names for individual objects are indexed, not derived from catalog IDs.
Use `per_token_manifest.json`, `reconstructed_manifest.json`, or the `objects`
map in the generation `manifest.json` to look up array keys by `object_id` and
modality. The CLI's `outputs.plots` gives the PNG paths by `object_id/modality`.

For `nll` and `predict`, a directory `--out run/` puts the table and sidecars
in `run/`. An explicit `--out run.parquet` writes the table there and puts any
NPZ, JSON manifest, and PNG sidecars in `run.parquet.artifacts/` (likewise for `.pq`).

* **`nll` Parquet (`nll.parquet`):** `object_id`, `nll_total` (sum of conditional NLLs for normalized target tokens),
  `n_target_tokens`, plus per target `m`: `nll_{m}` (mean/token), `nll_sum_{m}`,
  `nll_per_dim_{m}` (patch modalities), `n_tokens_{m}`. With `--per-token`:
  `per_token.npz` containing `token_nll`, `map_2d` (antispiralised image patch grid),
  and `lambda_patch` (spectrum patch mean $\lambda$ in $\AA$). Filled image pixels,
  masked/zero spectral bins and spectral tail padding contribute their fill values.
  The score includes the patch flow Jacobian, not a raw-flux preprocessing Jacobian;
  it is not a physical-flux density or a missing-data likelihood.
* **`predict` Parquet (`predictions.parquet`):** `object_id`, plus per scalar `t`:
  * Continuous: `{t}_mean`, `{t}_std`, `{t}_q16`, `{t}_median`, `{t}_q84`,
    `{t}_highest_weight_component_center`, `{t}_entropy`, `{t}_n_modes`,
    `{t}_multimodal`, `{t}_weights`, `{t}_component_centers_phys`. Each center
    is the normalized component mean mapped through the sampling constraint and
    inverse scalar transform. Centers follow weight-array order; the highest-weight
    center is not a MAP estimate. `n_modes` is a heuristic, not a peak count:
    starting with the largest weight, it keeps components of weight ≥ 0.1 whose
    normalized centers are more than 2 scaled Euclidean units from all retained
    centers (each dimension scaled by the smaller component standard deviation).
    The count is at least one; `multimodal` means `n_modes >= 2`.
  * Categorical: `{t}_pred_class`, `{t}_confidence`, `{t}_entropy`, `{t}_probs`.
  * With `--teacher-forced` on patch targets: `reconstructed.npz` with `predicted`,
    `observed`, and `residual` (`observed - predicted`) in physical units after preprocessing.
    The flow decodes the entire latent span jointly, so later observed patches can affect earlier physical residuals.
* **`generate` directory:** `samples.npz` (physical arrays `[n, C, H, W]` for
  images, `[n, W]` + `lambda` for spectra), `manifest.json`, optional
  `scalars.parquet`, and optional quicklook `.png`s (`--plot`).
* **`embed` Parquet (`embeddings.parquet`):** `object_id`, `embedding` (`list<float>`
  of length `hidden_size`). `--pool none` writes one token array per object to NPZ;
  the adjacent `<npz_stem>_manifest.json` maps each original `object_id` to its array key.
