# Agentic Astronomer Recipes with AstroPTv3

Every recipe below composes the 6 core ML primitives (`inspect`, `nll`,
`predict`, `generate`, `embed`, `encode`/`decode`) over local Parquet/NPZ data
produced by upstream tools (LSDB, HF Datasets, `astropy`).

---

## 1. Survey Anomaly Hunt & Spatial/Spectral Localization

Rank a catalog slice with the same target spans and dimensions by normalized-token
NLL. The maps show patch contributions, including filled pixels/bins:

```bash
astropt nll --checkpoint <ckpt> --input field.parquet \
  --target legacy_north_g,legacy_north_r,legacy_north_z \
  --per-token --out anomaly_run/
```

Sort `anomaly_run/nll.parquet` by `nll_total` descending, then load
`per_token.npz` (`map_2d` for images, `lambda_patch` + `token_nll` for spectra)
to verify whether the anomaly is astrophysical (arc, tidal tail, unusual line)
or an artifact (bright star, footprint edge).

---

## 2. Probabilistic Cross-Match Verification (PMI)

Check whether a candidate optical counterpart actually matches a DESI/SDSS
spectrum (catches chance alignments and blended fibers):

```bash
# Unconditional NLL of the normalized spectrum tokens
astropt nll --checkpoint <ckpt> --input candidates.parquet \
  --given "" --target spectra --out nll_uncond.parquet

# NLL of the same spectrum tokens, conditioned on images
astropt nll --checkpoint <ckpt> --input candidates.parquet \
  --given legacy_north_g,legacy_north_r,legacy_north_z \
  --target spectra --out nll_cond.parquet
```

Compute $\text{PMI} = \text{nll\_total}_{\text{uncond}} - \text{nll\_total}_{\text{cond}} = \log p(\text{spectra} \mid \text{images}) - \log p(\text{spectra})$.
Here `spectra` denotes identical normalized target tokens (including fill and pad)
for the same object in both runs. Positive PMI means the image context raises the
model's score for this spectrum; it does not establish a physical association.

---

## 3. Modality-Conflict Detection & Classical-Fitter Critic

Compare posteriors inferred from each modality separately to spot lenses,
obscured AGN, or mismatched spectra:

```python
from astropt3 import AstroPTPipeline

pipe = AstroPTPipeline.from_pretrained("<ckpt>", device="cuda")
p_img  = pipe.predict(records, targets=["Z"], given=["legacy_north_g", "legacy_north_r", "legacy_north_z"])
p_spec = pipe.predict(records, targets=["Z"], given=["spectra"])
# Flag objects where |median_img - median_spec| > 3 * sqrt(std_img**2 + std_spec**2)
```

To sanity-check an external classical fitter (`ppxf`, `bagpipes`, line finder):

```python
critic = pipe.nll(
    records[:1],
    targets=["Z"],
    given=["legacy_north_g", "legacy_north_r", "legacy_north_z", "spectra"],
    overrides={"Z": classical_z_fit},
)
# High nll_Z means low model density at the fit's normalized redshift.
```

---

## 4. Redshift Hypothesis Profiling

Hold the observed target tokens (including fill and padding) fixed and compare
their model likelihood under different conditioning redshifts:

```python
z_grid = [0.1, 0.3, 0.5, 0.7, 0.9, 1.2]
profile = []
for z_val in z_grid:
    res = pipe.nll(
        records[:1],
        targets=["legacy_north_g", "legacy_north_r", "legacy_north_z", "spectra"],
        overrides={"Z": z_val},
    )
    profile.append((z_val, res["rows"][0]["nll_total"]))
# Lower nll_total = higher conditional likelihood for these normalized tokens.
```

---

## 5. Neural Residual Subtraction

Inspect differences between an observation and its teacher-forced reconstruction.
The flow uses the whole span; these are not held-out, next-patch errors. Use `generate`
with the target excluded from `given` if you need an independent prediction.

```bash
astropt predict --checkpoint <ckpt> --input targets.parquet \
  --given "" --target legacy_north_g --teacher-forced --plot --out recon/
```

---

## 6. Active Follow-Up Planning (Expected Information Gain)

Estimate how much observing a DESI spectrum would shrink redshift uncertainty
for an imaging-only target:

```python
img_bands = ["legacy_north_g", "legacy_north_r", "legacy_north_z"]
h_before = pipe.predict([rec], targets=["Z"], given=img_bands)["predictions"][rec["object_id"]]["Z"]["entropy"]

sim = pipe.generate([rec], targets=["spectra"], given=img_bands, n=8, temperature=1.0, seed=0)
entry = sim["samples"][rec["object_id"]]["spectra"]
sim_recs = [
    {
        **rec,
        "object_id": f"{rec['object_id']}_sim{i}",
        "spectrum": {
            "flux": entry["values"][i],
            "lambda": entry["lambda"],
            "mask": (entry["values"][i] != entry["values"][i]),  # all False
        },
    }
    for i in range(8)
]
post_after = pipe.predict(sim_recs, targets=["Z"], given=[*img_bands, "spectra"])
h_after = sum(p["Z"]["entropy"] for p in post_after["predictions"].values()) / len(sim_recs)
eig = h_before - h_after  # higher EIG => higher follow-up value
```

---

## 7. Pixel Attribution

Compute the sensitivity of the predicted normalized redshift mean to image flux:

```python
import torch

flux_t = torch.tensor(rec["image"]["flux"], dtype=torch.float32, requires_grad=True)
out = pipe.predict(
    [{**rec, "image": {**rec["image"], "flux": flux_t}}],
    targets=["Z"],
    given=img_bands,
    grad=True,
)
out["tensors"][rec["object_id"]]["Z"]["mean_norm"].sum().backward()
saliency = flux_t.grad.abs()  # [C, H, W] sensitivity map
```

---

## 8. Latent-Space Interpolation via `JetFormerFlow`

```python
enc = pipe.encode([rec_a, rec_b], modality="legacy_north_g")
z_mid = 0.5 * (enc[0]["z"] + enc[1]["z"])
mid_img = pipe.decode(z_mid, modality="legacy_north_g", positions=enc[0]["positions"], meta=enc[0]["meta"])
```
