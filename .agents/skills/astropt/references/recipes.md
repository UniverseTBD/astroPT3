# Agentic Astronomer Recipes with AstroPTv3

Every recipe below composes the 6 core ML primitives (`inspect`, `nll`,
`predict`, `generate`, `embed`, `encode`/`decode`) over local Parquet/NPZ data
produced by upstream tools (LSDB, HF Datasets, `astropy`).

---

## 1. Survey Anomaly Hunt & Spatial/Spectral Localization

Rank a catalog slice by exact NLL, then inspect localized 2D/1D surprise maps:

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
# Unconditional spectrum NLL: -log p(spectra)
astropt nll --checkpoint <ckpt> --input candidates.parquet \
  --given "" --target spectra --out nll_uncond.parquet

# Image-conditioned spectrum NLL: -log p(spectra | images)
astropt nll --checkpoint <ckpt> --input candidates.parquet \
  --given legacy_north_g,legacy_north_r,legacy_north_z \
  --target spectra --out nll_cond.parquet
```

Compute $\text{PMI} = \text{nll\_total}_{\text{uncond}} - \text{nll\_total}_{\text{cond}} = \log p(\text{spectra} \mid \text{images}) - \log p(\text{spectra})$.
Positive PMI supports a true physical association; near-zero or negative PMI
flags a likely mismatch or fiber contamination.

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
# High nll_Z flags a classical fit outside AstroPT's posterior support.
```

---

## 4. Bayesian Redshift / Hypothesis Profiling

Score the **full continuous data likelihood** across a grid of physical
hypotheses instead of relying on a single scalar token:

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
# Lower nll_total = higher log-evidence log p(obs | Z=z_val).
```

---

## 5. Neural Residual Subtraction & Spiral Outskirts Inpainting

Model-free residual image/spectrum (neural Sérsic/GALFIT analogue):

```bash
astropt predict --checkpoint <ckpt> --input targets.parquet \
  --given "" --target legacy_north_g --teacher-forced --plot --out recon/
```

Keep the central $k$ center-outward spiral patches fixed and sample plausible
outskirts (to test whether outer structure is expected host or companion/arc):

```bash
astropt generate --checkpoint <ckpt> --input targets.parquet \
  --target legacy_north_g --prefix legacy_north_g=36 --n 4 --plot --out outskirts/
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

## 7. Differentiable MAP Denoising & Pixel/Wavelength Attribution

Use exact $\nabla_x \log p(x \mid \text{context})$ as a Bayesian prior:

```python
import torch

x = torch.tensor(noisy_spec_flux, dtype=torch.float32, requires_grad=True)
opt = torch.optim.Adam([x], lr=1e-2)
for _ in range(50):
    opt.zero_grad()
    rec = {**base_rec, "spectrum": {**base_rec["spectrum"], "flux": x}}
    prior_nll = pipe.nll([rec], targets=["spectra"], given=img_bands, grad=True)["loss"]
    data_nll = 0.5 * ((x - y_obs) ** 2 * ivar)[~mask].sum()
    (data_nll + prior_nll).backward()
    opt.step()
```

Or compute pixel attribution of a redshift prediction:

```python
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
