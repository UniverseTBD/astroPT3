# AstroPTv3 architecture

*Background for anyone picking up the project. The operational counterpart is
[`training.md`](training.md).*

Training uses live LSDB access to YAML-configured catalogs and modality lists.
The training recipes combine Legacy Survey North, Legacy Survey South and HSC
image bands, galaxies-with-hats RGB images, DESI and SDSS spectra,
and 40 scalar modalities including PROVABGS and Galaxy Zoo vote fractions.
This document focuses on the survey-to-model contract.

## What this is

AstroPTv3 is a from-scratch suite of **multimodal astronomical
foundation models** spanning 15M–12B parameters, following a Pythia-style
checkpoint schedule so that scaling behaviour can be studied across
the whole family. The recipe combines two lineages:

- **AstroPT** (Smith et al.): autoregressive *next-token regression* over
  continuous embeddings of astronomical data — no quantization, no text
  vocabulary. The model predicts the next image/spectrum patch directly,
  via the jetformer (JetFormer/GIVT-style) flow + GMM regression head.
- **SmolLM3**: the transformer body — a modern decoder stack with grouped-
  query attention (GQA), RoPE with NoPE every 4th layer, RMSNorm, SwiGLU,
  and document-masked packed sequences.

The **Multimodal Universe** catalogs supply partially overlapping sources.
Each record contributes whichever configured modalities it carries; unmatched
right-side records remain separate objects. A join does not guarantee a complete
survey pass. The 15M–12B family studies how modeling changes with scale, not a
claim that every size has already been trained.

## From a survey source to a token sequence

Every training example ("object") is one astronomical source. The path from
survey data to model input (using LegacySurvey and DESI as examples):

1. **Record**: an MMU-schema dict. `image.flux` is float32 `(3, 160, 160)`
   (g/r/z bands); `spectrum` (when present) has 7781-bin `flux`, `lambda`,
   and `mask`. `data/catalog_stream.py` decodes live LSDB/HATS catalog rows
   into configured record keys; `data/nanotron_loader.py` packs them for training.
   Absent modalities stay absent.

2. **Physical normalization** (`data/band_registry.py`, ported from
   galactiktok `feat/norm`): image flux is normalized physically, keyed on
   the record's band names — rescale to LegacySurvey nanomaggies
   (zeropoint + pixel-area factors from the surveys' documentation) →
   clamp survey-flagged bright pixels (per-band `m_bright` ceiling) →
   `arcsinh(flux/0.01)` (flux in knee units: 0.01 nMgy = 10 picomaggies,
   so tokens are O(1)). No data-driven calibration; unknown bands
   raise, `rgb-*` composites are scaled by `RGB_SCALE` (5.0, matching the
   physical bands' token scale and inverted in `physical_inverse`). Invertible up to the clamp
   (`physical_inverse`). Spectra get the symmetric treatment
   (`data/spectral.py`, ADR 0007): masked and exact-zero bins zeroed → DESI f_λ converted
   to AB nanomaggies per-pixel (`f_ν = f_λ·λ²/c`; the DESI grid is a format
   constant, 3600–9824 Å × 0.8 Å, so the map inverts with no side info) →
   clamped to ±10,000 nMgy (`CLAMP_FNU_NMGY`) →
   `arcsinh(f_ν/10)` (knee = 10 nMgy, the fiber sky-noise scale). Invertible up
   to the clamp (`spectral_inverse`, which applies the matching symmetric token
   clamp before `sinh`); unknown grids raise.
   **Noise fill** (`packing.noise_fill`): exact-zero (no-data) image pixels
   are replaced with N(0, σ) noise at the channel's own pixel-noise level
   (floor 0.01), seeded on `(object_id, modality, epoch)`, because exact
   constants are point masses a continuous likelihood can drive to −∞. Masked,
   exact-zero, and tail-padded spectral bins use the same seeded pixel noise
   centered on the linearly interpolated local continuum (holding robust end
   medians on leading/tail padding) rather than zero, avoiding a spurious
   zero-flux mode while keeping invertibility on real bins unchanged.

3. **Patchify** (`tokenization.py`):
   - calibrated images → select a channel by its configured `band` label,
     crop to 96×96, then form **144 patches of 64 floats per band** (8×8),
     with integer positions restarting at zero for each band;
   - display RGB (`image_format: rgb`) → keep all three channels together.
     Galaxies-with-hats area-downsamples the full 256×256 frame to 96×96:
     **576 patches of 48 floats** (4×4×3);
   - spectra → pad 7781→7808 → **122 patches of 64 floats**, each with a
     *continuous* position: the patch's mean wavelength, normalized
     `(λ−3000)/7000`.

4. **Sequence assembly** (`data/packing.py::ObjectSequencer`): the
   physically normalized patches are **not** standardized per patch; losing
   each patch's mean and variance would break the flow's likelihood in patch
   space. Present modality spans are wrapped in frozen special tokens and
   shuffled in a deterministic order based on the source id and stream draw.
   Calibrated 2D image bands share the frozen `photon_2d` markers (`220–222`)
   and 1D spectra share `photon_1d` (`223–225`), distinguished purely by their
   continuous 8-D physical 4D coordinate boxes (`FourSpaceEmbedder`) while
   retaining per-modality masks, `pre_flow_noise_max`, and loss logging.
   Absent sources contribute no spans; a present cube must contain each
   configured band exactly once. A DESI spectrum contributes 122 patches and an
   optional scalar contributes one token.
   See [image categories](#image-categories-and-checkpoints) for the token budget.

5. **Packing** (`PackedCollator`): whole objects (never split) are packed
   greedily into fixed rows of `sequence_length` (4096);
   the tail is padded. Two invariants the model depends on:
   - `position_ids` restart at 0 for each object and **double as the
     document mask**: the HF model passes `attention_mask=None` and
     transformers builds the block-diagonal causal mask from the restarts;
     nanotron's flash-attention varlen path uses the same signal
     (`_use_doc_masking: true`). Pads get position 0, so each pad is its own
     one-token document, unable to attend to (or be attended by) anything.
   - flattened per-modality `values`/`positions` are concatenated in
     row-major (batch, time) order — exactly the order boolean-mask indexing
     produces — so the model aligns values to slots without index tensors.

### Image categories and checkpoints

| Source | Categories | Marker IDs | Tokens with BOS, image only |
|---|---|---|---:|
| Legacy North | `legacy_north_{g,r,z}` | 220–222 (`photon_2d`) | 439 |
| Legacy South | `legacy_south_{g,r,i,z}` | 220–222 (`photon_2d`) | 585 |
| HSC | `hsc_{g,r,i,z,y}` | 220–222 (`photon_2d`) | 731 |
| Galaxies-with-hats | `galaxies` (display RGB) | 23–25 | 579 |

Calibrated 2D image bands share `photon_2d` (`220–222`) and 1D spectra share
`photon_1d` (`223–225`); standalone display RGB (`galaxies`) and ADR 0008
scalars keep unique consecutive triplets. Training recipes use a 256-row
vocabulary; there is no text vocabulary. Historical survey/band bases (`2–4`,
`5–7`, `20–22`, `53–55`, `160–195`) stay reserved so auto-allocated scalars
never collide with them. HF and Nanotron checkpoints carry the same modality
definitions, including `band` and `image_format` where applicable. Calibrated
bands share one `photon_2d` encoder, flow, and GMM head (and spectra share one
`photon_1d` trio) conditioned on `FourSpaceEmbedder`; resume requires a
checkpoint with matching modality definitions.

The offline packing test puts each Legacy anchor on a separate object, with
HSC and RGB partners. The two image-only objects use 3640 of 4096 slots when
packed together. This checks length and packing arithmetic, not utilization
or throughput of the live training stream.

## The model

Both implementations share this spec (`modeling_astropt3.py` is the readable
reference):

- **Input assembly**: `embed_tokens(input_ids)` over the modality vocabulary, plus
  *additive* deltas built by `astropt3.modalities.embed_modalities`:
  - Calibrated 2D image bands (`photon_2d`) and 1D spectra (`photon_1d`) add
    `encoder_g(z) + obs_embed(box)` at `mask` and target-box `query_embed(box)`
    at `left_shift_mask(mask)` via the shared `FourSpaceEmbedder`, so every
    transformer layer sees the next token's 4D physical box.
  - Standalone display RGB (`galaxies`) adds `encoder_m(z) + pos_embeds[m](pos)`;
    scalars add `encoder_m(value)` directly onto their unique token embedding.
- **Flows and heads**: shared `JetFormerFlow` + `Encoder` + `GMMHead` for
  `photon_2d` and `photon_1d` (span-independent batched flows conditioned on
  `FourSpaceEmbedder`), plus one standalone flow/head for display RGB
  (`galaxies`). Scalars bypass flows: continuous scalars use a `GMMHead` on
  raw normalized values; categorical scalars are one-hot on input and use a
  `CategoricalHead` with cross-entropy.
- **Body**: the stock SmolLM3 decoder stack, consuming `inputs_embeds`.
  RoPE θ=100k, **NoPE every 4th layer** (`no_rope_layer: 4` /
  `no_rope_layer_interval: 4`), GQA, RMSNorm ε=1e-6, SwiGLU, bf16 training.
- **Loss**: the exact patch-space likelihood `mean(NLL_GMM(z) - logdet)`
  (may be negative) computed at positions **one to the left** of each
  modality token — `<|begin_m|>` predicts patch 0, patch *i* predicts patch
  *i+1* (AstroPT's `starts−1` alignment, implemented via `left_shift_mask`).
  Each family (image, spectrum, scalar) takes one mean over all of its
  tokens, so a modality counts in proportion to its tokens in the batch;
  image and spectrum token NLLs are first divided by the modality's
  `input_size` (nats per dimension), so patch size does not set the weight.
  Present families combine at 1:1:0.1. Per-modality losses are logged as raw
  per-token means. Special tokens and pads carry no loss.
- **Init**: stock SmolLM3 `_init_weights`, normal(0, 0.02).

### Size family (`alpha-2` ladder, no vocab head)

The 15M, 85M, 190M, 450M, 1B, 2.7B, 7B, and 12B model configs live in
`configs/model/` (every rung uses `head_dim=128`, `8× d_model` SwiGLU FFN,
and `num_hidden_layers % 4 == 0` for complete `NoPE/4` cycles; see
`EXPERIMENTS.md` §16). `scripts/count_params.py` calculates their **current**
parameter totals, including JetFormer modality modules, and checks the
nominal-size tolerance. The configuration ladder is not evidence of a
completed training or scientific scaling study at every size.

## Two implementations, one weight source of truth

- **nanotron fork** (`Smith42/nanotron`, branch `astropt3`, git submodule at
  repo root `nanotron/`): the *training* implementation.
  `src/nanotron/models/astropt3.py` is the branch's Qwen2/SmolLM3 stack with
  the vocab-embedding block replaced by modality markers and continuous payloads, and
  the lm_head + sharded-CE loss replaced by modality flows/GMM heads +
  masked exact-likelihood loss.
  `run_train.py` gains an `astropt3_streaming` dataset type that calls back
  into this package's `data/nanotron_loader.py`.
- **transformers implementation** (`src/astropt3/`): the release/probing
  artifact and CPU test target. `import astropt3` registers the Auto
  classes, so `AutoModel.from_pretrained(<converted checkpoint>)` works.
- **Converters** (`nanotron/tools/astropt3/convert_{nanotron_to_hf,
  hf_to_nanotron}.py`): every released checkpoint is converted
  nanotron→HF, exactly as SmolLM3 ships. The conversion roundtrip is
  bitwise; *forward* parity between the two stacks is bf16-tolerance only,
  because nanotron applies RoPE at absolute packed-row positions while HF
  restarts per object (RoPE is relative, so attention agrees, but float
  trajectories differ), and flash-attn vs sdpa kernels differ.

The design rule that keeps this manageable: **all modality/packing logic
lives in `astro/`**; the fork only consumes flat micro-batch dicts
(`{m}_values`, `{m}_positions`, `{m}_indices`, `input_ids`, `position_ids`,
`cu_seqlens` — flat because nanotron's device mover only transfers top-level
tensors).
`nanotron_loader.py` must stay importable without nanotron installed.

## Parallelism semantics

- **PP = 1 everywhere** (asserted). Even the 12B fits without pipeline
  stages (~25.6GB bf16 weights /TP4 + ZeRO-1 optimizer shards, staying
  intra-node on 4-GPU nodes); this keeps
  modality tensors on every rank and avoids pipeline complexity.
- **TP**: the transformer body shards as upstream. The tiny modality
  encoders/decoders/position-embedders stay **replicated** across TP ranks,
  riding nanotron's stock tied-parameter mechanism
  (`mark_unsharded_params_as_tied_across_tp`, `reduce_op=AVG` when `TP > 1`
  so nondeterministic GPU backwards cannot drift replicated weights, and
  `reduce_op=None` at `TP = 1`; `scripts/tp2_grad_check.py` asserts this).
  This is why **`tp_mode: ALL_REDUCE` is asserted by the model**:
  REDUCE_SCATTER would shard the hidden stream over the sequence and break
  replication.
- **DP + ZeRO-1**: standard data parallelism with optimizer-state sharding.
  Note that the flattened modality tensors have *different shapes on each DP
  rank* (different objects → different patch counts), which is why
  `general.ignore_sanity_checks: true` is required — nanotron's DP
  input-difference check all-gathers tensors assuming equal shapes.
- **Live survey source**: `data/catalog_stream.py` delegates matching and
  iteration to LSDB PR #1584, then decodes configured survey payloads.
  `data/nanotron_loader.py` packs those records inside torch DataLoader workers.
  Generation uses the same stream; all callers require explicit catalog lists.
  Seeds separate consumers, but there is no cross-rank ownership or exact record
  coverage guarantee. Stream details belong to the active run config and
  [training guide](training.md), not the model contract.

## Training routine

Pythia-style, adapted to a smaller corpus:

- bf16, fused AdamW (β=0.9/0.95, ε=1e-8), weight decay 0.1 on ≥2D params
  (norms excluded), grad clip 1.0, fp32 gradient accumulation.
- LR: WSD 80/20 schedule (locked in; see [`../EXPERIMENTS.md`](../EXPERIMENTS.md) §17) —
  2,000-step linear warmup, constant plateau to 80% of `train_steps`, linear
  decay to 0.0 (explicit `lr_decay_steps`).
  Peak LR by size: 6e-4 (15M–190M), 2e-4 (450M–1B), 1e-4 (2.7B), 5e-5 (7B–12B) (#125, Olmicro 2-anchor calibration).
- Uniform ladder horizon: `GBS = 2,097,152` tokens (512×4096) × `100,000`
  steps (`209.7B` padded slots, `~167B` non-pad at `~80%` packing fill; `echo_factor: 4`)
  across `15M–12B` (`80,000`-step plateau, `20,000`-step linear decay). Live LSDB
  partition sampling is cursorless and does not define a complete corpus epoch.
- **Checkpointing**: `checkpoint_schedule: pythia` saves at steps
  1, 2, 4, …, 512 and then every `checkpoint_interval` (1000) — the log2-
  spaced early checkpoints are what make learning-dynamics studies possible.
  Checkpoints hold model/optimizer/scheduler/RNG weight state only: the
  cursorless LSDB stream restarts fresh on resume.
- **Evaluation (deferred)**: `astropt3.eval` provides pure
  model-side functions over provided records/objects/batches (`evaluate`,
  `embed_objects`, `ridge_r2`, `scalar_head_metrics`, sampling/rendering).
  Source-backed evaluation and checkpoint sweeps are not currently wired.

## Roadmap context

Current work is on the 85M multimodal pilot, ahead of full size-ladder
scale-up. See [`../EXPERIMENTS.md`](../EXPERIMENTS.md) for experiment results and
loader measurements.
