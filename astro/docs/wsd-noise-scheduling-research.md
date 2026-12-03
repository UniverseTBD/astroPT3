# WSD and JetFormer noise: evidence for issue #123

**Brainstorming, not implementation.** [Issue #123](https://github.com/UniverseTBD/astroPT3/issues/123) identifies two noises sharing `step/train_steps`: pre-flow RGB-galaxy noise is cosine σ=0.20→0; post-flow conditioning noise is linear σ=0.1→0 across patch modalities. The [shared noise helper at `89dfef3`](https://github.com/UniverseTBD/astroPT3/blob/89dfef3b5a7e6e0a1d466357f1191922f71b3d47/astro/src/astropt3/modalities.py#L388-L394) and [Nanotron trainer at `b1759aa`](https://github.com/Smith42/nanotron/blob/b1759aa9ed1a0a7c9c459a7f245c2e30a3df2ce3/src/nanotron/trainer.py#L652-L653) confirm that description.

**Goal: best cooled endpoints, not useful uncooled checkpoints.** Proposal **2** is a serious simplest baseline: hold both noises through the plateau, then anneal on each cooldown branch. Proposal **1** tests whether earlier clean-target exposure improves endpoints, particularly with shorter cooldowns; **3** tests removing both corruptions early. None is literature-validated for AstroPT. Clean plateau likelihood alone is not a reason to prefer the split.

## 1. What JetFormer actually establishes

**Pre-flow data curriculum: strong direct evidence, but horizon-dependent.** JetFormer ([J], §3.2.1) adds Gaussian RGB noise with cosine standard deviation over the *whole training duration*, not an early bootstrap interval. Section 4 specifies σ=64→0 in uint8 pixel units for ImageNet and 64→3 for image–text training. This augmentation is distinct from uniform dequantization; the model is not conditioned on its magnitude.

- **Table 2**, 100-epoch JetFormer-B: curriculum gives FID **7.84**, NLL **3.14** bits/dimension; removing it gives **44.71**, **3.05**. Thus better teacher-forced likelihood can accompany dramatically worse free-running samples.
- **§4.2:** initial σ=128/64/32/0 yields FID **8.62/7.84/8.59/44.71**. This supports tuning magnitude, not assuming more noise is better.
- **Appendix C, Table 8:** curriculum runs reach NLL **3.06/3.04** after **500/1000 epochs**, versus **3.05** without curriculum at 100 epochs. This is *not* a matched-compute demonstration that the NLL cost disappears.
- **Appendix C, Figure 5:** COCO fine-tuning starts at σ=3 and ends at 0, 1, or 3. Zero gives best NLL but worst FID. Constant **low** RGB noise during fine-tuning is therefore represented; a prolonged **high-noise WSD plateau** is not.

**Post-flow noise: fixed-noise precedent, weaker causal evidence.** Section 4 reports Gaussian latent noise σ=0.3, motivated by GIVT posterior sampling; it does not describe latent annealing or a fixed-versus-decayed latent-noise ablation. The pinned authors’ release [C] is more specific: it samples each example’s σ uniformly in [0,0.3], with a fixed upper bound, only for image-generation sequences. Crucially, it overwrites `image_tokens` before both model input and `pdf.log_prob(image_tokens)`—**targets are noisy too**, despite the robustness-oriented comment. The release uses cosine LR, not WSD [I]. This establishes a constant latent-corruption *recipe*, not validation of AstroPT’s conditioning-only plateau or joint LR/noise cooldown.

GIVT ([G], §§3.1–3.2, Appendix C.1) samples VAE posterior latents and models those sampled sequences. That is not an annealed, conditioning-only perturbation of deterministic flow latents. Its Appendix B, Figure 8 also warns that lower NLL need not mean lower sampling FID.

## 2. What WSD establishes—and does not

- **MiniCPM ([M], §§4.2–4.3, Figures 5–6):** continue the high-LR trajectory and branch decay runs from stable checkpoints. In its 0.036B experiments, roughly **10% decay** suffices while **2.5%** falls short. Its production decay also changes the data mixture (§§5–6), so not every reported gain isolates LR.
- **Hägele et al. ([H], §3.2, Figures 3–6):** constant LR plus cooldown matches tuned cosine; around **10–20%** cooldown works in their shorter experiments, and **5%** nearly matches cosine on a 20B-token run. The `1−√u` cooldown outperforms linear in their comparisons. **§5, Figure 12** validates branched scaling experiments at matched token counts; their setup saves about half the compute. These are empirical ranges, not a universal cooldown fraction.
- **Wen et al. ([W], §3.4; §5):** the river-valley account concerns **stochastic-gradient noise**, not injected pixel/latent corruption. Its assumptions do not prove joint noise/LR annealing. WSD-S resumes decayed checkpoints, unlike ordinary branched WSD; it is a separate strategy.

**None tests joint LR/augmentation-noise cooldown.** Horizon-independent training prefixes are supported; horizon-independent optimal hyperparameters are not guaranteed. Also distinguish WSD from schedule-free optimizers: [H] (§4.2, Figure 11) finds momentum-sensitive schedule-free AdamW matched or beaten by cooldown in the tested settings, not universal optimizer inferiority.

## 3. Comparing the proposals: transfer hypotheses

| Proposal | Rationale | Main uncertainty/risk |
|---|---|---|
| **1. RGB cosine→0 by 4,000 steps; latent constant then cooldown** | Gives fine-detail learning more time before a short final cooldown while retaining prefix corruption. | **4,000 has no identified primary support.** JetFormer did not test compressed early RGB annealing; its constant latent recipe differs in targets and sampling law. Endpoints before step 4,000 would still have RGB curriculum noise under this rule. |
| **2. Both constant through plateau, then cooldown** | Simplest shared phase policy; an extendable prefix with a stationary corruption law. A sufficiently long cooldown might recover the best endpoint. | Defers clean-data training and increases corruption dose. Whether cooldown can remove the smoothing penalty while LR falls is untested, not disproven. |
| **3. Both decay over fixed early budgets** | Eventually trains with neither extra target nor conditioning corruption; also horizon-independent. | Removes potential autoregressive robustness training early; JetFormer’s results caution against selecting solely on NLL. No direct ablation establishes equivalence. |

**Objective distinction:** pre-flow additive noise approximately convolves the training-data distribution with a Gaussian; invertibility does not restore the original targets. With RGB noise removed but latent conditioning corruption retained, the objective still contains `Eε[−log p(z_i | z_<i+ε)]`, not clean-conditioning MLE. “Clean” means **zero extra curriculum noise**, retaining RGB dequantization. Natural-image FID benefits do not establish preservation of astronomical flux, faint structure, or calibrated uncertainties; uint8 σ=64 cannot calibrate normalized-flux σ=0.20.

## 4. Minimal discriminating study

Start with **2 versus 1**, branching at multiple cooldown lengths; add **3** as an early-removal control if affordable. Keep a fixed-horizon current-recipe control. Compare cooled clean held-out likelihood **and** free-running samples/physical statistics at equal total token budgets, including cooldown tokens. Different plateau histories require separate trunks; shared-checkpoint branches isolate only subsequent cooldown choices. An **LR-only cooldown with latent noise retained** versus **LR-plus-latent cooldown** directly tests latent annealing. The missing result is whether joint cooldown recovers equally good endpoints, and how its required length changes with plateau duration.

**Dose confound—our derivation, not a paper result:** with identical maxima, total duration, and constant exposure rate, normalized integrated variance `∫σ(t)²dt/(T·σ_max²)` is 3/8 for full-horizon cosine σ and 1/3 for linear σ. Holding noise for 80% then using the same decay over 20% gives **0.875** and **0.8667**: **2.33×** RGB and **2.6×** latent dose. Recipe selection may accept this confound; a timing-mechanism claim needs dose controls. These integrals are not an effective-regularization law.

Specify early horizons as **consumed-token budgets**, e.g. `D_early=4000×B_reference`, where `B_reference` is global non-padding tokens per optimizer update, rather than silently preserving 4,000 updates across batch/accumulation changes. Track RGB-eligible exposure and modality mix as well as total non-padding tokens; equal token budgets do not imply equal optimizer dynamics. This is a transfer recommendation, not a published noise-scaling law.

Consider finishing noise annealing *before* LR reaches its floor, leaving clean-conditioning adaptation time. This is unvalidated; [D] (§4.2) supplies the narrower observation that near-zero-LR final batches have negligible influence.

## Sources and limits

[J]: https://arxiv.org/html/2411.19722v2
[G]: https://arxiv.org/html/2312.02116v4
[M]: https://arxiv.org/html/2404.06395v3
[H]: https://arxiv.org/html/2405.18392v3
[W]: https://arxiv.org/html/2410.05192v3
[D]: https://arxiv.org/pdf/2508.01483v1
[C]: https://github.com/google-research/big_vision/blob/9c006bfbfb443d6da8aa3bbc6a7a380f54fc190b/big_vision/trainers/proj/jetformer/train.py#L345-L457
[I]: https://github.com/google-research/big_vision/blob/9c006bfbfb443d6da8aa3bbc6a7a380f54fc190b/big_vision/configs/proj/jetformer/jetformer_imagenet2012.py#L141-L190

Primary papers: **[JetFormer][J]**, **[GIVT][G]**, **[MiniCPM][M]**, **[Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations][H]**, **[Understanding Warmup-Stable-Decay Learning Rates][W]**, **[Training Dynamics of the Cooldown Stage][D]**. D’s HTML was unavailable (404); its PDF was read. No cited paper remained inaccessible. Release code is not proof of historical-run identity.

Project caveats checked at `89dfef3`: H4 toggled corruption at **evaluation**, not retraining; `astro/docs/training.md` §6 explicitly marks 85M calibration **pending**; `astro/tests/test_alpha2_recipe.py` tests scheduler resume with unchanged settings, not a changed cooldown. The live stream is cursorless, so exact schedule-continuity/replayed-batch checks and statistical live-run agreement are separate tests. No training or implementation was performed, and the targeted code inspection was not a full audit. Only this research note was written.
