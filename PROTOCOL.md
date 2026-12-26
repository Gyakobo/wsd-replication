# Experiment protocol

**Working title:** Choosing a learning-rate schedule on a small compute budget: a single-GPU replication of warmup–stable–decay versus cosine

**Target venue:** *Algorithms* (MDPI). Fallback: *Computers* (MDPI).

**Paper replicated:** Hägele, Bakouch, Kosson, Ben Allal, Von Werra, Jaggi (2024). *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations.* NeurIPS 2024. arXiv:2405.18392.

This file is written before any main-sweep result exists. Everything in Sections 3–5 is fixed in advance. Anything changed later goes in the change log at the bottom, with the reason.

---

## 1. Question

Hägele et al. argue that the cosine learning-rate schedule, the default for LLM pretraining, can be replaced by **WSD**: hold the learning rate constant, then drop it to zero in a short cooldown at the end. Their evidence comes from 33M–8B-parameter models trained on SlimPajama and FineWeb, with batches of about 0.1M tokens or more.

**Do their claims hold for a 30M-parameter GPT trained on TinyStories, with batches of 8k tokens, on one consumer GPU (RTX 3070 Ti, 8 GB)?**

## 2. Claims tested

The section and figure numbers refer to Hägele et al. (arXiv v3).

| ID | Claim | Source |
|---|---|---|
| C1 | A cosine schedule is optimal only when its cycle length matches the training length. Mid-run checkpoints of a longer cosine run have higher loss than cosine runs trained to that length. | §2, Fig. 1 |
| C2 | A constant LR with a 20% **linear** cooldown matches a tuned cosine schedule at every training length. | §3.2, Fig. 3, Takeaway 1 |
| C3 | A **1−sqrt** cooldown beats a linear one, and the gap grows with training length. | §3.2, Fig. 4, Takeaway 2 |
| C4 | Cooldown length matters. 10–20% cooldowns beat cosine, gains plateau beyond about 20%, and a 5% cooldown nearly matches cosine. | §3.2, Figs. 5–6, Takeaway 3 |
| C5 | Both schedules are about equally sensitive to the LR, and the best WSD peak LR is about **half** the best cosine peak LR. | §3.2, Fig. 3 (right) |
| C6 | One constant-LR run plus post-hoc cooldowns reaches the same losses as separately trained cosine runs at each length, for much less compute. | §5, Figs. 12–13, Takeaway 6 |
| Side | Annealing cosine to 0 rather than to 10% lowers the final loss. | §3.2 |

Out of scope: stochastic weight averaging (§4.1), the schedule-free optimizer (§4.2), downstream benchmarks (§3.3) and 1B/8B scale-up. Small models trained on TinyStories have no meaningful downstream benchmarks.

## 3. Setup (fixed)

| | This study | Hägele et al. |
|---|---|---|
| Model | GPT, 6 layers, 6 heads, width 384, context 256, tied embeddings (~30M parameters) | Llama-style, 33M–360M (210M for most comparisons) |
| Data | TinyStories, GPT-2 BPE, 474M training tokens; no token is seen twice in any run | SlimPajama 6B |
| Batch | 32 sequences × 256 tokens = 8,192 tokens | 200 × 512 ≈ 0.1M tokens |
| Optimizer | AdamW, β = (0.9, 0.95), weight decay 0.1 (matrices only), gradient clipping 1.0 | same |
| Warmup | 300 steps, linear | 300 steps |
| Cosine | decays to 10% of peak (and to 0 in the side experiment) | 10% of peak |
| WSD | constant after warmup, cooldown to 0, linear or 1−sqrt | same |
| Precision | bf16 autocast, TF32 matmuls | bf16 |
| Lengths | 3k, 6k, 12k, 24k steps (25M–197M tokens) | various |

**Evaluation.** The "small" evaluation, used for curves, runs every 200 steps on 20 fixed batches of 32 sequences. The **final loss** used in every comparison is a "big" evaluation on 200 fixed batches of 32 sequences (1.6M tokens). It is the same set of sequences for every run.

**Pairing.** For a given seed, every run starts from the same initial weights and sees the same batches in the same order, whatever its schedule (`train.py`, `Sampler`). Every comparison is therefore a paired difference within a seed.

**Trunk and branches.** For each seed there is one constant-LR trunk run (19,200 steps), which saves checkpoints (model, AdamW state and data-sampler state) at every step where a cooldown begins. Each WSD run is a branch: it loads the checkpoint at its cooldown start and trains only the cooldown. Because WSD equals the constant schedule before the cooldown, a branch is the same run as a from-scratch WSD run. This is tested to be bit-identical on CPU in fp32 (`tests/test_branch.py`) and checked once on the GPU in the main sweep.

## 4. Runs

| Sweep | What | Runs | GPU-hours (est.) |
|---|---|---|---|
| `0_pilot.yaml` | Timing and branch check, 600 steps | 4 | 0.1 |
| `1_lr_sweep.yaml` | Cosine and WSD (20% linear) at 6k steps; peak LR ∈ {3e-4, 6e-4, 1.2e-3, 2.4e-3, 4.8e-3}; seeds 0–1 | 20 | 3.3 |
| `2_main.yaml` | For seeds 0–2: cosine at 3k/6k/12k/24k; cosine-to-0 at 12k; trunk; 20% linear and 1−sqrt cooldowns at all four lengths; 5/10/40/60% cooldowns of both shapes at 12k. Plus one from-scratch WSD run as a validity check. | 67 | ~10.5 |
| `3_extra_seeds.yaml` | **Only if needed** (see §5): seeds 3–4 for C2/C3 | 26 | ~5.5 |

**LR selection.** For each schedule, the peak LR with the lowest mean final loss over seeds 0–1 in the LR sweep is used in every later run (`python analyze.py pick_lr`). If the best LR is at the edge of the grid, the grid is extended by one point in that direction before anything else runs.

## 5. Analysis and decision rules (pre-registered)

The outcome is the paired difference in final loss (nats), reported as the mean over seeds with a 95% t-interval. The **equivalence margin is ±0.02 nats**, the same margin as our earlier compression study.

- **"Matches"** claims (C2, the 5% part of C4): *equivalent* if the whole 95% CI lies inside ±0.02, *better* or *worse* if the CI lies entirely below or above 0 without being equivalent, otherwise *inconclusive*.
- **"Beats"** claims (C3, the 10–20% part of C4, the side experiment): *reproduced* if the CI lies entirely below 0, *contradicted* if entirely above 0, otherwise *inconclusive*.
- **C1:** *reproduced* if the mid-run-checkpoint minus matched-run CI lies entirely above 0.
- **C3, gap growth:** the paired (sqrt − linear) gap at 24k minus the gap at 3k; *reproduced* if its CI lies entirely below 0.
- **C4, plateau:** the 40% minus 20% cooldown CI lies inside ±0.02.
- **C5:** reported descriptively: the ratio of the best LRs, and the loss curves over the LR grid. With a factor-of-2 grid, "about half" means a ratio of 0.5, and a ratio of 1 is reported as not reproduced.
- **C6:** compute fraction = (trunk steps + cooldown steps) / (sum of cosine run lengths). Reproduced if that fraction is < 1 **and** C2 is equivalent or better at every length.

**Extension rule.** If C2 or C3 is *inconclusive* at any length with 3 seeds, run `3_extra_seeds.yaml` once (seeds 3–4) and report the 5-seed result as primary, saying so in the paper. No further seeds are added after that.

**Divergence.** A run whose validation loss becomes non-finite is recorded as diverged. It is excluded from paired comparisons and reported in a table.

**Validity check.** The branched and from-scratch WSD runs (12k steps, seed 0) should differ by less than 0.005 nats, which is bf16/GPU noise. A larger gap is reported and investigated before the paper is written.

## 6. Outputs

`python analyze.py report` writes `analysis/claims.md` and `analysis/claims.json` (a verdict for every claim) and four figures: `loss_vs_length.png` (C1–C3), `cooldown_length.png` (C4), `lr_sweep.png` (C5) and `curves_12k.png` (example training curves).

## Change log

- (none yet)

---

# Extension v2 (written 2026-12-09, before any v2 run)

v1 was rejected by *Algorithms* without a stated reason. v2 adds experiments, all decided here
before any v2 run. v1's runs, decision rules and verdicts are unchanged; v2 reuses v1 runs where
the setting is identical.

## Scope, and overlap with the loss-curve-laws study

The same author's study of loss-curve laws (github.com/Gyakobo/loss-curve-laws, Zenodo
10.5281/zenodo.24991393, under review) trains this GPT on TinyStories and FineWeb-Edu at
4×256, 6×384, 8×512 and 10×640, at batch 32 × 256 and weight decay 0.1, and fits laws to the
loss curves. To keep the two studies distinct, v2 varies only what that study holds fixed:
**batch size, peak LR per horizon, the decay-to-zero baselines' own LRs, weight decay and the
cooldown shape**, plus one model size it does not use (**12×768**). No v2 run repeats one of
its configurations, and no result of it is used here. The paper cites it and says so.

## Research questions and decision rules

Statistics, margin (±0.02 nats) and verdict wording as in v1 (paired by seed, 95% t-intervals).

- **RQ9 – optimal LR vs horizon** (Bjorck et al., ICLR 2025: longer training needs a smaller LR).
  LR sweeps at 3k, 12k and 24k steps (stage A1; 6k is v1's sweep), cosine {1.2, 2.4, 4.8}e-3 and
  WSD-20%-linear {0.6, 1.2, 2.4}e-3, seeds 0–1. *Reproduced* for a schedule if its best LR at 24k
  is lower than at 3k; *contradicted* if higher; same grid point = *inconclusive* (grid ×2).
  Also reported: the WSD/cosine best-LR ratio per horizon (v1 C5: 0.5 at 6k).
- **RQ10 – C2 with per-horizon tuning.** Best WSD minus best cosine at each horizon, seeds 0–1:
  descriptive only (two seeds), reported with both per-seed differences.
- **RQ11 – cooldown length × batch size** (tests v1's own explanation that small batches favour
  longer cooldowns). Batches of 32 (v1), 64, 128 and 256 sequences at a fixed budget of 98.3M
  tokens (v1's 12k steps), warmup fixed in tokens (300 steps at batch 32). Each batch's peak LRs
  are tuned (stage A2, seed 0): cosine {1.2, 2.4, 4.8, 9.6}e-3, WSD {0.6, 1.2, 2.4, 4.8}e-3.
  Cooldowns of 10/20/40/60/80 %, linear and 1−sqrt, seeds 0–2 (stage B2; batch 32 reuses v1
  and adds 80 %). Primary test: Δ(b) = loss(40 %) − loss(20 %), paired within batch;
  *reproduced* if Δ(256) − Δ(32) has a 95% interval entirely above 0 (Welch-style, df =
  min(n)−1), for each shape separately; also reported: whether Δ rises monotonically with
  batch, and the best cooldown fraction per batch.
- **RQ12 – WSD against decay-to-zero baselines.** Cosine-to-0 and linear-to-0 (D2Z; Bergsma et al.,
  ICLR 2025), each at its own LR tuned at 12k (stage A1: {1.2, 2.4, 4.8}e-3, seeds 0–1), at 3k,
  6k, 12k and 24k steps, seeds 0–4 (stage B1). Compared with v1's WSD (20%, both shapes,
  seeds 0–4) by the equivalence rule. This settles v1's open point that cosine-to-0 removes
  most of WSD's lead.
- **RQ13 – weight decay.** Weight decay 0 and 0.3 (v1: 0.1) for cosine-to-10% and WSD 1−sqrt 20%
  at 12k, seeds 0–2, at v1's LRs (not re-tuned; stated as a limitation). Equivalence verdict per
  weight decay; does the WSD-vs-cosine verdict change?
- **RQ14 – a larger model.** 12×768 (~124M parameters), 12k steps. LRs from a 6k-step sweep
  (stage A3, seed 0): cosine and WSD {3, 6, 12}e-4. Then seeds 0–2: C2 (equivalence), C3
  (sqrt beats linear), cosine-to-0 vs cosine-to-10%, WSD vs cosine-to-0, and the best-LR ratio.
- **RQ15 – cooldown shape.** A half-cosine cooldown, (1 + cos πp)/2, beside linear and 1−sqrt at
  20% and 40% of 12k steps, seeds 0–4. Direction-neutral verdicts: which shape is lower, if
  either clearly is.

- **RQ16 – warmup length.** Warmup of 100, 1000 and 3000 steps (v1: 300) for cosine-to-10% and
  WSD 1−sqrt 20% at 12k, seeds 0–2, at v1's LRs. Equivalence verdict per warmup, and each
  schedule's change against its own 300-step run.
- **RQ17 – four times longer training.** 48k steps (393M tokens, under one epoch), seeds 0–2, at
  v1's LRs (cosine, WSD) and the 12k-tuned LRs (cosine-to-0, linear-to-0): C1 (mid-run cosine
  checkpoints at 6k/12k/24k), C2, C3, and WSD vs both decay-to-zero baselines, same rules as v1.
- **RQ18 – a second corpus.** WikiText-103 (GPT-2 BPE, ~120M training tokens; not used in any other
  study of this setup). LRs from a 6k-step sweep (stage A4, seed 0): cosine {1.2, 2.4, 4.8}e-3,
  WSD {0.6, 1.2, 2.4}e-3. Then 12k steps, seeds 0–2: C2, C3, cosine-to-0 vs cosine-to-10%, WSD vs
  cosine-to-0 and linear-to-0 (both decay-to-zero runs at the cosine LR, not re-tuned), and the
  40% vs 20% cooldown (direction-neutral).
- **RQ19 – extending a finished run** (Hägele et al., §2: re-warming a cosine run causes a loss
  spike and recovers slowly). v1's 12k cosine runs are continued to 24k by a linear re-warmup
  (300 or 1200 steps) back to the peak and a new cosine to 10%; compared with v1's 24k WSD
  (1−sqrt 20%), which continues its constant trunk instead. *Reproduced* if re-warmed minus WSD
  has a 95% interval entirely above 0. Also reported: re-warmed minus cosine trained for 24k from
  the start, and the spike (largest validation loss within 2000 steps after 12k, minus the loss
  at 12k), descriptive.

**Grid-edge rule (all LR sweeps):** if a best LR lies at the edge of its grid, one more LR is
added beyond that edge (same seeds) before stage B, and the pick is redone.

**Checkpoints:** where a v1 trunk's checkpoint is gone, `sweep.py` re-trains that trunk up to the
needed cooldown start (into results_retrunk/). In bf16 on the GPU this is not bit-identical to the
original trunk, so such branches are statistically, not exactly, the v1 trunk's continuations.
`tests/test_v2.py` checks exact equality of branch and from-scratch runs with the new settings
(weight decay 0, scaled warmup, cosine cooldown) in fp32 on CPU.

## Runs and compute

`python scripts/make_v2_configs.py` writes the sweep files. Estimates (RTX 3070 Ti, 0.11 s/step
at batch 32, scaled by batch and parameter count; refined by the pilot):

| file | stage | GPU-hours |
|---|---|---|
| v2_0_pilot.yaml | timing, branch checks | 0.1 |
| v2_1a_horizon_lr.yaml | A1: RQ9, RQ10, LRs for RQ12 | 11.7 |
| v2_1b_batch_lr.yaml | A2: LRs for RQ11 | 9.2 |
| v2_1c_gpt2s_lr.yaml | A3: LRs for RQ14 | 4.5 |
| v2_1d_wikitext_lr.yaml | A4: LRs for RQ18 | 1.1 |
| v2_2_decay_to_zero.yaml | B1: RQ12 | 12.7 |
| v2_3_batch_cooldown.yaml | B2: RQ11 | 21.9 |
| v2_4_wd_shapes.yaml | B3, B4: RQ13, RQ15 | 6.1 |
| v2_5_gpt2s.yaml | B5: RQ14 | 14.5 |
| v2_6_long_rewarm.yaml | B6: RQ17, RQ19 | 20.7 |
| v2_7_warmup.yaml | B7: RQ16 | 6.6 |
| v2_8_wikitext.yaml | B8: RQ18 | 5.1 |
| re-trained v1 trunks / cosine runs (if checkpoints/ was deleted) | | 2.6 |
| **total** | | **~117** |

Order: `python data/prepare_wikitext.py`; pilot; A1–A4; `python analyze_v2.py pick_lr`; B1–B8;
`python analyze_v2.py report`.

## Changes after data collection (v2)

- 2026-12-10, after stage A: the grid-edge rule applied to two picks. `cosine_24k` was best at the
  grid's lowest LR (1.2e-3) and `wsd_wt103` at its highest (2.4e-3). As pre-registered, one LR
  was added beyond each edge (`configs/v2_1e_grid_edges.yaml`: cosine 6e-4 at 24k, seeds 0–1;
  WSD 4.8e-3 on WikiText-103, seed 0) and `pick_lr` is rerun before stage B. No other change.

---

# Extension v3 (written 2026-12-19, before any v3 run)

v2 found that the best cooldown length shrinks as the batch grows (RQ11). v3 asks **why**: is
it set by the batch size itself, or by the *noise temperature* of training, the size of the
random part of each step? It tests the answer with predictions made before the runs that check
them, and with a theory model.

## Arms

Every arm trains 98.3M tokens of TinyStories (the 30M model; warmup fixed at 2.46M tokens) with
WSD and a 1−sqrt cooldown. Arms differ only in batch size B (sequences of 256 tokens) and peak LR
η. Defined in `v3.py`.

- **Training arms** (v2's batch study at its tuned WSD LRs): B = 32, 64, 128, 256 at η = 1.2e-3,
  1.2e-3, 2.4e-3, 2.4e-3. v3 adds their 30% cooldown (seeds 0–2) to v2's 10/20/40/60/80%.
- **Held-out arms**, chosen so that the rules below disagree: B = 32 at η = 6e-4; B = 128 at
  4.8e-3; B = 256 at 4.8e-3; B = 16 at 1.2e-3; B = 512 at 2.4e-3. Each has cooldowns of 10, 20,
  30, 40, 60 and 80%, seeds 0–2 (B = 256 at 4.8e-3 was dropped; see the change log). Their LRs are not tuned: the question is the best cooldown *at* a
  given LR.

## Quantities

- **Best cooldown fraction c\*** of an arm: the seed-mean final loss at each grid fraction; a
  parabola in ln(fraction) through the best grid point and its two neighbours; c\* is its vertex,
  clipped to the neighbours' interval. If the best grid point is the grid's edge (10% or 80%), the
  grid-edge rule adds 5% or 90% for that arm (`analyze_v3.py edges`), and c\* is recomputed. A 95%
  interval comes from resampling seeds (2000 draws); it does not include the error of the
  parabola itself.
- **Gradient noise** (`noise.py`) at each trunk checkpoint where a cooldown of the grid starts:
  McCandlish et al.'s two-batch estimator of |G|² and tr Σ (per-sequence covariance), from 4
  repeats of 128 micro-batches of 8 sequences (the same sequences for every checkpoint),
  B_noise = tr Σ / |G|², both on raw gradients and in Adam's preconditioned space
  g / (sqrt(v̂) + ε), using the second moments saved in the checkpoint.
- **Predictors**, one number per arm, using the noise measured where a 20% cooldown starts (80% of
  training), averaged over seeds:
  - `batch`: B / B_noise (raw); the batch size relative to the noise scale (H_B)
  - `lin`: η / B; SGD's temperature (H_lin)
  - `sqrt`: η / √B; Adam's square-root scaling rule, Malladi et al. 2022 (H_sqrt)
  - `meas`: η · tr Σ_Adam / B; the measured temperature in the space where AdamW steps (H_meas)

## Research questions and decision rules

- **RQ20 (noise along training).** Does B_noise grow during training in every arm, as
  McCandlish et al. report? Descriptive: Spearman's ρ between step and B_noise per arm.
- **RQ21 (what the cooldown removes).** Is the loss that a 20% cooldown removes (small-eval
  validation loss at its start minus at its end) larger when the measured temperature is higher?
  Reproduced if Spearman's ρ across all nine arms is > 0 with permutation p < 0.05.
- **RQ22 (primary: held-out prediction).** For each predictor, fit ln c\* = a + b·ln x on the four
  training arms. `python analyze_v3.py predict` writes the held-out arms' predicted c\* to
  `analysis/v3_predictions.json`, which is committed and pushed before any held-out cooldown is
  run. Score: the mean |ln c\*_pred − ln c\*_obs| over the held-out arms. A rule **wins** if
  its error is the lowest and its mean regret (loss at the grid fraction nearest its prediction
  minus the arm's best grid loss) is below that of always using a 20% cooldown.
  Secondary, over all nine arms: Spearman's ρ of c\* with each predictor; leave-one-arm-out error;
  and the exponent k in a temperature η / B^k, from ln c\* = a + b ln η + c ln B (k = −c/b,
  bootstrap interval over seeds), compared with 1 (SGD), 0.5 (square-root rule) and the
  theory model's value for an Adam-like optimizer.
- **RQ23 (theory).** In the noisy quadratic model (`nqm.py`; Zhang et al. 2019, exact expected
  loss), with SGD and with an Adam-like optimizer (RMSprop with exact second moments), at a fixed
  budget of examples: does c\* depend on η and B only through η / B^k, and what is k? Measured
  as the slope of ln η_½ against ln B, where η_½ is the LR at which c\* first reaches 0.5.
  (Run before this protocol was written, to choose the hypotheses: SGD k = 1.00, Adam-like
  k = 0.75. The model is deterministic, so rerunning it gives the same numbers.)

Observed before writing this protocol, from v2 runs only (no v3 run): with the 10–80% grid, c\* of
the training arms is 0.33 (B = 32), 0.27 (B = 64), 0.27 (B = 128) and 0.19 (B = 256). The
held-out arms were chosen afterwards to separate the rules; their outcome is unknown.

## Runs and compute

`python scripts/make_v3_configs.py` writes the sweep files. RTX 3070 Ti estimates:

| step | what | GPU-hours |
|---|---|---|
| `sweep.py configs/v3_1_trunks.yaml` | held-out arms' trunks | ~5.5 |
| `noise.py all` | measure 162 checkpoints; re-train missing training-arm checkpoints | 0.5 (+ up to 4) |
| `sweep.py configs/v3_1b_train30.yaml` | training arms' 30% cooldowns | ~1.3 |
| `analyze_v3.py predict`, commit, push | predictions | 0 |
| `sweep.py configs/v3_2_heldout.yaml` | held-out cooldowns | ~13 |
| `analyze_v3.py edges` (+ `configs/v3_3_edges.yaml` if written) | grid-edge rule | 0–3 |
| `nqm.py`, `analyze_v3.py report` | theory, verdicts, figures | CPU |
| **total** | | **~21–27** |

## Changes after data collection (v3)

- 2026-12-25, after stage 1 (trunks, noise measurement, training arms' 30% cooldowns) and before
  any held-out cooldown was run:
  - The held-out arm B = 256 at η = 4.8e-3 is dropped. Its constant-LR trunk was unstable at this
    LR: seed 2's small-eval validation loss rose from 3.77 (step 400) to 4.66 (step 1425), and
    seed 0 ended at 2.23 against 1.96 for seed 1, so its cooldowns would measure recovery from
    instability, not the noise temperature. Its noise measurements are not used. The arm B = 128
    at 4.8e-3 still separates H_lin from H_sqrt. Four held-out arms remain.
  - `analysis/v3_predictions.json` had been written before stage 1 finished (without the 30%
    cooldowns and the noise measurements, so with no `batch` or `meas` predictions). It was
    regenerated from the complete stage-1 data with `python analyze_v3.py predict --force` and
    committed together with this note, before stage 2.
- 2026-12-26, after stage 2: the grid-edge rule applied once. The best grid point of the
  held-out arm B = 512 was 10%, so 5% cooldowns (seeds 0–2) were added
  (`configs/v3_3_edges.yaml`). The best point then moved to 5%, again the edge; the protocol
  allows one extension, so c\* for this arm is reported as 5% and flagged as an upper bound.
- Not pre-registered, reported as exploratory in the paper: the held-out error of each rule
  without the B = 512 arm (the only arm above the raw gradient noise scale, B / B_noise ≈ 12).
- `analyze_v3.py` figures: arm labels, axis ticks and legend placement changed; no number
  changed.
