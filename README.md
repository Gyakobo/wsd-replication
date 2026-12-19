# WSD vs cosine on a single consumer GPU

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24734709.svg)](https://doi.org/10.5281/zenodo.24734709)

A small-scale replication of **Hägele et al. (2024), *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*** ([arXiv:2405.18392](https://arxiv.org/abs/2405.18392)). It asks whether a constant learning rate with a short cooldown (WSD) can replace the cosine schedule when training a 30M-parameter GPT on TinyStories with one RTX 3070 Ti.

See [`PROTOCOL.md`](PROTOCOL.md) for the claims, design and pre-registered decision rules.

## Setup

```bash
pip install -r requirements.txt
python data/prepare.py          # TinyStories -> data/train.bin, data/val.bin (~1 GB)
python -m pytest -q tests       # 23 tests, CPU, under a minute
```

If you already have the tokenized TinyStories from the DiLoCo project, skip `prepare.py` and copy or symlink `train.bin` and `val.bin` into `data/`. They are the same files.

## Running, in order

```bash
# 1. Pilot (~5 min): timing + checks that a trunk+branch run equals a from-scratch WSD run
python sweep.py configs/0_pilot.yaml
python analyze.py pilot

# 2. LR sweep (~3.3 GPU-hours), then pick each schedule's best peak LR
python sweep.py configs/1_lr_sweep.yaml
python analyze.py pick_lr        # writes configs/best_lr.yaml

# 3. Main sweep (~10.5 GPU-hours, ~8 GB of checkpoints)
python sweep.py configs/2_main.yaml --dry_run    # check the run list first
python sweep.py configs/2_main.yaml

# 4. Verdicts and figures
python analyze.py report         # analysis/claims.md, figures/*.png

# 5. Only if the report says C2 or C3 is "inconclusive" somewhere
python sweep.py configs/3_extra_seeds.yaml && python analyze.py report
```

Sweeps skip finished runs, so you can stop one with Ctrl+C and rerun the same command to resume it. When the main sweep is done, `checkpoints/` can be deleted.

## Extension v2 (pre-registered 2026-12-09)

More experiments for resubmission (RQ9–RQ19 in `PROTOCOL.md`, "Extension v2"): optimal LR per
training length, cooldown length × batch size, tuned decay-to-zero baselines, weight decay,
warmup, a half-cosine cooldown, a 12 × 768 (~124M-parameter) model, 48k-step training,
re-warming a finished cosine run, and a second corpus (WikiText-103). About 117 GPU-hours.

```bash
python data/prepare_wikitext.py                                              # data/wt103/
python sweep.py configs/v2_0_pilot.yaml && python analyze_v2.py pilot        # ~15 min
python sweep.py configs/v2_1a_horizon_lr.yaml configs/v2_1b_batch_lr.yaml \
                configs/v2_1c_gpt2s_lr.yaml configs/v2_1d_wikitext_lr.yaml
python analyze_v2.py pick_lr        # adds the v2 LRs to configs/best_lr.yaml
python sweep.py configs/v2_1e_grid_edges.yaml && python analyze_v2.py pick_lr   # grid-edge rule
python sweep.py configs/v2_2_decay_to_zero.yaml configs/v2_3_batch_cooldown.yaml \
                configs/v2_4_wd_shapes.yaml configs/v2_5_gpt2s.yaml configs/v2_6_long_rewarm.yaml \
                configs/v2_7_warmup.yaml configs/v2_8_wikitext.yaml
python analyze_v2.py report         # analysis/claims_v2.md, figures/v2_*
```

`configs/v2_*.yaml` are written by `scripts/make_v2_configs.py`. If `checkpoints/` from v1 was
deleted, `sweep.py` re-trains the v1 trunks and cosine runs it needs (listed first in its plan).

## Extension v3 (pre-registered 2026-12-19)

Why does the best cooldown length shrink with batch size? v3 measures gradient noise at trunk
checkpoints, tests which "noise temperature" predicts the best cooldown on five held-out arms
(predictions committed before those runs), and checks the answer in a noisy quadratic model.
See PROTOCOL.md, "Extension v3". Run in order, each in an open terminal (use `nohup ... &` to
leave it running):

```
python scripts/make_v3_configs.py
python sweep.py configs/v3_1_trunks.yaml        # ~5.5 h
python noise.py all                             # ~0.5 h (+ re-training missing checkpoints)
python sweep.py configs/v3_1b_train30.yaml      # ~1.3 h
python analyze_v3.py predict                    # then: git add analysis/v3_predictions.json; commit; push
python sweep.py configs/v3_2_heldout.yaml       # ~13 h
python analyze_v3.py edges                      # writes configs/v3_3_edges.yaml only if needed
python nqm.py && python analyze_v3.py report
```

## Files

| File | What it does |
|---|---|
| `schedules.py` | cosine, constant and WSD (linear / 1−sqrt cooldown) schedules |
| `train.py` | trains one run; trunk checkpoints (`--save_at`) and cooldown branches (`--trunk`) |
| `model.py` | the GPT, unchanged from the DiLoCo project |
| `sweep.py` | runs a YAML sweep one run at a time; fills in `BEST_COSINE` / `BEST_WSD` |
| `analyze.py` | paired statistics, a verdict per claim, figures |
| `configs/` | the four sweeps described in `PROTOCOL.md` |
| `tests/` | schedule properties, trunk+branch = from-scratch, sweep and analysis end to end |

## How a branch works

```
trunk (constant LR) ─────────●──────────●───────────────●──────── 19,200 steps
                           2400       4800            9600
                             │          │               │
               cooldown 600 ─┘          │               └─ cooldown 2400 → "12k-step WSD run"
               → "3k-step WSD run"      └─ cooldown 1200 → "6k-step WSD run"
```

Before its cooldown, a WSD schedule is identical to the constant schedule. So resuming the trunk's checkpoint (weights, AdamW state and data-sampler state) at the cooldown start, then running the cooldown, gives the same run as training WSD from scratch. One trunk plus four short cooldowns therefore replaces four full-length runs.

## Citing

If you use this code or these results, please cite the archived release:

> Gyakobo, A. (2026). *WSD vs cosine on a single consumer GPU: replication code and results* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.24734709
