"""
Run every config in one or more sweep files, one run at a time.

    python sweep.py configs/1_lr_sweep.yaml
    python sweep.py configs/2_main.yaml --dry_run     # list runs + time estimate, run nothing

A sweep file has a `base` (shared settings) plus `sweep` (lists of values; every combination
becomes a run) and/or `runs` (explicit runs merged on top of `base`). Runs execute in file
order, so put trunks before the branches that need them.

Two conveniences:
  - lr: BEST_COSINE / BEST_WSD is replaced by the value in configs/best_lr.yaml
    (written by `python analyze.py pick_lr` after the LR sweep).
  - string values may use {placeholders} filled from the run itself, e.g.
        trunk: "constant_lr{lr:g}_steps19200_s{seed}"

Each run is a separate `python train.py ...` process, so one crash doesn't kill the sweep.
Finished runs are skipped, so Ctrl+C and re-running the same command resumes the sweep.
"""
import argparse
import itertools
import os
import subprocess
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BEST_LR_FILE = os.path.join(HERE, "configs", "best_lr.yaml")
# measured on the RTX 3070 Ti with the 30M model, batch 32 x 256: ~0.1 s per step incl. evals
SEC_PER_STEP = 0.10


def load_best_lr():
    if not os.path.exists(BEST_LR_FILE):
        return {}
    with open(BEST_LR_FILE) as f:
        return yaml.safe_load(f) or {}


def defaults():
    """TrainConfig defaults, so {seed} etc. work in templates even when not set explicitly."""
    from dataclasses import fields
    from train import TrainConfig
    return {f.name: f.default for f in fields(TrainConfig)}


def resolve(run, best):
    run = dict(run)
    lr = run.get("lr")
    if isinstance(lr, str) and lr.startswith("BEST_"):
        key = lr[len("BEST_"):].lower()
        if key not in best:
            raise SystemExit(f"{lr} used but {BEST_LR_FILE} has no '{key}': run the LR sweep and "
                             f"`python analyze.py pick_lr` first")
        run["lr"] = float(best[key])
    for k, v in list(run.items()):
        if isinstance(v, str) and "{" in v:
            run[k] = v.format(**{**defaults(), **run})
    return run


def expand(path, best):
    with open(path) as f:
        spec = yaml.safe_load(f)
    base = spec.get("base", {}) or {}
    runs = []
    if "sweep" in spec:
        keys = list(spec["sweep"].keys())
        for values in itertools.product(*[spec["sweep"][k] for k in keys]):
            runs.append({**base, **dict(zip(keys, values))})
    for r in spec.get("runs", []) or []:
        runs.append({**base, **r})
    return [resolve(r, best) for r in runs]


def steps_trained(run):
    """Steps this run actually trains (a branch only trains its cooldown)."""
    steps = int(run.get("steps", 6000))
    if run.get("trunk"):
        return int(round(float(run.get("cooldown_frac", 0.2)) * steps))
    return steps


def to_args(run):
    out = []
    for k, v in run.items():
        out += [f"--{k}", str(v)]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("configs", nargs="+")
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args()

    best = load_best_lr()
    runs = [r for c in a.configs for r in expand(c, best)]
    total_h = sum(steps_trained(r) for r in runs) * SEC_PER_STEP / 3600
    print(f"{len(runs)} runs, about {total_h:.1f} GPU-hours if none are already done\n")
    for i, r in enumerate(runs, 1):
        print(f"  {i:3d}. ~{steps_trained(r) * SEC_PER_STEP / 60:4.0f} min  {r}")
    if a.dry_run:
        return

    failed, t0 = [], time.time()
    for i, r in enumerate(runs, 1):
        print(f"\n===== [{i}/{len(runs)}] {r}  (sweep time so far {(time.time() - t0) / 3600:.1f} h)",
              flush=True)
        code = subprocess.call([sys.executable, os.path.join(HERE, "train.py"), *to_args(r)])
        if code != 0:
            print(f"!!!!! run failed with exit code {code}, continuing", flush=True)
            failed.append(r)
    print(f"\nsweep finished in {(time.time() - t0) / 3600:.1f} h, {len(failed)} failed")
    for r in failed:
        print("  failed:", r)


if __name__ == "__main__":
    main()
