"""
Run every config in one or more sweep files, one run at a time.

    python sweep.py configs/1_lr_sweep.yaml
    python sweep.py configs/2_main.yaml --dry_run     # list runs + time estimate, run nothing

A sweep file has a `base` (shared settings) plus `sweep` (lists of values; every combination
becomes a run) and/or `runs` (explicit runs merged on top of `base`). Runs execute in file
order, so put trunks before the branches that need them.

Conveniences:
  - lr: BEST_COSINE / BEST_WSD (or any BEST_<KEY>) is replaced by the value of <key> in
    configs/best_lr.yaml (written by `python analyze.py pick_lr` and
    `python analyze_v2.py pick_lr`).
  - string values may use {placeholders} filled from the run itself, e.g.
        trunk: "constant_lr{lr:g}_steps19200_s{seed}"
  - v2: `trunk: AUTO` plus `trunk_steps: N` names the constant-LR trunk with this run's own
    settings (LR, size, batch, warmup, weight decay, seed) and N steps.
  - v2: if a branch's trunk finished earlier but its checkpoint is gone (e.g. checkpoints/
    was deleted), the trunk is re-trained just far enough to save every checkpoint this sweep
    needs from it, into results_retrunk/ so the original trunk results stay untouched.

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
# measured on the RTX 3070 Ti with the 30M model, batch 32 x 256: 0.11 s per step incl. evals.
# Other sizes and batches are scaled by parameter count and batch size (rough, for planning).
SEC_PER_STEP = 0.11
RETRUNK_DIR = "results_retrunk"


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
    if str(run.get("trunk", "")).upper() == "AUTO" and run.get("schedule") != "rewarm":
        if "trunk_steps" not in run:
            raise SystemExit(f"trunk: AUTO needs trunk_steps: {run}")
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
    if str(run.get("trunk", "")).upper() == "AUTO":
        run["trunk"] = trunk_name(run)
    run.pop("trunk_steps", None)
    return run


def config_of(run):
    from train import TrainConfig
    return TrainConfig(**run)


def trunk_name(run):
    """Name of the run a branch with these settings resumes from: the constant-LR trunk of
    `trunk_steps` steps (wsd), or the finished cosine run of `base_steps` steps (rewarm)."""
    keep = {k: v for k, v in run.items() if k not in ("trunk", "trunk_steps", "save_at", "big_eval_at",
                                                      "name", "force", "base_steps", "rewarm",
                                                      "cooldown_frac", "cooldown_shape")}
    if run.get("schedule") == "rewarm":
        keep.update(schedule="cosine", steps=int(run["base_steps"]), trunk="")
    else:
        keep.update(schedule="constant", steps=int(run["trunk_steps"]), trunk="")
        keep.pop("final_ratio", None)
    return config_of(keep).run_name()


def branch_ckpt(run):
    """(trunk name, cooldown-start step, checkpoint path) for a branch run."""
    from schedules import branch_start
    cfg = config_of(run)
    start = branch_start(cfg.spec())
    return cfg.trunk, start, os.path.join(cfg.ckpt_dir, cfg.trunk, f"step{start}.pt")


def retrunk_runs(runs):
    """Trunk re-runs needed because a finished trunk's checkpoints are missing."""
    need = {}
    # trunks this sweep will actually train (listed, and not finished already)
    will_train = {config_of(r).run_name() for r in runs
                  if not os.path.exists(os.path.join(config_of(r).out_dir,
                                                     config_of(r).run_name() + ".json"))}
    for r in runs:
        if not r.get("trunk"):
            continue
        name, start, path = branch_ckpt(r)
        if os.path.exists(path) or name in will_train:
            continue                       # checkpoint exists, or the trunk trains in this sweep
        out_json = os.path.join(config_of(r).out_dir, config_of(r).run_name() + ".json")
        if os.path.exists(out_json):
            continue                       # branch already done: no checkpoint needed
        base = {k: v for k, v in r.items() if k not in ("trunk", "cooldown_frac", "cooldown_shape",
                                                        "base_steps", "rewarm", "save_at",
                                                        "big_eval_at", "force")}
        if r["schedule"] == "rewarm":           # trunk = the finished cosine run, re-trained exactly
            base.update(schedule="cosine", steps=start)
        else:                                   # trunk = constant LR; only needs to reach `start`
            base.update(schedule="constant")
            base.pop("final_ratio", None)
        e = need.setdefault(name, dict(base, name=name, starts=set()))
        e["starts"].add(start)
    out = []
    for name, e in need.items():
        starts = sorted(e.pop("starts"))
        if e["schedule"] == "constant":
            e["steps"] = starts[-1]
        out.append(dict(e, save_at=",".join(map(str, starts)), out_dir=RETRUNK_DIR, force=True))
    return out


def sec_per_step(run):
    L = int(run.get("n_layer", 6))
    d = int(run.get("n_embd", 384))
    params = 12 * L * d * d + 50304 * d
    return SEC_PER_STEP * params / (12 * 6 * 384 * 384 + 50304 * 384) * int(run.get("batch_size", 32)) / 32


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
    """Steps this run actually trains (a branch only trains what comes after its trunk)."""
    steps = int(run.get("steps", 6000))
    if run.get("trunk") and run.get("schedule") == "rewarm":
        return steps - int(run["base_steps"])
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
    retrunks = retrunk_runs(runs)
    runs = retrunks + runs
    total_h = sum(steps_trained(r) * sec_per_step(r) for r in runs) / 3600
    print(f"{len(runs)} runs ({len(retrunks)} trunk re-runs for missing checkpoints), "
          f"about {total_h:.1f} GPU-hours if none are already done\n")
    for i, r in enumerate(runs, 1):
        print(f"  {i:3d}. ~{steps_trained(r) * sec_per_step(r) / 60:4.0f} min  {r}")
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
