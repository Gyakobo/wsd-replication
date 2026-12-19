"""
Gradient noise at trunk checkpoints (v3, PROTOCOL.md "Extension v3", RQ20).

    python noise.py all              # every v3 arm, seed and checkpoint; skips finished ones
    python noise.py all --dry_run    # list what would be measured or re-trained

For a checkpoint we draw R repeats of M micro-batches of b sequences (the same sequences for
every checkpoint), take the gradient of each micro-batch, and estimate with the two-batch-size
estimator of McCandlish et al. (2018, appendix A):

    |G|^2  ~ (B_big |G_big|^2 - B_small E|G_small|^2) / (B_big - B_small)
    tr S   ~ (E|G_small|^2 - |G_big|^2) / (1/B_small - 1/B_big)
    B_noise = tr S / |G|^2                  (in sequences; x256 for tokens)

with B_small = b and B_big = b*M (G_big is the mean of the M micro-batch gradients). S is the
covariance of a single sequence's gradient. Each quantity is averaged over the R repeats before
the ratio is taken. The same is done in Adam's preconditioned space, g / (sqrt(v_hat) + eps),
using the second-moment estimate v saved in the checkpoint (bias-corrected): that is the space
in which AdamW actually steps.

If a checkpoint is missing (checkpoints/ deleted), its constant-LR trunk is re-trained just far
enough to save every missing step, into results_retrunk/ (as sweep.py does for branches).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

import v3
from train import TrainConfig, autocast, ckpt_path, load_data, make_model, make_opt, to_xy

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = "results_noise"
RETRUNK_DIR = "results_retrunk"
DATA_SEED = 777


def estimate(mean_small_sq, big_sq, b_small, b_big):
    """McCandlish et al.'s unbiased estimates of |G|^2 and tr(S) for per-example covariance S."""
    g2 = (b_big * big_sq - b_small * mean_small_sq) / (b_big - b_small)
    s = (mean_small_sq - big_sq) / (1.0 / b_small - 1.0 / b_big)
    return g2, s


def flat_grad(params):
    return torch.cat([p.grad.reshape(-1).float() for p in params])


def preconditioner(opt, params, eps=None):
    """1 / (sqrt(v_hat) + eps) from AdamW's state, in the same order as flat_grad."""
    out = []
    for p in params:
        st = opt.state[p]
        g = next(gr for gr in opt.param_groups if any(q is p for q in gr["params"]))
        b2, e = g["betas"][1], (g["eps"] if eps is None else eps)
        step = float(st["step"])
        v_hat = st["exp_avg_sq"].float() / (1 - b2 ** step)
        out.append((1.0 / (v_hat.sqrt() + e)).reshape(-1))
    return torch.cat(out)


def measure(model, opt, train, cfg, b_small=8, n_micro=128, repeats=4, seed=DATA_SEED):
    """Noise statistics of the model's current weights. Returns a dict."""
    params = [p for p in model.parameters() if p.requires_grad]
    P = preconditioner(opt, params)
    g = torch.Generator().manual_seed(seed)
    T = cfg.block_size
    b_big = b_small * n_micro
    reps = {"raw": [], "adam": []}
    losses = []
    model.train()
    for _ in range(repeats):
        acc = {"raw": None, "adam": None}
        sq = {"raw": 0.0, "adam": 0.0}
        for _ in range(n_micro):
            ix = torch.randint(0, len(train) - T - 1, (b_small,), generator=g)
            x, y = to_xy(train, ix, T, cfg.device)
            model.zero_grad(set_to_none=True)
            with autocast(cfg):
                _, loss = model(x, y)
            loss.backward()
            losses.append(loss.item())
            raw = flat_grad(params)
            for k, v in (("raw", raw), ("adam", raw * P)):
                sq[k] += float(torch.dot(v, v))
                acc[k] = v.clone() if acc[k] is None else acc[k].add_(v)
        for k in ("raw", "adam"):
            mean_small_sq = sq[k] / n_micro
            big = acc[k] / n_micro
            reps[k].append(estimate(mean_small_sq, float(torch.dot(big, big)), b_small, b_big))
    model.zero_grad(set_to_none=True)
    out = dict(b_small=b_small, n_micro=n_micro, repeats=repeats, data_seed=seed,
               loss=float(np.mean(losses)))
    for k in ("raw", "adam"):
        g2 = [r[0] for r in reps[k]]
        s = [r[1] for r in reps[k]]
        out[k] = dict(G2=float(np.mean(g2)), S=float(np.mean(s)),
                      B_noise=float(np.mean(s) / np.mean(g2)),
                      G2_reps=g2, S_reps=s)
    return out


def load_ckpt(cfg, path):
    model = make_model(cfg)
    opt = make_opt(model, cfg)
    ck = torch.load(path, map_location=cfg.device, weights_only=False)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    return model, opt, ck


def out_path(out_dir, trunk, step):
    return os.path.join(out_dir, f"{trunk}_step{step}.json")


def todo(arms, seeds, ckpt_dir, out_dir):
    """[(arm, seed, trunk name, [steps to measure], [steps whose checkpoint is missing])]"""
    jobs = []
    for arm in arms:
        for s in seeds:
            name = arm.trunk_name(s)
            steps = [n for n in arm.noise_steps() if not os.path.exists(out_path(out_dir, name, n))]
            if not steps:
                continue
            missing = [n for n in steps if not os.path.exists(os.path.join(ckpt_dir, name, f"step{n}.pt"))]
            jobs.append((arm, s, name, steps, missing))
    return jobs


def retrain(arm, seed, name, missing, ckpt_dir, device):
    run = dict(arm.trunk_run(seed), steps=max(missing), save_at=",".join(map(str, missing)),
               name=name, out_dir=RETRUNK_DIR, ckpt_dir=ckpt_dir, force=True, device=device)
    args = [a for k, v in run.items() for a in (f"--{k}", str(v))]
    code = subprocess.call([sys.executable, os.path.join(HERE, "train.py"), *args])
    if code != 0:
        raise SystemExit(f"re-training trunk {name} failed (exit {code})")


def cmd_all(a):
    arms = v3.ARMS if not a.arms else [x for x in v3.ARMS if x.key in a.arms.split(",")]
    jobs = todo(arms, v3.SEEDS, a.ckpt_dir, a.out_dir)
    n = sum(len(j[3]) for j in jobs)
    print(f"{n} checkpoints to measure in {len(jobs)} trunks; "
          f"{sum(1 for j in jobs if j[4])} trunks need re-training for missing checkpoints")
    for arm, s, name, steps, missing in jobs:
        print(f"  {name}: measure {steps}" + (f" | re-train to save {missing}" if missing else ""))
    if a.dry_run:
        return
    os.makedirs(a.out_dir, exist_ok=True)
    train = None
    t0 = time.time()
    for arm, s, name, steps, missing in jobs:
        if missing:
            retrain(arm, s, name, missing, a.ckpt_dir, a.device)
        cfg = TrainConfig(**dict(arm.trunk_run(s), device=a.device, ckpt_dir=a.ckpt_dir))
        if train is None:
            train, _ = load_data(cfg)
        for n_step in steps:
            model, opt, ck = load_ckpt(cfg, ckpt_path(cfg, name, n_step))
            m = measure(model, opt, train, cfg, a.b_small, a.n_micro, a.repeats)
            m.update(trunk=name, arm=arm.key, heldout=arm.heldout, seed=s, step=n_step,
                     steps=arm.steps, frac_trained=n_step / arm.steps, lr=arm.lr,
                     batch_size=arm.batch_size)
            with open(out_path(a.out_dir, name, n_step), "w") as f:
                json.dump(m, f, indent=1)
            print(f"{name} step {n_step}: loss {m['loss']:.3f} | B_noise raw "
                  f"{m['raw']['B_noise']:.1f} seq | adam {m['adam']['B_noise']:.1f} seq | "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
            del model, opt, ck


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["all"])
    p.add_argument("--arms", default="", help="comma-separated arm keys (default: all)")
    p.add_argument("--b_small", type=int, default=8)
    p.add_argument("--n_micro", type=int, default=128)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--out_dir", default=OUT_DIR)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args(argv)
    cmd_all(a)


if __name__ == "__main__":
    main()
