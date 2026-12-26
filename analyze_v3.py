"""
Analysis of the v3 extension (PROTOCOL.md, "Extension v3"): which noise temperature sets the
best cooldown length. Needs no GPU.

    python analyze_v3.py predict    # after stage 1 + noise.py: analysis/v3_predictions.json
                                    # (commit and push it BEFORE running stage 2)
    python analyze_v3.py edges      # after stage 2: configs/v3_3_edges.yaml if an arm's best
                                    # grid point is on the edge of the grid
    python analyze_v3.py report     # after stage 2 (+ edges): analysis/claims_v3.{md,json},
                                    # figures/v3_*.{png,pdf}

Best cooldown fraction c* of an arm: mean final loss over seeds at each grid fraction; take the
best grid point and its two neighbours and put a parabola through them in ln(fraction); c* is
its vertex, clipped to the neighbours' interval. On the edge of the grid, c* is the edge value
(flagged). A 95% interval comes from resampling seeds (2000 bootstrap draws).

Predictors (one number per arm; noise measured where a 20% cooldown starts, mean over seeds):
    batch    B / B_noise                  batch size relative to the raw gradient noise scale
    lin      eta / B                      SGD's temperature
    sqrt     eta / sqrt(B)                Adam's square-root scaling rule
    meas     eta * trS_adam / B           measured temperature in Adam's preconditioned space
Each is fitted as ln c* = a + b ln x on the four training arms and used to predict the five
held-out arms. Score: mean |ln c*_pred - ln c*_obs| over held-out arms, and mean regret (loss at
the grid point nearest the prediction minus the arm's best grid loss), against always using 20%.
"""
import argparse
import csv
import json
import math
import os
import random
import sys

import numpy as np

import analyze as A
import analyze_v2 as V2
import v3

HERE = os.path.dirname(os.path.abspath(__file__))
PRED_FILE = os.path.join(HERE, "analysis", "v3_predictions.json")
PREDICTORS = ["batch", "lin", "sqrt", "meas"]
NOISE_DIR = os.path.join(HERE, "results_noise")


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def setting(arm):
    return dict(V2.BASE, batch_size=arm.batch_size, warmup=arm.warmup)


def grid_losses(R, arm):
    """{frac: {seed: final loss}} for every grid fraction that has runs."""
    out = {}
    for f in sorted(set(v3.FRACS + v3.EDGE_FRACS)):
        d = R.wsd(arm.steps, arm.lr, "sqrt", f, setting=setting(arm))
        if d:
            out[f] = d
    return out


def complete_seeds(grid, fracs):
    seeds = None
    for f in fracs:
        s = set(grid.get(f, {}))
        seeds = s if seeds is None else seeds & s
    return sorted(seeds or [])


def cstar_from_means(fracs, means):
    """Vertex of the parabola (in ln frac) through the best grid point and its neighbours."""
    j = int(np.argmin(means))
    if j == 0 or j == len(fracs) - 1:
        return fracs[j], True
    x = np.log(fracs[j - 1: j + 2])
    y = np.array(means[j - 1: j + 2])
    a, b, _ = np.polyfit(x, y, 2)
    v = -b / (2 * a) if a > 0 else x[1]
    v = min(max(v, x[0]), x[2])
    return float(math.exp(v)), False


def cstar(grid, n_boot=2000, rng_seed=0):
    fracs = [f for f in sorted(grid) if f in v3.FRACS or f in v3.EDGE_FRACS]
    seeds = complete_seeds(grid, fracs)
    if len(seeds) == 0 or len(fracs) < 3:
        return None
    means = [float(np.mean([grid[f][s] for s in seeds])) for f in fracs]
    c, edge = cstar_from_means(fracs, means)
    rng = random.Random(rng_seed)
    boots = []
    for _ in range(n_boot):
        ss = [rng.choice(seeds) for _ in seeds]
        boots.append(cstar_from_means(fracs, [float(np.mean([grid[f][s] for s in ss])) for f in fracs])[0])
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if len(seeds) > 1 else (float("nan"),) * 2
    return dict(cstar=c, edge=edge, lo=lo, hi=hi, fracs=fracs, means=means, seeds=seeds,
                best_grid=fracs[int(np.argmin(means))])


def load_noise(noise_dir=NOISE_DIR):
    rows = []
    if os.path.isdir(noise_dir):
        for fn in sorted(os.listdir(noise_dir)):
            if fn.endswith(".json"):
                with open(os.path.join(noise_dir, fn)) as f:
                    rows.append(json.load(f))
    return rows


def predictors(arm, noise):
    """The four predictors of an arm (None where its noise measurement is missing)."""
    step = v3.start(arm.steps, v3.NOISE_FRAC)
    ms = [r for r in noise if r["arm"] == arm.key and r["step"] == step]
    out = dict(lin=arm.lr / arm.batch_size, sqrt=arm.lr / math.sqrt(arm.batch_size),
               batch=None, meas=None, n_noise=len(ms))
    if ms:
        bn = float(np.mean([m["raw"]["B_noise"] for m in ms]))
        s_adam = float(np.mean([m["adam"]["S"] for m in ms]))
        out["batch"] = arm.batch_size / bn if bn > 0 else None
        out["meas"] = arm.lr * s_adam / arm.batch_size if s_adam > 0 else None
        out["B_noise_raw"] = bn
        out["B_noise_adam"] = float(np.mean([m["adam"]["B_noise"] for m in ms]))
        out["S_adam"] = s_adam
    return out


def fit(xs, ys):
    """OLS of ln y on ln x: (a, b)."""
    lx, ly = np.log(xs), np.log(ys)
    b, a = np.polyfit(lx, ly, 1)
    return float(a), float(b)


def collect(out_dir, noise_dir):
    R = V2.Runs(out_dir)
    noise = load_noise(noise_dir)
    arms = {}
    for arm in v3.ARMS:
        g = grid_losses(R, arm)
        arms[arm.key] = dict(arm=arm, grid=g, c=cstar(g), pred=predictors(arm, noise))
    return arms, noise, R


# ---------------------------------------------------------------------------
# predict (before stage 2)
# ---------------------------------------------------------------------------
def make_predictions(arms):
    train = [arms[a.key] for a in v3.TRAIN]
    missing = [a["arm"].key for a in train if a["c"] is None]
    if missing:
        raise SystemExit(f"training arms without a complete cooldown grid: {missing}")
    out = dict(train={a["arm"].key: dict(cstar=a["c"]["cstar"], lo=a["c"]["lo"], hi=a["c"]["hi"],
                                         edge=a["c"]["edge"], **{k: a["pred"][k] for k in PREDICTORS})
                      for a in train},
               fits={}, heldout={})
    for k in PREDICTORS:
        xs = [a["pred"][k] for a in train]
        if any(x is None for x in xs):
            out["fits"][k] = None
            continue
        a_, b_ = fit(xs, [a["c"]["cstar"] for a in train])
        out["fits"][k] = dict(a=a_, b=b_)
    for arm in v3.HELDOUT:
        p = arms[arm.key]["pred"]
        row = {k: p[k] for k in PREDICTORS}
        for k in PREDICTORS:
            f = out["fits"][k]
            row[f"cstar_{k}"] = (min(0.95, math.exp(f["a"] + f["b"] * math.log(p[k])))
                                 if f and p[k] else None)
        out["heldout"][arm.key] = row
    return out


def cmd_predict(a):
    if os.path.exists(PRED_FILE) and not a.force:
        raise SystemExit(f"{PRED_FILE} exists; predictions are made once (use --force to overwrite)")
    arms, noise, _ = collect(a.out_dir, a.noise_dir)
    pred = make_predictions(arms)
    os.makedirs(os.path.dirname(PRED_FILE), exist_ok=True)
    with open(PRED_FILE, "w") as f:
        json.dump(pred, f, indent=1)
    print(json.dumps(pred, indent=1))
    print(f"\nwrote {PRED_FILE}. Commit and push it now, then run stage 2.")


# ---------------------------------------------------------------------------
# edges
# ---------------------------------------------------------------------------
def cmd_edges(a):
    import yaml
    arms, _, _ = collect(a.out_dir, a.noise_dir)
    runs = []
    for key, d in arms.items():
        c = d["c"]
        if c is None or not c["edge"]:
            continue
        f = min(v3.EDGE_FRACS) if c["best_grid"] == min(c["fracs"]) else max(v3.EDGE_FRACS)
        if f in c["fracs"]:
            continue
        print(f"{key}: best grid point {c['best_grid']} on the edge -> add {f}")
        runs += [d["arm"].branch_run(s, f) for s in v3.SEEDS]
    if not runs:
        print("no arm on the edge of its grid: nothing to add")
        return
    path = os.path.join(HERE, "configs", "v3_3_edges.yaml")
    with open(path, "w") as f:
        f.write("# v3 grid-edge rule (PROTOCOL.md): written by `python analyze_v3.py edges`\n")
        yaml.safe_dump({"base": {}, "runs": runs}, f, default_flow_style=None, sort_keys=False, width=250)
    print(f"wrote {path}: {len(runs)} runs. Run: python sweep.py {path}")


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def nearest_grid(fracs, c):
    return min(fracs, key=lambda f: abs(math.log(f) - math.log(c)))


def regret(cs, f):
    i = cs["fracs"].index(f)
    return cs["means"][i] - min(cs["means"])


def _ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for q in range(i, j + 1):
            r[order[q]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y, n_perm=20000):
    """Spearman's rho with a two-sided permutation p-value (exact up to 8 points)."""
    import itertools
    rx, ry = np.array(_ranks(list(x))), np.array(_ranks(list(y)))
    if len(rx) < 3 or rx.std() == 0 or ry.std() == 0:
        return float("nan"), float("nan")
    rho = float(np.corrcoef(rx, ry)[0, 1])
    if len(rx) <= 8:
        perms = (np.array(p) for p in itertools.permutations(ry))
        null = [abs(np.corrcoef(rx, p)[0, 1]) for p in perms]
    else:
        rng = np.random.default_rng(0)
        null = [abs(np.corrcoef(rx, rng.permutation(ry))[0, 1]) for _ in range(n_perm)]
    return rho, float(np.mean(np.array(null) >= abs(rho) - 1e-12))


def exponent_fit(arms, n_boot=2000):
    """ln c* = a + b ln eta + c ln B over all arms; k = -c/b (temperature eta / B^k)."""
    keys = [k for k, d in arms.items() if d["c"] is not None]
    if len(keys) < 4:
        return None

    def solve(cs):
        X = np.array([[1, math.log(arms[k]["arm"].lr), math.log(arms[k]["arm"].batch_size)] for k in keys])
        y = np.log(cs)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        return coef

    coef = solve([arms[k]["c"]["cstar"] for k in keys])
    rng = random.Random(1)
    ks = []
    for _ in range(n_boot):
        cs = []
        for k in keys:
            g = arms[k]["grid"]
            seeds = arms[k]["c"]["seeds"]
            ss = [rng.choice(seeds) for _ in seeds]
            fr = arms[k]["c"]["fracs"]
            cs.append(cstar_from_means(fr, [float(np.mean([g[f][s] for s in ss])) for f in fr])[0])
        c = solve(cs)
        if abs(c[1]) > 1e-9:
            ks.append(-c[2] / c[1])
    k = -coef[2] / coef[1] if abs(coef[1]) > 1e-9 else float("nan")
    return dict(b_eta=float(coef[1]), b_B=float(coef[2]), k=float(k),
                k_lo=float(np.percentile(ks, 2.5)), k_hi=float(np.percentile(ks, 97.5)), n_arms=len(keys))


def gain_20(arm, out_dir):
    """Cooldown gain of the 20% cooldown, seed mean: small-eval val loss at the cooldown start
    minus at the end, from the branch's csv (same validation sequences at both ends)."""
    from train import TrainConfig
    gains = []
    for s in v3.SEEDS:
        run = dict(arm.branch_run(s, 0.2), trunk=arm.trunk_name(s))
        run.pop("trunk_steps")
        path = os.path.join(out_dir, TrainConfig(**run).run_name() + ".csv")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            rows = list(csv.DictReader(f))
        gains.append(float(rows[0]["val_loss"]) - float(rows[-1]["val_loss"]))
    return float(np.mean(gains)) if gains else None


def cmd_report(a):
    arms, noise, R = collect(a.out_dir, a.noise_dir)
    pre = None
    if os.path.exists(PRED_FILE):
        with open(PRED_FILE) as f:
            pre = json.load(f)
    committed = pre is not None
    if pre is None:
        print("WARNING: no analysis/v3_predictions.json; computing predictions now (not pre-committed)")
        pre = make_predictions(arms)
    res = dict(predictions_precommitted=committed, arms={}, scores={}, rq={})
    lines = ["# v3 results: which noise temperature sets the best cooldown length", "",
             f"Predictions {'were committed before stage 2' if committed else 'were NOT pre-committed'}.", ""]

    # per-arm table
    lines += ["## Best cooldown fraction per arm (1-sqrt, 98.3M tokens)", "",
              "| arm | batch | peak LR | c* [95% CI] | best grid | seeds | B_noise raw (seq) | eta/B | eta/sqrt(B) | measured temp |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for key, d in arms.items():
        arm, c, p = d["arm"], d["c"], d["pred"]
        gain = gain_20(arm, a.out_dir)
        res["arms"][key] = dict(batch_size=arm.batch_size, lr=arm.lr, heldout=arm.heldout,
                                c=c, pred=p, gain20=gain)
        cs = "n/a" if c is None else f"{c['cstar']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]" + (" EDGE" if c["edge"] else "")
        f3 = lambda v: "n/a" if v is None else f"{v:.3g}"
        lines.append(f"| {key}{' (held out)' if arm.heldout else ''} | {arm.batch_size} | {arm.lr:g} | {cs} | "
                     f"{'n/a' if c is None else c['best_grid']} | {'n/a' if c is None else len(c['seeds'])} | "
                     f"{f3(p.get('B_noise_raw'))} | {f3(p['lin'])} | {f3(p['sqrt'])} | {f3(p['meas'])} |")

    # RQ20: noise grows during training?
    lines += ["", "## RQ20: gradient noise scale along training", ""]
    rq20 = {}
    for key in arms:
        ms = sorted([r for r in noise if r["arm"] == key], key=lambda r: r["step"])
        if len(ms) < 3:
            continue
        by_step = {}
        for m in ms:
            by_step.setdefault(m["step"], []).append(m["raw"]["B_noise"])
        st = sorted(by_step)
        rho, pv = spearman(st, [np.mean(by_step[s]) for s in st])
        rq20[key] = dict(steps=st, B_noise_raw=[float(np.mean(by_step[s])) for s in st], spearman=rho)
        lines.append(f"- {key}: B_noise (raw, sequences) at {[round(s / arms[key]['arm'].steps, 2) for s in st]} "
                     f"of training = {[round(float(np.mean(by_step[s])), 1) for s in st]}; Spearman with step {rho:+.2f}")
    grows = [v["spearman"] > 0 for v in rq20.values()]
    res["rq"]["RQ20"] = dict(per_arm=rq20, verdict=("grows in every arm" if grows and all(grows) else
                                                    f"grows in {sum(grows)}/{len(grows)} arms"))
    lines.append(f"\nVerdict: B_noise {res['rq']['RQ20']['verdict']}.")

    # RQ21: cooldown gain vs temperature
    xs = [(res["arms"][k]["gain20"], arms[k]["pred"]["meas"]) for k in arms
          if res["arms"][k]["gain20"] is not None and arms[k]["pred"]["meas"]]
    if len(xs) >= 4:
        rho, pv = spearman([x[1] for x in xs], [x[0] for x in xs])
        res["rq"]["RQ21"] = dict(spearman=rho, p=pv, n=len(xs),
                                 verdict="reproduced" if rho > 0 and pv < 0.05 else "not reproduced")
        lines += ["", "## RQ21: loss removed by a 20% cooldown vs measured temperature", "",
                  f"Spearman {rho:+.2f} (p = {pv:.3f}, n = {len(xs)} arms): {res['rq']['RQ21']['verdict']}."]

    # RQ22: held-out predictions
    lines += ["", "## RQ22: held-out predictions (fit on the 4 training arms)", "",
              "| arm | observed c* | " + " | ".join(f"pred ({k})" for k in PREDICTORS) + " |",
              "|---|---|" + "---|" * len(PREDICTORS)]
    errs = {k: [] for k in PREDICTORS}
    regs = {k: [] for k in PREDICTORS + ["fixed20"]}
    for arm in v3.HELDOUT:
        c = arms[arm.key]["c"]
        if c is None:
            continue
        h = pre["heldout"].get(arm.key, {})
        cells = []
        for k in PREDICTORS:
            pc = h.get(f"cstar_{k}")
            if pc:
                errs[k].append(abs(math.log(pc) - math.log(c["cstar"])))
                regs[k].append(regret(c, nearest_grid(c["fracs"], pc)))
                cells.append(f"{pc:.3f}")
            else:
                cells.append("n/a")
        if 0.2 in c["fracs"]:
            regs["fixed20"].append(regret(c, 0.2))
        lines.append(f"| {arm.key} | {c['cstar']:.3f} | " + " | ".join(cells) + " |")
    lines += ["", "| predictor | held-out mean abs error in ln c* | mean regret (nats) | n |", "|---|---|---|---|"]
    for k in PREDICTORS + ["fixed20"]:
        e = errs.get(k, [])
        res["scores"][k] = dict(mae_log=float(np.mean(e)) if e else None,
                                regret=float(np.mean(regs[k])) if regs[k] else None, n=len(regs[k]))
        lines.append(f"| {k} | {'n/a' if not e else f'{np.mean(e):.3f}'} | "
                     f"{'n/a' if not regs[k] else f'{np.mean(regs[k]):.4f}'} | {len(regs[k])} |")
    ok = {k: v for k, v in res["scores"].items() if k != "fixed20" and v["mae_log"] is not None}
    if ok:
        win = min(ok, key=lambda k: ok[k]["mae_log"])
        beats = (res["scores"]["fixed20"]["regret"] is not None
                 and ok[win]["regret"] < res["scores"]["fixed20"]["regret"])
        res["rq"]["RQ22"] = dict(winner=win, beats_fixed20=beats)
        lines.append(f"\nVerdict: lowest held-out error: **{win}**; its regret "
                     f"{'is' if beats else 'is not'} below the fixed-20% rule's.")

    # secondary: all-arm checks
    keys = [k for k in arms if arms[k]["c"] is not None]
    lines += ["", "## RQ22, secondary: all arms", ""]
    for k in PREDICTORS:
        pts = [(arms[q]["pred"][k], arms[q]["c"]["cstar"]) for q in keys if arms[q]["pred"][k]]
        if len(pts) >= 4:
            rho, pv = spearman([p[0] for p in pts], [p[1] for p in pts])
            loo = []
            for i in range(len(pts)):
                rest = pts[:i] + pts[i + 1:]
                a_, b_ = fit([p[0] for p in rest], [p[1] for p in rest])
                loo.append(abs(a_ + b_ * math.log(pts[i][0]) - math.log(pts[i][1])))
            res["rq"].setdefault("RQ22_all", {})[k] = dict(spearman=rho, p=pv, loo_mae_log=float(np.mean(loo)), n=len(pts))
            lines.append(f"- {k}: Spearman {rho:+.2f} (p = {pv:.3f}), leave-one-arm-out mean abs error in ln c* "
                         f"{np.mean(loo):.3f} (n = {len(pts)})")
    ex = exponent_fit(arms)
    if ex:
        res["rq"]["exponent"] = ex
        lines.append(f"- temperature exponent k in eta / B^k, fitted over all arms: {ex['k']:.2f} "
                     f"[{ex['k_lo']:.2f}, {ex['k_hi']:.2f}] (bootstrap over seeds; NQM: SGD 1, Adam-like "
                     f"{nqm_slope('adam')}; square-root rule 0.5)")

    # RQ23 theory
    lines += ["", "## RQ23: noisy quadratic model (nqm.py)", ""]
    for opt in ("sgd", "adam"):
        lines.append(f"- {opt}: slope of log eta_half vs log B = {nqm_slope(opt)}")

    os.makedirs(os.path.join(HERE, "analysis"), exist_ok=True)
    with open(os.path.join(HERE, "analysis", "claims_v3.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(HERE, "analysis", "claims_v3.json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.__dict__ if hasattr(o, "__dict__") else str(o))
    print("\n".join(lines))
    if not a.no_figures:
        figures(arms, noise, pre)


def nqm_slope(opt):
    p = os.path.join(HERE, "analysis", "nqm.json")
    if not os.path.exists(p):
        return "n/a (run nqm.py)"
    with open(p) as f:
        s = json.load(f)["opt"][opt]["slope_log_eta_half"]
    return "n/a" if s is None else f"{s:.2f}"


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def figures(arms, noise, pre):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 9})
    fdir = os.path.join(HERE, "figures")
    os.makedirs(fdir, exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(fdir, f"{name}.{ext}"), dpi=200)
        plt.close(fig)

    from matplotlib.ticker import NullFormatter
    cmap = plt.get_cmap("viridis")
    order = sorted(arms, key=lambda k: (arms[k]["arm"].batch_size, arms[k]["arm"].lr))
    lab = {k: f"B={arms[k]['arm'].batch_size}, η={arms[k]['arm'].lr * 1e3:g}e-3"
              + (" (held out)" if arms[k]["arm"].heldout else "") for k in arms}
    color = {k: cmap(i / max(1, len(order) - 1)) for i, k in enumerate(order)}

    # noise along training
    if noise:
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
        for k in order:
            ms = [r for r in noise if r["arm"] == k]
            if not ms:
                continue
            st = sorted({m["step"] for m in ms})
            for j, space in enumerate(("raw", "adam")):
                y = [np.mean([m[space]["B_noise"] * 256 for m in ms if m["step"] == s]) for s in st]
                ax[j].plot([s / arms[k]["arm"].steps for s in st], y, marker="o", ms=3, color=color[k],
                           ls="--" if arms[k]["arm"].heldout else "-", label=lab[k])
        ax[0].set(xlabel="fraction of training", ylabel="gradient noise scale (tokens)", yscale="log",
                  title="raw gradients")
        ax[1].set(xlabel="fraction of training", yscale="log", title="Adam-preconditioned")
        fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=6.5,
                   frameon=False)
        fig.tight_layout(rect=(0, 0.14, 1, 1))
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(fdir, f"v3_noise.{ext}"), dpi=200)
        plt.close(fig)

    # c* vs each predictor
    fig, ax = plt.subplots(1, 4, figsize=(9.0, 2.8), sharey=True)
    labels = dict(batch=r"$B / B_{noise}$", lin=r"$\eta / B$", sqrt=r"$\eta / \sqrt{B}$",
                  meas=r"$\eta\, \mathrm{tr}\Sigma_{Adam} / B$")
    for j, p in enumerate(PREDICTORS):
        f = pre["fits"].get(p) if pre else None
        xs = []
        for k in order:
            d = arms[k]
            x = d["pred"][p]
            if x is None or d["c"] is None:
                continue
            xs.append(x)
            c = d["c"]
            ax[j].errorbar([x], [c["cstar"]], yerr=[[c["cstar"] - c["lo"]], [c["hi"] - c["cstar"]]]
                           if math.isfinite(c["lo"]) else None, fmt="o", ms=4, color=color[k],
                           mfc="white" if d["arm"].heldout else color[k], capsize=2,
                           label=lab[k] if j == 0 else None)
        if f and xs:
            g = np.geomspace(min(xs), max(xs), 50)
            ax[j].plot(g, np.exp(f["a"] + f["b"] * np.log(g)), "k:", lw=1)
        ax[j].set(xscale="log", yscale="log", xlabel=labels[p])
        ax[j].xaxis.set_minor_formatter(NullFormatter())
        ax[j].yaxis.set_minor_formatter(NullFormatter())
        ax[j].set_yticks([0.05, 0.1, 0.2, 0.3, 0.5])
        ax[j].set_yticklabels(["0.05", "0.1", "0.2", "0.3", "0.5"])
    ax[0].set_ylabel("best cooldown fraction c*")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=6.5,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fdir, f"v3_cstar.{ext}"), dpi=200)
    plt.close(fig)

    # loss vs cooldown fraction, every arm
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for k in order:
        c = arms[k]["c"]
        if c is None:
            continue
        ax.plot(c["fracs"], np.array(c["means"]) - min(c["means"]), marker="o", ms=3, color=color[k],
                ls="--" if arms[k]["arm"].heldout else "-", label=lab[k])
    ax.set(xscale="log", xlabel="cooldown fraction", ylabel="loss − arm's best (nats)")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.05, 0.1, 0.2, 0.4, 0.8])
    ax.set_xticklabels(["0.05", "0.1", "0.2", "0.4", "0.8"])
    ax.set_ylim(-0.002, 0.08)
    ax.legend(fontsize=5.5, ncol=1)
    save(fig, "v3_curves")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["predict", "edges", "report"])
    p.add_argument("--out_dir", default=os.path.join(HERE, "results"))
    p.add_argument("--noise_dir", default=NOISE_DIR)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no_figures", action="store_true")
    a = p.parse_args(argv)
    dict(predict=cmd_predict, edges=cmd_edges, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
