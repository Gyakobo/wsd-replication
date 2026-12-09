"""
Analysis for the WSD-vs-cosine replication. Needs no GPU: reads results/*.json and *.csv.

    python analyze.py pilot      # after configs/0_pilot.yaml: timing + branch check
    python analyze.py pick_lr    # after configs/1_lr_sweep.yaml: writes configs/best_lr.yaml
    python analyze.py report     # after configs/2_main.yaml: verdict for every claim,
                                 # analysis/claims.md, analysis/claims.json and figures/*.png

All comparisons are PAIRED by seed: runs with the same seed start from the same weights
and see the same batches in the same order, so differences between schedules are measured
on the same "draw". For each comparison we report the mean paired difference in final
validation loss (nats, big evaluation = 200 x 32 sequences of 256 tokens) with a 95%
t-interval over seeds, and classify it against the pre-registered margin MARGIN.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MARGIN = 0.02          # nats; pre-registered equivalence margin (see PROTOCOL.md)
LENGTHS = [3000, 6000, 12000, 24000]
FRACS = [0.05, 0.1, 0.2, 0.4, 0.6]
LR_GRID_STEPS = 6000
LR_SEEDS = (0, 1)


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
# v1's setting. v2 runs (other batches, sizes, warmups, weight decays) share results/, so the
# v1 analysis keeps only runs in this setting; analyze_v2.py reads everything.
V1_SETTING = dict(n_layer=6, n_head=6, n_embd=384, batch_size=32, warmup=300, weight_decay=0.1,
                  block_size=256, data_dir="data")


def load(out_dir, v1_only=True):
    runs = []
    for path in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        with open(path) as f:
            s = json.load(f)
        s["_csv"] = path[:-5] + ".csv"
        if v1_only and (any(s["config"].get(k, v) != v for k, v in V1_SETTING.items())
                        or s["config"].get("schedule") == "rewarm"):
            continue
        runs.append(s)
    return runs


def curve(run):
    with open(run["_csv"]) as f:
        return [{k: (float(v) if v not in ("", None) else None) for k, v in r.items()}
                for r in csv.DictReader(f)]


def final(run):
    v = run.get("final_val_loss_big")
    return v if v is not None else run["final_val_loss"]


def pick(runs, **want):
    """Runs whose config matches every key in `want` (floats compared with tolerance)."""
    out = []
    for r in runs:
        c = r["config"]
        ok = True
        for k, v in want.items():
            cv = c.get(k)
            if isinstance(v, float) or isinstance(cv, float):
                ok = cv is not None and v is not None and abs(float(cv) - float(v)) < 1e-12
            else:
                ok = cv == v
            if not ok:
                break
        if ok:
            out.append(r)
    return out


def by_seed(runs):
    return {r["config"]["seed"]: r for r in runs if not r.get("diverged")}


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def t975(df):
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, df))
    except ImportError:   # small table, enough for <= 10 seeds
        table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
                 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
        return table.get(df, 1.96)


def paired(a, b):
    """Mean of a - b over shared seeds, with a 95% t-interval. a, b: {seed: value}."""
    seeds = sorted(set(a) & set(b))
    d = [a[s] - b[s] for s in seeds]
    n = len(d)
    if n == 0:
        return None
    m = sum(d) / n
    if n == 1:
        return dict(n=1, mean=m, lo=float("nan"), hi=float("nan"), diffs=d, seeds=seeds)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
    h = t975(n - 1) * sd / math.sqrt(n)
    return dict(n=n, mean=m, lo=m - h, hi=m + h, sd=sd, diffs=d, seeds=seeds)


def verdict_equiv(p, margin=MARGIN):
    """For 'A matches B' claims (diff = A - B): is the whole 95% CI inside +-margin?"""
    if p is None or p["n"] < 2:
        return "missing"
    if -margin < p["lo"] and p["hi"] < margin:
        return "equivalent"
    if p["hi"] < 0:
        return "better"           # A has clearly lower loss
    if p["lo"] > 0:
        return "worse"            # A has clearly higher loss
    return "inconclusive"


def verdict_less(p):
    """For 'A beats B' claims (diff = A - B, want < 0)."""
    if p is None or p["n"] < 2:
        return "missing"
    if p["hi"] < 0:
        return "reproduced"
    if p["lo"] > 0:
        return "contradicted"
    return "inconclusive"


def verdict_greater(p):
    """For 'A is worse than B' claims (diff = A - B, want > 0)."""
    if p is None or p["n"] < 2:
        return "missing"
    if p["lo"] > 0:
        return "reproduced"
    if p["hi"] < 0:
        return "contradicted"
    return "inconclusive"


def fmt(p):
    if p is None:
        return "n/a"
    if p["n"] < 2:
        return f"{p['mean']:+.4f} (n=1)"
    return f"{p['mean']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}] (n={p['n']})"


def finals(runs):
    return {s: final(r) for s, r in by_seed(runs).items()}


# ---------------------------------------------------------------------------
# pilot
# ---------------------------------------------------------------------------
def cmd_pilot(a):
    runs = load(a.out_dir or os.path.join(HERE, "results_pilot"))
    if not runs:
        sys.exit("no pilot results found; run: python sweep.py configs/0_pilot.yaml")
    for r in runs:
        c = r["config"]
        trained = max(1, r["steps_trained"])
        print(f"{r['name']:45s} final {final(r):.4f}  {r['minutes'] * 60 / trained:.3f} s/step"
              f"  peak mem {r['peak_mem_gb']} GB")
    br = [r for r in runs if r["config"]["trunk"]]
    sc = [r for r in runs if r["config"]["schedule"] == "wsd" and not r["config"]["trunk"]]
    if br and sc:
        d = final(br[0]) - final(sc[0])
        print(f"\nbranch - from-scratch WSD: {d:+.5f} nats "
              f"({'OK: within bf16/GPU noise' if abs(d) < 0.005 else 'LARGER THAN EXPECTED, tell Claude'})")
    sec = [r["minutes"] * 60 / max(1, r["steps_trained"]) for r in runs if not r["config"]["trunk"]]
    print(f"\nmean {sum(sec) / len(sec):.3f} s/step  ->  put this in sweep.py SEC_PER_STEP")


# ---------------------------------------------------------------------------
# LR sweep
# ---------------------------------------------------------------------------
def lr_table(runs):
    out = {}
    for sched, sel in [("cosine", dict(schedule="cosine", final_ratio=0.1)),
                       ("wsd", dict(schedule="wsd", cooldown_shape="linear", cooldown_frac=0.2, trunk=""))]:
        rows = {}
        for r in pick(runs, steps=LR_GRID_STEPS, **sel):
            if r["config"]["seed"] not in LR_SEEDS:   # main-sweep runs at 6000 steps don't count
                continue
            lr = r["config"]["lr"]
            v = float("inf") if r.get("diverged") else final(r)
            rows.setdefault(lr, []).append(v)
        out[sched] = {lr: sum(v) / len(v) for lr, v in sorted(rows.items())}
    return out


def cmd_pick_lr(a):
    runs = load(a.out_dir or os.path.join(HERE, "results"))
    table = lr_table(runs)
    best = {}
    for sched, rows in table.items():
        if not rows:
            sys.exit(f"no LR-sweep runs for {sched}; run: python sweep.py configs/1_lr_sweep.yaml")
        print(f"\n{sched}:")
        for lr, v in rows.items():
            print(f"  lr {lr:<8g} mean final loss {v:.4f}")
        lrs = list(rows)
        b = min(rows, key=rows.get)
        best[sched] = b
        if b in (lrs[0], lrs[-1]):
            print(f"  !! best LR {b:g} is at the edge of the grid: extend the grid before going on")
    print(f"\nbest peak LR: cosine {best['cosine']:g}, wsd {best['wsd']:g} "
          f"(ratio wsd/cosine = {best['wsd'] / best['cosine']:.2f}; Hägele et al. report ~0.5)")
    path = os.path.join(HERE, "configs", "best_lr.yaml")
    with open(path, "w") as f:
        f.write(f"# written by `python analyze.py pick_lr`\ncosine: {best['cosine']}\nwsd: {best['wsd']}\n")
    print(f"wrote {path}")


# ---------------------------------------------------------------------------
# main report
# ---------------------------------------------------------------------------
def cmd_report(a):
    out_dir = a.out_dir or os.path.join(HERE, "results")
    runs = load(out_dir)
    best_path = os.path.join(HERE, "configs", "best_lr.yaml")
    best = {}
    if os.path.exists(best_path):
        with open(best_path) as f:
            for line in f:
                if ":" in line and not line.startswith("#"):
                    k, v = line.split(":", 1)
                    best[k.strip()] = float(v)
    if "cosine" not in best or "wsd" not in best:
        sys.exit("configs/best_lr.yaml missing; run `python analyze.py pick_lr` first")
    lc, lw = best["cosine"], best["wsd"]

    def cos(L, ratio=0.1):
        return finals(pick(runs, schedule="cosine", steps=L, lr=lc, final_ratio=ratio))

    def wsd(L, shape, frac):
        return finals([r for r in pick(runs, schedule="wsd", steps=L, lr=lw, cooldown_shape=shape,
                                       cooldown_frac=frac) if r["config"]["trunk"]])

    res, md = {}, ["# Claims report", "",
                   f"Peak LR: cosine {lc:g}, WSD {lw:g}. Differences are paired by seed, "
                   f"final validation loss (nats), mean [95% CI]. Equivalence margin ±{MARGIN}.", ""]

    # C1: a long cosine run's mid-run checkpoints underestimate a cosine run of that length
    md += ["## C1. Cosine is only optimal when its cycle matches the training length", "",
           "| length | mid-run checkpoint of 24k cosine − cosine trained to that length | verdict |",
           "|---|---|---|"]
    long = by_seed(pick(runs, schedule="cosine", steps=24000, lr=lc, final_ratio=0.1))
    res["C1"] = {}
    for L in LENGTHS[:-1]:
        mid = {s: r["big_evals"].get(str(L), r["big_evals"].get(L)) for s, r in long.items()}
        mid = {s: v for s, v in mid.items() if v is not None}
        p = paired(mid, cos(L))
        v = verdict_greater(p)
        res["C1"][L] = dict(p, verdict=v) if p else None
        md.append(f"| {L} | {fmt(p)} | {v} |")

    # C2: WSD with 20% linear cooldown matches cosine at every length
    md += ["", "## C2. Constant LR + 20% linear cooldown matches cosine at every length", "",
           "| length | WSD linear 20% − cosine | verdict |", "|---|---|---|"]
    res["C2"] = {}
    for L in LENGTHS:
        p = paired(wsd(L, "linear", 0.2), cos(L))
        v = verdict_equiv(p)
        res["C2"][L] = dict(p, verdict=v) if p else None
        md.append(f"| {L} | {fmt(p)} | {v} |")

    # C3: 1-sqrt beats linear, gap grows with length
    md += ["", "## C3. A 1−sqrt cooldown beats linear, and the gap grows with length", "",
           "| length | sqrt 20% − linear 20% | verdict | sqrt 20% − cosine |", "|---|---|---|---|"]
    res["C3"] = {}
    gaps = {}
    for L in LENGTHS:
        p = paired(wsd(L, "sqrt", 0.2), wsd(L, "linear", 0.2))
        q = paired(wsd(L, "sqrt", 0.2), cos(L))
        res["C3"][L] = dict(p, verdict=verdict_less(p)) if p else None
        gaps[L] = {s: d for s, d in zip(p["seeds"], p["diffs"])} if p else {}
        md.append(f"| {L} | {fmt(p)} | {verdict_less(p)} | {fmt(q)} |")
    g = paired(gaps.get(LENGTHS[-1], {}), gaps.get(LENGTHS[0], {}))
    res["C3"]["gap_growth"] = dict(g, verdict=verdict_less(g)) if g else None
    md.append(f"\nGap growth (gap at {LENGTHS[-1]} − gap at {LENGTHS[0]}; negative = gap grows): "
              f"{fmt(g)} → {verdict_less(g)}")

    # C4: cooldown length at 12k
    L = 12000
    md += ["", f"## C4. Cooldown length (at {L} steps)", "",
           "| cooldown | linear − cosine | sqrt − cosine |", "|---|---|---|"]
    res["C4"] = {}
    for f in FRACS:
        pl, ps = paired(wsd(L, "linear", f), cos(L)), paired(wsd(L, "sqrt", f), cos(L))
        res["C4"][f] = dict(linear=pl, sqrt=ps)
        md.append(f"| {f:.0%} | {fmt(pl)} | {fmt(ps)} |")
    sub = {}
    for shape in ("linear", "sqrt"):
        p10 = paired(wsd(L, shape, 0.1), cos(L))
        p20 = paired(wsd(L, shape, 0.2), cos(L))
        p5 = paired(wsd(L, shape, 0.05), cos(L))
        plat = paired(wsd(L, shape, 0.4), wsd(L, shape, 0.2))
        sub[shape] = dict(
            surpass_10=verdict_less(p10), surpass_20=verdict_less(p20),
            five_pct_nearly_matches=verdict_equiv(p5),
            plateau_beyond_20=("reproduced" if plat and plat["n"] >= 2 and plat["hi"] < MARGIN
                               and plat["lo"] > -MARGIN else
                               ("contradicted (still improving)" if plat and plat["n"] >= 2 and plat["hi"] < -MARGIN
                                else "inconclusive")))
        md.append(f"\n{shape}: 10% beats cosine: {sub[shape]['surpass_10']}; 20% beats cosine: "
                  f"{sub[shape]['surpass_20']}; 5% within ±{MARGIN} of cosine: "
                  f"{sub[shape]['five_pct_nearly_matches']}; 40% vs 20% {fmt(plat)} → plateau: "
                  f"{sub[shape]['plateau_beyond_20']}")
    res["C4"]["verdicts"] = sub

    # C5: LR sensitivity (from the LR sweep)
    table = lr_table(runs)
    md += ["", "## C5. LR sensitivity and optimal peak LR (6000 steps, 2 seeds)", "",
           "| peak LR | cosine | WSD linear 20% |", "|---|---|---|"]
    for lr in sorted(set(table["cosine"]) | set(table["wsd"])):
        c, w = table["cosine"].get(lr), table["wsd"].get(lr)
        md.append(f"| {lr:g} | {c:.4f} | {w:.4f} |" if c is not None and w is not None
                  else f"| {lr:g} | {c} | {w} |")
    ratio = lw / lc
    res["C5"] = dict(best_cosine=lc, best_wsd=lw, ratio=ratio, table={k: {str(x): y for x, y in v.items()}
                                                                      for k, v in table.items()})
    md.append(f"\nBest WSD LR / best cosine LR = {ratio:.2f} (Hägele et al.: about 0.5).")

    # cosine to zero vs to 10%
    p = paired(cos(12000, 0.0), cos(12000, 0.1))
    res["cosine_to_zero"] = dict(p, verdict=verdict_less(p)) if p else None
    md += ["", "## Cosine to 0 vs cosine to 10% (12000 steps)", "",
           f"cosine→0 − cosine→10%: {fmt(p)} → {verdict_less(p)} (Hägele et al.: annealing to zero lowers loss)"]
    # how much of WSD's lead over cosine-to-10% remains against cosine-to-0
    res["vs_cosine_to_zero"] = {}
    for shape in ("linear", "sqrt"):
        q = paired(wsd(12000, shape, 0.2), cos(12000, 0.0))
        res["vs_cosine_to_zero"][shape] = dict(q, verdict=verdict_equiv(q)) if q else None
        md.append(f"WSD {shape} 20% − cosine→0: {fmt(q)} → {verdict_equiv(q)}")

    # C6: compute of one trunk + cooldowns vs separate cosine runs (losses: see C2)
    cos_steps = sum(LENGTHS)
    trunk_steps = int(0.8 * LENGTHS[-1])
    branch_steps = sum(int(round(0.2 * x)) for x in LENGTHS)
    frac = (trunk_steps + branch_steps) / cos_steps
    c2_ok = all(res["C2"].get(x) and res["C2"][x]["verdict"] in ("equivalent", "better") for x in LENGTHS)
    res["C6"] = dict(cosine_steps=cos_steps, wsd_steps=trunk_steps + branch_steps, fraction=frac,
                     losses_match=c2_ok)
    md += ["", "## C6. One constant-LR run + cooldowns replaces separate cosine runs", "",
           f"Covering lengths {LENGTHS} takes {cos_steps} steps with separate cosine runs and "
           f"{trunk_steps + branch_steps} steps with one trunk + 20% cooldowns ({frac:.0%} of the compute). "
           f"Losses match at every length (from C2): {'yes' if c2_ok else 'no'}."]

    # validity: branched vs from-scratch WSD
    sc = by_seed([r for r in pick(runs, schedule="wsd", steps=12000, lr=lw, cooldown_shape="linear",
                                  cooldown_frac=0.2) if not r["config"]["trunk"]])
    br = by_seed([r for r in pick(runs, schedule="wsd", steps=12000, lr=lw, cooldown_shape="linear",
                                  cooldown_frac=0.2) if r["config"]["trunk"]])
    if sc and br:
        s = sorted(set(sc) & set(br))[0]
        d = final(br[s]) - final(sc[s])
        res["branch_check"] = d
        md += ["", "## Validity check", "",
               f"Branched − from-scratch WSD (12000 steps, seed {s}): {d:+.5f} nats."]

    os.makedirs(os.path.join(HERE, "analysis"), exist_ok=True)
    with open(os.path.join(HERE, "analysis", "claims.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(HERE, "analysis", "claims.json"), "w") as f:
        json.dump(res, f, indent=2, default=str)
    print("\n".join(md))
    print("\nwrote analysis/claims.md and analysis/claims.json")
    if not a.no_figures:
        figures(runs, lc, lw, cos, wsd, table)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def figures(runs, lc, lw, cos, wsd, table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = os.path.join(HERE, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"cosine": "#2a6fdb", "linear": "#e08a1e", "sqrt": "#1a9e6e", "constant": "#888888"}

    def ms(d):
        v = list(d.values())
        if not v:
            return float("nan"), 0.0
        m = sum(v) / len(v)
        sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
        return m, sd

    # Fig 1: final loss vs length (C1, C2, C3)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    series = [("cosine (to 10%)", colors["cosine"], [cos(L) for L in LENGTHS]),
              ("WSD, 20% linear", colors["linear"], [wsd(L, "linear", 0.2) for L in LENGTHS]),
              ("WSD, 20% 1−sqrt", colors["sqrt"], [wsd(L, "sqrt", 0.2) for L in LENGTHS])]
    for label, c, ds in series:
        m = [ms(d) for d in ds]
        ax.errorbar(LENGTHS, [x[0] for x in m], yerr=[x[1] for x in m], marker="o", ms=4,
                    capsize=3, color=c, label=label)
    long = by_seed(pick(runs, schedule="cosine", steps=24000, lr=lc, final_ratio=0.1))
    if long:
        mids = [ms({s: r["big_evals"].get(str(L)) for s, r in long.items()
                    if r["big_evals"].get(str(L)) is not None}) for L in LENGTHS[:-1]]
        ax.plot(LENGTHS[:-1], [x[0] for x in mids], "x--", color=colors["cosine"], alpha=0.6,
                label="mid-run checkpoints of 24k cosine")
    ax.set_xscale("log", base=2)
    ax.set_xticks(LENGTHS)
    ax.set_xticklabels([f"{L // 1000}k" for L in LENGTHS])
    ax.set_xlabel("training steps")
    ax.set_ylabel("final validation loss (nats)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "loss_vs_length.png"), dpi=200)
    fig.savefig(os.path.join(fig_dir, "loss_vs_length.pdf"))   # vector, for the paper
    plt.close(fig)

    # Fig 2: cooldown length at 12k (C4)
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    cm, _ = ms(cos(12000))
    for shape in ("linear", "sqrt"):
        m = [ms(wsd(12000, shape, f)) for f in FRACS]
        ax.errorbar([f * 100 for f in FRACS], [x[0] for x in m], yerr=[x[1] for x in m], marker="o",
                    ms=4, capsize=3, color=colors[shape], label=f"WSD, {'1−sqrt' if shape == 'sqrt' else shape}")
    ax.axhline(cm, color=colors["cosine"], ls="--", lw=1, label="cosine (to 10%)")
    ax.set_xlabel("cooldown length (% of 12k steps)")
    ax.set_ylabel("final validation loss (nats)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "cooldown_length.png"), dpi=200)
    fig.savefig(os.path.join(fig_dir, "cooldown_length.pdf"))   # vector, for the paper
    plt.close(fig)

    # Fig 3: LR sweep (C5)
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    for sched, c, label in [("cosine", colors["cosine"], "cosine (to 10%)"),
                            ("wsd", colors["linear"], "WSD, 20% linear")]:
        rows = {k: v for k, v in table[sched].items() if math.isfinite(v)}
        ax.plot(list(rows), list(rows.values()), "o-", color=c, ms=4, label=label)
    ax.set_xscale("log", base=2)
    grid = sorted(set(table["cosine"]) | set(table["wsd"]))
    ax.set_xticks(grid)
    ax.set_xticklabels([f"{x:g}" for x in grid])
    ax.minorticks_off()
    ax.set_xlabel("peak learning rate")
    ax.set_ylabel("final validation loss (nats)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "lr_sweep.png"), dpi=200)
    fig.savefig(os.path.join(fig_dir, "lr_sweep.pdf"))   # vector, for the paper
    plt.close(fig)

    # Fig 4: loss curves at 12k, seed 0: cosine vs trunk + cooldowns
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    c0 = by_seed(pick(runs, schedule="cosine", steps=12000, lr=lc, final_ratio=0.1)).get(0)
    trunk = by_seed(pick(runs, schedule="constant", lr=lw)).get(0)
    if c0:
        cv = curve(c0)
        ax.plot([r["step"] for r in cv], [r["val_loss"] for r in cv], color=colors["cosine"], lw=1.2,
                label="cosine (to 10%)")
    if trunk:
        tv = [r for r in curve(trunk) if r["step"] <= 12000]
        ax.plot([r["step"] for r in tv], [r["val_loss"] for r in tv], color=colors["constant"], lw=1,
                label="constant LR (trunk)")
    for shape in ("linear", "sqrt"):
        b = by_seed([r for r in pick(runs, schedule="wsd", steps=12000, lr=lw, cooldown_shape=shape,
                                     cooldown_frac=0.2) if r["config"]["trunk"]]).get(0)
        if b:
            bv = curve(b)
            ax.plot([r["step"] for r in bv], [r["val_loss"] for r in bv], color=colors[shape], lw=1.2,
                    label=f"20% {'1−sqrt' if shape == 'sqrt' else 'linear'} cooldown")
    ax.set_xlabel("step")
    ax.set_ylabel("validation loss (nats)")
    lo = [v for v in ([final(c0)] if c0 else [])]
    if lo:
        ax.set_ylim(lo[0] - 0.1, lo[0] + 0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "curves_12k.png"), dpi=200)
    fig.savefig(os.path.join(fig_dir, "curves_12k.pdf"))   # vector, for the paper
    plt.close(fig)
    print(f"wrote figures to {fig_dir}/")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["pilot", "pick_lr", "report"])
    p.add_argument("--out_dir", default="")
    p.add_argument("--no_figures", action="store_true")
    a = p.parse_args()
    {"pilot": cmd_pilot, "pick_lr": cmd_pick_lr, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
