"""
Analysis of the v2 extension (PROTOCOL.md, "Extension v2"). Needs no GPU.

    python analyze_v2.py pilot      # after configs/v2_0_pilot.yaml
    python analyze_v2.py pick_lr    # after the v2_1* sweeps: adds keys to configs/best_lr.yaml
    python analyze_v2.py report     # after the v2_2..v2_5 sweeps: analysis/claims_v2.{md,json},
                                    # figures/v2_*.{png,pdf}

Statistics, margin and verdict wording are v1's (analyze.py): paired-by-seed differences in
final validation loss with 95% t-intervals, equivalence margin 0.02 nats.
"""
import argparse
import json
import math
import os
import sys

import analyze as A
from analyze import MARGIN, final, fmt, paired, verdict_equiv, verdict_greater, verdict_less

HERE = os.path.dirname(os.path.abspath(__file__))
BEST_LR_FILE = os.path.join(HERE, "configs", "best_lr.yaml")
LENGTHS = [3000, 6000, 12000, 24000]
BATCHES = [32, 64, 128, 256]
FRACS = [0.1, 0.2, 0.4, 0.6, 0.8]
BASE = dict(n_layer=6, n_embd=384, batch_size=32, warmup=300, weight_decay=0.1, data_dir="data")
GPT2S = dict(BASE, n_layer=12, n_embd=768)
WT = dict(BASE, data_dir="data/wt103")
V1_LR = dict(cosine=0.0024, wsd=0.0012)


def bs_setup(b):
    return dict(batch_size=b, steps=12000 * 32 // b, warmup=int(round(300 * 32 / b)))


# ---------------------------------------------------------------------------
# selection helpers
# ---------------------------------------------------------------------------
class Runs:
    def __init__(self, out_dir):
        self.all = A.load(out_dir, v1_only=False)

    def sel(self, setting=None, branch=None, **kw):
        want = dict(BASE if setting is None else setting)
        want.update(kw)
        rs = A.pick(self.all, **want)
        if branch is not None:
            rs = [r for r in rs if bool(r["config"]["trunk"]) == branch]
        return rs

    def finals(self, setting=None, branch=None, seeds=None, **kw):
        out = {}
        for r in self.sel(setting, branch, **kw):
            s = r["config"]["seed"]
            if (seeds is None or s in seeds) and not r.get("diverged"):
                out[s] = final(r)
        return out

    # common run families
    def cosine(self, L, lr, ratio=0.1, setting=None, **kw):
        return self.finals(setting, schedule="cosine", steps=L, lr=lr, final_ratio=ratio, **kw)

    def linear0(self, L, lr, setting=None, **kw):
        return self.finals(setting, schedule="linear", steps=L, lr=lr, final_ratio=0.0, **kw)

    def wsd(self, L, lr, shape, frac, setting=None, **kw):
        # a branch and its from-scratch twin are the same run; prefer the branch
        b = self.finals(setting, True, schedule="wsd", steps=L, lr=lr, cooldown_shape=shape,
                        cooldown_frac=frac, **kw)
        s = self.finals(setting, False, schedule="wsd", steps=L, lr=lr, cooldown_shape=shape,
                        cooldown_frac=frac, **kw)
        return {**s, **b}


def verdict_dir(p):
    """Direction-neutral verdict for A − B: which one has lower loss, if either clearly does."""
    if p is None or p["n"] < 2:
        return "missing"
    if p["hi"] < 0:
        return "first lower"
    if p["lo"] > 0:
        return "second lower"
    return "no clear difference"


def mean(d):
    v = list(d.values())
    return sum(v) / len(v) if v else float("nan")


def sd(d):
    v = list(d.values())
    if len(v) < 2:
        return 0.0
    m = mean(d)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def best_of(table):
    """table: {lr: mean loss}. Returns (best lr, at_edge)."""
    ok = {lr: v for lr, v in table.items() if math.isfinite(v)}
    if not ok:
        return None, False
    b = min(ok, key=ok.get)
    lrs = sorted(table)
    return b, b in (lrs[0], lrs[-1])


def read_best():
    best = {}
    if os.path.exists(BEST_LR_FILE):
        with open(BEST_LR_FILE) as f:
            for line in f:
                if ":" in line and not line.lstrip().startswith("#"):
                    k, v = line.split(":", 1)
                    best[k.strip()] = float(v)
    return best


def write_best(best):
    with open(BEST_LR_FILE, "w") as f:
        f.write("# written by `python analyze.py pick_lr` (cosine, wsd) and "
                "`python analyze_v2.py pick_lr` (the rest)\n")
        for k in sorted(best):
            f.write(f"{k}: {best[k]}\n")


# ---------------------------------------------------------------------------
# LR tables
# ---------------------------------------------------------------------------
def lr_tables(R):
    """{key: {lr: mean final loss over the sweep's seeds (inf if any diverged)}}."""
    t = {}

    def add(key, lr, d, n_expected):
        if not d:
            return
        v = mean(d) if len(d) == n_expected else float("inf")
        t.setdefault(key, {})[lr] = v

    seeds = (0, 1)
    for L, tag in [(3000, "3k"), (6000, "6k"), (12000, "12k"), (24000, "24k")]:
        for lr in (6e-4, 1.2e-3, 2.4e-3, 4.8e-3, 3e-4):
            add(f"cosine_{tag}", lr, {s: v for s, v in R.cosine(L, lr).items() if s in seeds}, 2)
            add(f"wsd_{tag}", lr, {s: v for s, v in R.wsd(L, lr, "linear", 0.2).items() if s in seeds}, 2)
    for lr in (1.2e-3, 2.4e-3, 4.8e-3):
        add("cosine0_12k", lr, {s: v for s, v in R.cosine(12000, lr, 0.0).items() if s in seeds}, 2)
        add("linear0_12k", lr, {s: v for s, v in R.linear0(12000, lr).items() if s in seeds}, 2)
    for b in BATCHES[1:]:
        st = dict(BASE, **bs_setup(b))
        steps = st.pop("steps")
        for lr in (6e-4, 1.2e-3, 2.4e-3, 4.8e-3, 9.6e-3):
            add(f"cosine_bs{b}", lr, {s: v for s, v in R.cosine(steps, lr, setting=st).items() if s == 0}, 1)
            add(f"wsd_bs{b}", lr, {s: v for s, v in R.wsd(steps, lr, "linear", 0.2, setting=st).items() if s == 0}, 1)
    for lr in (3e-4, 6e-4, 1.2e-3, 2.4e-3, 4.8e-3, 9.6e-3):
        add("cosine_wt103", lr, {s: v for s, v in R.cosine(6000, lr, setting=WT).items() if s == 0}, 1)
        add("wsd_wt103", lr, {s: v for s, v in R.wsd(6000, lr, "linear", 0.2, setting=WT).items() if s == 0}, 1)
    for lr in (1.5e-4, 3e-4, 6e-4, 1.2e-3, 2.4e-3):
        add("cosine_gpt2s", lr, {s: v for s, v in R.cosine(6000, lr, setting=GPT2S).items() if s == 0}, 1)
        add("wsd_gpt2s", lr, {s: v for s, v in R.wsd(6000, lr, "linear", 0.2, setting=GPT2S).items() if s == 0}, 1)
    return t


def cmd_pick_lr(a):
    R = Runs(a.out_dir or os.path.join(HERE, "results"))
    best = read_best()
    edges = []
    for key, table in sorted(lr_tables(R).items()):
        if key in ("cosine_6k", "wsd_6k"):
            continue   # v1's LR sweep; its picks are the keys cosine / wsd
        b, edge = best_of(table)
        if b is None:
            print(f"{key:14s} every run diverged or is missing")
            continue
        cells = "  ".join(f"{lr:g}:{v:.4f}" for lr, v in sorted(table.items()))
        print(f"{key:14s} best {b:<8g} {'(EDGE of grid: extend it)' if edge else ''}\n    {cells}")
        if b is not None:
            best[key] = b
        if edge:
            edges.append(key)
    write_best(best)
    print(f"\nwrote {BEST_LR_FILE}")
    if edges:
        print("!! best LR at the grid edge for: " + ", ".join(edges) +
              ". Pre-registered rule: add one LR beyond the edge before stage B.")


# ---------------------------------------------------------------------------
# pilot
# ---------------------------------------------------------------------------
def cmd_pilot(a):
    R = Runs(a.out_dir or os.path.join(HERE, "results_pilot_v2"))
    if not R.all:
        sys.exit("no v2 pilot results; run: python sweep.py configs/v2_0_pilot.yaml")
    for r in R.all:
        print(f"{r['name']:60s} final {final(r):.4f}  "
              f"{r['minutes'] * 60 / max(1, r['steps_trained']):.3f} s/step  peak mem {r['peak_mem_gb']} GB")
    br = [r for r in R.all if r["config"]["trunk"] and r["config"]["schedule"] == "wsd"]
    sc = [r for r in R.all if r["config"]["schedule"] == "wsd" and not r["config"]["trunk"]]
    if br and sc:
        d = final(br[0]) - final(sc[0])
        print(f"\nbranch - from-scratch (wd 0, warmup 150, cos cooldown): {d:+.5f} nats "
              f"({'OK' if abs(d) < 0.005 else 'LARGER THAN EXPECTED, tell Claude'})")


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def cmd_report(a):
    R = Runs(a.out_dir or os.path.join(HERE, "results"))
    best = read_best()
    res, md = {}, ["# Claims report, v2 extension", "",
                   f"Paired by seed, final validation loss (nats), mean [95% CI]; margin ±{MARGIN}.", ""]
    tables = lr_tables(R)

    # RQ9: optimal LR vs horizon
    md += ["## RQ9. Does the optimal peak LR fall as training gets longer?", "",
           "| schedule | 3k | 6k | 12k | 24k | verdict |", "|---|---|---|---|---|---|"]
    res["RQ9"] = {}
    for sched in ("cosine", "wsd"):
        bests = {tag: best_of(tables.get(f"{sched}_{tag}", {}))[0] for tag in ("3k", "6k", "12k", "24k")}
        if bests["3k"] and bests["24k"]:
            v = ("reproduced" if bests["24k"] < bests["3k"] else
                 "contradicted" if bests["24k"] > bests["3k"] else "inconclusive (same grid point)")
        else:
            v = "missing"
        res["RQ9"][sched] = dict(best=bests, verdict=v)
        md.append(f"| {sched} | " + " | ".join(f"{bests[t]:g}" if bests[t] else "–"
                                                 for t in ("3k", "6k", "12k", "24k")) + f" | {v} |")
    ratios = {t: (res["RQ9"]["wsd"]["best"][t] / res["RQ9"]["cosine"]["best"][t]
                  if res["RQ9"]["wsd"]["best"][t] and res["RQ9"]["cosine"]["best"][t] else None)
              for t in ("3k", "6k", "12k", "24k")}
    res["RQ9"]["wsd_over_cosine"] = ratios
    md.append("\nBest WSD LR / best cosine LR per horizon: " +
              ", ".join(f"{t} {r:.2f}" if r else f"{t} –" for t, r in ratios.items()))

    # RQ10: C2 with both schedules re-tuned at each horizon (seeds 0-1, descriptive)
    md += ["", "## RQ10. WSD (20% linear) vs cosine, each at its own best LR for that horizon (seeds 0–1)", "",
           "| length | best WSD − best cosine | both seeds same sign |", "|---|---|---|"]
    res["RQ10"] = {}
    for L, tag in [(3000, "3k"), (6000, "6k"), (12000, "12k"), (24000, "24k")]:
        lw, lc = res["RQ9"]["wsd"]["best"][tag], res["RQ9"]["cosine"]["best"][tag]
        if not (lw and lc):
            continue
        p = paired({s: v for s, v in R.wsd(L, lw, "linear", 0.2).items() if s in (0, 1)},
                   {s: v for s, v in R.cosine(L, lc).items() if s in (0, 1)})
        same = p and p["n"] == 2 and (p["diffs"][0] > 0) == (p["diffs"][1] > 0)
        res["RQ10"][L] = dict(p or {}, consistent=bool(same))
        md.append(f"| {L} | {p['mean']:+.4f} (seeds: {', '.join(f'{d:+.4f}' for d in p['diffs'])}) | "
                  f"{'yes' if same else 'no'} |" if p else f"| {L} | – | – |")

    # RQ12: WSD vs decay-to-zero baselines, every length, 5 seeds
    lc0, ll0 = best.get("cosine0_12k"), best.get("linear0_12k")
    md += ["", "## RQ12. WSD vs decay-to-zero baselines (each at its 12k-tuned LR; seeds 0–4)", "",
           f"LRs: cosine→0 {lc0}, linear→0 {ll0}, WSD {V1_LR['wsd']} (v1), cosine→10% {V1_LR['cosine']} (v1).", "",
           "| length | WSD sqrt 20% − cosine→0 | WSD sqrt 20% − linear→0 | WSD linear 20% − linear→0 | linear→0 − cosine→0 |",
           "|---|---|---|---|---|"]
    res["RQ12"] = {}
    for L in LENGTHS:
        ws = R.wsd(L, V1_LR["wsd"], "sqrt", 0.2)
        wl = R.wsd(L, V1_LR["wsd"], "linear", 0.2)
        c0 = R.cosine(L, lc0, 0.0) if lc0 else {}
        l0 = R.linear0(L, ll0) if ll0 else {}
        cells = {}
        for key, x, y in [("sqrt_vs_cos0", ws, c0), ("sqrt_vs_lin0", ws, l0), ("lin_vs_lin0", wl, l0),
                          ("lin0_vs_cos0", l0, c0)]:
            p = paired(x, y)
            cells[key] = dict(p, verdict=verdict_equiv(p)) if p else None
        res["RQ12"][L] = cells
        md.append(f"| {L} | " + " | ".join(
            f"{fmt(c)} {c['verdict']}" if c else "–" for c in cells.values()) + " |")

    # RQ11: cooldown length x batch size
    md += ["", "## RQ11. Does the best cooldown length shrink as the batch grows? (seeds 0–2)", "",
           "Loss of each WSD cooldown minus the same batch's cosine (to 10%), mean over seeds.", "",
           "| batch (tokens) | shape | " + " | ".join(f"{f:.0%}" for f in FRACS) + " | best |",
           "|---|---|" + "---|" * len(FRACS) + "---|"]
    res["RQ11"] = {"by_batch": {}}
    deltas = {}
    for b in BATCHES:
        if b == 32:
            st, steps, lw, lc = dict(BASE), 12000, V1_LR["wsd"], V1_LR["cosine"]
        else:
            st = dict(BASE, **bs_setup(b))
            steps = st.pop("steps")
            lw, lc = best.get(f"wsd_bs{b}"), best.get(f"cosine_bs{b}")
        if not (lw and lc):
            continue
        cos = {s: v for s, v in R.cosine(steps, lc, setting=st).items() if s in (0, 1, 2)}
        res["RQ11"]["by_batch"][b] = {}
        for shape in ("linear", "sqrt"):
            row, means = [], {}
            for f in FRACS:
                w = {s: v for s, v in R.wsd(steps, lw, shape, f, setting=st).items() if s in (0, 1, 2)}
                p = paired(w, cos)
                means[f] = mean(w) if w else float("nan")
                row.append(f"{p['mean']:+.4f}" if p else "–")
            fin = {f: m for f, m in means.items() if math.isfinite(m)}
            fstar = min(fin, key=fin.get) if fin else None
            res["RQ11"]["by_batch"][b][shape] = dict(minus_cosine=dict(zip(map(str, FRACS), row)), best_frac=fstar)
            md.append(f"| {b} ({b * 256 // 1024}k) | {shape} | " + " | ".join(row) +
                      (f" | {fstar:.0%} |" if fstar else " | – |"))
            # Δ(b) = L(40%) − L(20%), paired within batch
            d = paired({s: v for s, v in R.wsd(steps, lw, shape, 0.4, setting=st).items() if s in (0, 1, 2)},
                       {s: v for s, v in R.wsd(steps, lw, shape, 0.2, setting=st).items() if s in (0, 1, 2)})
            if d:
                deltas.setdefault(shape, {})[b] = d
    md.append("\nΔ(b) = loss(40% cooldown) − loss(20% cooldown) at each batch (negative = longer is better):")
    res["RQ11"]["delta_40_20"] = {}
    for shape, dd in deltas.items():
        md.append(f"- {shape}: " + "; ".join(f"{b}: {fmt(p)}" for b, p in sorted(dd.items())))
        res["RQ11"]["delta_40_20"][shape] = {b: p for b, p in dd.items()}
        lo_b, hi_b = min(dd), max(dd)
        if lo_b != hi_b and dd[lo_b]["n"] >= 2 and dd[hi_b]["n"] >= 2:
            m = dd[hi_b]["mean"] - dd[lo_b]["mean"]
            se = math.sqrt(dd[hi_b]["sd"] ** 2 / dd[hi_b]["n"] + dd[lo_b]["sd"] ** 2 / dd[lo_b]["n"])
            df = min(dd[hi_b]["n"], dd[lo_b]["n"]) - 1
            h = A.t975(df) * se
            ms = [dd[b]["mean"] for b in sorted(dd)]
            mono = all(x <= y + 1e-12 for x, y in zip(ms, ms[1:]))
            v = "reproduced" if m - h > 0 else ("contradicted" if m + h < 0 else "inconclusive")
            res["RQ11"]["delta_40_20"][shape + "_contrast"] = dict(mean=m, lo=m - h, hi=m + h, monotone=mono, verdict=v)
            md.append(f"  Δ({hi_b}) − Δ({lo_b}) = {m:+.4f} [{m - h:+.4f}, {m + h:+.4f}]; "
                      f"monotone in batch: {'yes' if mono else 'no'} → {v}")

    # RQ13: weight decay
    md += ["", "## RQ13. Does the WSD-vs-cosine result depend on weight decay? (12k, seeds 0–2)", "",
           "| weight decay | WSD sqrt 20% − cosine (to 10%) | verdict |", "|---|---|---|"]
    res["RQ13"] = {}
    for wd in (0.0, 0.1, 0.3):
        st = dict(BASE, weight_decay=wd)
        p = paired({s: v for s, v in R.wsd(12000, V1_LR["wsd"], "sqrt", 0.2, setting=st).items() if s in (0, 1, 2)},
                   {s: v for s, v in R.cosine(12000, V1_LR["cosine"], setting=st).items() if s in (0, 1, 2)})
        res["RQ13"][wd] = dict(p, verdict=verdict_equiv(p)) if p else None
        md.append(f"| {wd:g} | {fmt(p)} | {verdict_equiv(p)} |")

    # RQ14: GPT-2-small size
    lc, lw = best.get("cosine_gpt2s"), best.get("wsd_gpt2s")
    md += ["", "## RQ14. The core claims at 12 × 768 (~124M parameters; 12k steps, seeds 0–2)", ""]
    res["RQ14"] = {}
    if lc and lw:
        c10 = R.cosine(12000, lc, setting=GPT2S)
        c0 = R.cosine(12000, lc, 0.0, setting=GPT2S)
        wl = R.wsd(12000, lw, "linear", 0.2, setting=GPT2S)
        ws = R.wsd(12000, lw, "sqrt", 0.2, setting=GPT2S)
        rows = [("C2: WSD linear 20% − cosine", paired(wl, c10), verdict_equiv),
                ("C3: sqrt 20% − linear 20%", paired(ws, wl), verdict_less),
                ("side: cosine→0 − cosine→10%", paired(c0, c10), verdict_less),
                ("WSD sqrt 20% − cosine→0", paired(ws, c0), verdict_equiv)]
        md += [f"Best LRs: cosine {lc:g}, WSD {lw:g} (ratio {lw / lc:.2f}).", "",
               "| comparison | difference | verdict |", "|---|---|---|"]
        for name, p, vf in rows:
            res["RQ14"][name] = dict(p, verdict=vf(p)) if p else None
            md.append(f"| {name} | {fmt(p)} | {vf(p)} |")
        res["RQ14"]["lr_ratio"] = lw / lc

    # RQ15: cooldown shapes
    md += ["", "## RQ15. A half-cosine cooldown vs linear and 1−sqrt (12k, seeds 0–4)", "",
           "| cooldown | cos − sqrt | cos − linear | sqrt − linear |", "|---|---|---|---|"]
    res["RQ15"] = {}
    for f in (0.2, 0.4):
        c = R.wsd(12000, V1_LR["wsd"], "cos", f)
        s_ = R.wsd(12000, V1_LR["wsd"], "sqrt", f)
        l_ = R.wsd(12000, V1_LR["wsd"], "linear", f)
        ps = [paired(c, s_), paired(c, l_), paired(s_, l_)]
        res["RQ15"][f] = dict(cos_minus_sqrt=dict(ps[0], verdict=verdict_dir(ps[0])) if ps[0] else None,
                              cos_minus_linear=dict(ps[1], verdict=verdict_dir(ps[1])) if ps[1] else None,
                              sqrt_minus_linear=dict(ps[2], verdict=verdict_dir(ps[2])) if ps[2] else None)
        md.append(f"| {f:.0%} | " + " | ".join(f"{fmt(p)} {verdict_dir(p)}" if p else "–" for p in ps) + " |")

    # RQ16: warmup length
    md += ["", "## RQ16. Does warmup length change the WSD-vs-cosine verdict? (12k, seeds 0–2)", "",
           "| warmup | WSD sqrt 20% − cosine | verdict | cosine − cosine(300) | WSD − WSD(300) |",
           "|---|---|---|---|---|"]
    res["RQ16"] = {}
    c300 = {s: v for s, v in R.cosine(12000, V1_LR["cosine"]).items() if s in (0, 1, 2)}
    w300 = {s: v for s, v in R.wsd(12000, V1_LR["wsd"], "sqrt", 0.2).items() if s in (0, 1, 2)}
    for wu in (100, 300, 1000, 3000):
        st = dict(BASE, warmup=wu)
        c = {s: v for s, v in R.cosine(12000, V1_LR["cosine"], setting=st).items() if s in (0, 1, 2)}
        w = {s: v for s, v in R.wsd(12000, V1_LR["wsd"], "sqrt", 0.2, setting=st).items() if s in (0, 1, 2)}
        p, pc, pw = paired(w, c), paired(c, c300), paired(w, w300)
        res["RQ16"][wu] = dict(wsd_minus_cosine=dict(p, verdict=verdict_equiv(p)) if p else None,
                               cosine_vs_300=pc, wsd_vs_300=pw)
        md.append(f"| {wu} | {fmt(p)} | {verdict_equiv(p)} | {fmt(pc) if wu != 300 else '–'} | "
                  f"{fmt(pw) if wu != 300 else '–'} |")

    # RQ17: 48k steps
    lc0, ll0 = best.get("cosine0_12k"), best.get("linear0_12k")
    L = 48000
    md += ["", "## RQ17. Four times longer: 48k steps (393M tokens; seeds 0–2)", "",
           "| comparison | difference | verdict |", "|---|---|---|"]
    res["RQ17"] = {}
    long = {r["config"]["seed"]: r for r in R.sel(schedule="cosine", steps=L, lr=V1_LR["cosine"], final_ratio=0.1)}
    rows = []
    for mid in (6000, 12000, 24000):
        m = {s: r["big_evals"].get(str(mid)) for s, r in long.items() if r["big_evals"].get(str(mid)) is not None}
        rows.append((f"C1: 48k cosine at {mid // 1000}k − cosine trained to {mid // 1000}k",
                     paired(m, R.cosine(mid, V1_LR["cosine"])), verdict_greater))
    c10 = R.cosine(L, V1_LR["cosine"])
    wl, ws = R.wsd(L, V1_LR["wsd"], "linear", 0.2), R.wsd(L, V1_LR["wsd"], "sqrt", 0.2)
    rows += [("C2: WSD linear 20% − cosine", paired(wl, c10), verdict_equiv),
             ("C3: sqrt 20% − linear 20%", paired(ws, wl), verdict_less)]
    if lc0:
        rows.append(("WSD sqrt 20% − cosine→0", paired(ws, R.cosine(L, lc0, 0.0)), verdict_equiv))
    if ll0:
        rows.append(("WSD sqrt 20% − linear→0", paired(ws, R.linear0(L, ll0)), verdict_equiv))
    for name, p, vf in rows:
        res["RQ17"][name] = dict(p, verdict=vf(p)) if p else None
        md.append(f"| {name} | {fmt(p)} | {vf(p)} |")

    # RQ18: WikiText-103
    lc, lw = best.get("cosine_wt103"), best.get("wsd_wt103")
    md += ["", "## RQ18. A second corpus: WikiText-103 (12k steps, seeds 0–2)", ""]
    res["RQ18"] = {}
    if lc and lw:
        c10, c0, l0 = R.cosine(12000, lc, setting=WT), R.cosine(12000, lc, 0.0, setting=WT), R.linear0(12000, lc, setting=WT)
        wl, ws = R.wsd(12000, lw, "linear", 0.2, setting=WT), R.wsd(12000, lw, "sqrt", 0.2, setting=WT)
        ws4 = R.wsd(12000, lw, "sqrt", 0.4, setting=WT)
        rows = [("C2: WSD linear 20% − cosine", paired(wl, c10), verdict_equiv),
                ("C3: sqrt 20% − linear 20%", paired(ws, wl), verdict_less),
                ("side: cosine→0 − cosine→10%", paired(c0, c10), verdict_less),
                ("WSD sqrt 20% − cosine→0", paired(ws, c0), verdict_equiv),
                ("WSD sqrt 20% − linear→0", paired(ws, l0), verdict_equiv),
                ("cooldown 40% − 20% (1−sqrt)", paired(ws4, ws), verdict_dir)]
        md += [f"Best LRs: cosine {lc:g}, WSD {lw:g} (ratio {lw / lc:.2f}).", "",
               "| comparison | difference | verdict |", "|---|---|---|"]
        for name, p, vf in rows:
            res["RQ18"][name] = dict(p, verdict=vf(p)) if p else None
            md.append(f"| {name} | {fmt(p)} | {vf(p)} |")
        res["RQ18"]["lr_ratio"] = lw / lc

    # RQ19: rewarming a finished cosine run vs WSD's continuation
    md += ["", "## RQ19. Extending a finished 12k run to 24k: re-warmed cosine vs WSD (seeds 0–2)", "",
           "| re-warmup | rewarm − WSD sqrt 20% (24k) | verdict | rewarm − cosine trained for 24k | spike (nats) |",
           "|---|---|---|---|---|"]
    res["RQ19"] = {}
    w24 = R.wsd(24000, V1_LR["wsd"], "sqrt", 0.2)
    c24 = R.cosine(24000, V1_LR["cosine"])
    for rw in (300, 1200):
        rs = R.sel(schedule="rewarm", steps=24000, lr=V1_LR["cosine"], rewarm=rw, base_steps=12000)
        d = {r["config"]["seed"]: final(r) for r in rs if not r.get("diverged")}
        spikes = []
        for r in rs:
            cv = A.curve(r)
            v0 = [x["val_loss"] for x in cv if x["step"] == 12000]
            after = [x["val_loss"] for x in cv if 12000 < x["step"] <= 12000 + rw + 2000]
            if v0 and after:
                spikes.append(max(after) - v0[0])
        p1, p2 = paired(d, w24), paired(d, c24)
        sp = sum(spikes) / len(spikes) if spikes else float("nan")
        res["RQ19"][rw] = dict(minus_wsd=dict(p1, verdict=verdict_greater(p1)) if p1 else None,
                               minus_cosine24k=p2, spike=sp)
        md.append(f"| {rw} | {fmt(p1)} | {verdict_greater(p1)} | {fmt(p2)} | {sp:+.4f} |")

    os.makedirs(os.path.join(HERE, "analysis"), exist_ok=True)
    with open(os.path.join(HERE, "analysis", "claims_v2.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(HERE, "analysis", "claims_v2.json"), "w") as f:
        json.dump(res, f, indent=2, default=str)
    print("\n".join(md))
    print("\nwrote analysis/claims_v2.md and analysis/claims_v2.json")
    if not a.no_figures:
        figures(R, best, tables, res)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def figures(R, best, tables, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig_dir = os.path.join(HERE, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    C = {"cosine": "#2a6fdb", "linear": "#e08a1e", "sqrt": "#1a9e6e", "cos": "#8a5cd1",
         "cosine0": "#0b3a8c", "linear0": "#b5442c"}
    batch_col = {32: "#9ecae1", 64: "#6baed6", 128: "#3182bd", 256: "#08519c"}

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, name + ".png"), dpi=200)
        fig.savefig(os.path.join(fig_dir, name + ".pdf"))
        plt.close(fig)

    # 1. cooldown length x batch (1-sqrt and linear), relative to each batch's cosine
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, shape in zip(axes, ("linear", "sqrt")):
        for b, d in sorted(res["RQ11"]["by_batch"].items()):
            if shape not in d:
                continue
            ys = [float(d[shape]["minus_cosine"][str(f)]) if d[shape]["minus_cosine"][str(f)] != "–"
                  else float("nan") for f in FRACS]
            ax.plot([f * 100 for f in FRACS], ys, "o-", ms=4, color=batch_col[b],
                    label=f"batch {b * 256 // 1024}k tokens")
        ax.axhline(0, color="#888", lw=0.8, ls="--")
        ax.set_title("1−sqrt cooldown" if shape == "sqrt" else "linear cooldown", fontsize=10)
        ax.set_xlabel("cooldown length (% of training)")
    axes[0].set_ylabel("loss − cosine (nats)")
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, "v2_batch_cooldown")

    # 2. LR sweeps per horizon
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0), sharey=False)
    for ax, tag in zip(axes, ("3k", "6k", "12k", "24k")):
        for sched in ("cosine", "wsd"):
            t = {lr: v for lr, v in tables.get(f"{sched}_{tag}", {}).items() if math.isfinite(v)}
            if t:
                ax.plot(sorted(t), [t[k] for k in sorted(t)], "o-", ms=3.5,
                        color=C["cosine"] if sched == "cosine" else C["linear"],
                        label="cosine" if sched == "cosine" else "WSD 20% linear")
        ax.set_xscale("log", base=2)
        ax.set_title(f"{tag} steps", fontsize=10)
        ax.set_xlabel("peak LR")
        ax.minorticks_off()
    axes[0].set_ylabel("final loss (nats)")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "v2_lr_horizon")

    # 3. decay-to-zero comparison across lengths, relative to cosine->0
    lc0, ll0 = best.get("cosine0_12k"), best.get("linear0_12k")
    if lc0 and ll0:
        fig, ax = plt.subplots(figsize=(5.6, 3.8))
        series = [("cosine→10%", "cosine", lambda L: R.cosine(L, V1_LR["cosine"])),
                  ("linear→0", "linear0", lambda L: R.linear0(L, ll0)),
                  ("WSD 20% linear", "linear", lambda L: R.wsd(L, V1_LR["wsd"], "linear", 0.2)),
                  ("WSD 20% 1−sqrt", "sqrt", lambda L: R.wsd(L, V1_LR["wsd"], "sqrt", 0.2))]
        for label, col, fn in series:
            ms, es = [], []
            for L in LENGTHS:
                p = paired(fn(L), R.cosine(L, lc0, 0.0))
                ms.append(p["mean"] if p else float("nan"))
                es.append((p["hi"] - p["mean"]) if p and p["n"] > 1 else 0)
            ax.errorbar(LENGTHS, ms, yerr=es, marker="o", ms=4, capsize=3, color=C[col], label=label)
        ax.axhline(0, color=C["cosine0"], lw=1, ls="--", label="cosine→0 (reference)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(LENGTHS)
        ax.set_xticklabels([f"{L // 1000}k" for L in LENGTHS])
        ax.minorticks_off()
        ax.set_xlabel("training steps")
        ax.set_ylabel("loss − cosine→0 (nats, 95% CI)")
        ax.legend(frameon=False, fontsize=8)
        save(fig, "v2_decay_to_zero")

    # 4. small panels: weight decay, GPT-2-small, shapes
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    wd = [(k, v) for k, v in res["RQ13"].items() if v]
    axes[0].errorbar([str(k) for k, _ in wd], [v["mean"] for _, v in wd],
                     yerr=[v["hi"] - v["mean"] for _, v in wd], fmt="o", color=C["sqrt"], capsize=3)
    axes[0].axhline(0, color="#888", lw=0.8, ls="--")
    axes[0].set_title("WSD 1−sqrt 20% − cosine, by weight decay", fontsize=9)
    axes[0].set_xlabel("weight decay")
    axes[0].set_ylabel("nats (95% CI)")
    g = [(k, v) for k, v in res["RQ14"].items() if isinstance(v, dict) and v]
    axes[1].errorbar(range(len(g)), [v["mean"] for _, v in g], yerr=[v["hi"] - v["mean"] for _, v in g],
                     fmt="o", color=C["cosine"], capsize=3)
    axes[1].set_xticks(range(len(g)))
    axes[1].set_xticklabels([k.split(":")[0] if ":" in k else "WSD−\ncos→0" for k, _ in g], fontsize=8)
    axes[1].axhline(0, color="#888", lw=0.8, ls="--")
    axes[1].set_title("12 × 768 model", fontsize=9)
    sh = []
    for f, d in res["RQ15"].items():
        for k, v in d.items():
            if v:
                sh.append((f"{k.replace('_minus_', '−').replace('linear', 'lin')} {float(f):.0%}", v))
    axes[2].errorbar(range(len(sh)), [v["mean"] for _, v in sh], yerr=[v["hi"] - v["mean"] for _, v in sh],
                     fmt="o", color=C["cos"], capsize=3)
    axes[2].set_xticks(range(len(sh)))
    axes[2].set_xticklabels([k for k, _ in sh], fontsize=7, rotation=35, ha="right")
    axes[2].axhline(0, color="#888", lw=0.8, ls="--")
    axes[2].set_title("cooldown shapes (12k steps)", fontsize=9)
    save(fig, "v2_wd_size_shapes")

    # 5. forest plot: WSD (1-sqrt 20%) minus each baseline, across every setting
    items = []
    def add(label, p):
        if p and p.get("n", 0) >= 2:
            items.append((label, p))
    for L, d in res.get("RQ12", {}).items():
        add(f"TinyStories {int(L) // 1000}k: − cosine→0", d.get("sqrt_vs_cos0"))
        add(f"TinyStories {int(L) // 1000}k: − linear→0", d.get("sqrt_vs_lin0"))
    for k in ("WSD sqrt 20% − cosine→0", "WSD sqrt 20% − linear→0"):
        add(f"TinyStories 48k: − {k.split('− ')[1]}", res.get("RQ17", {}).get(k))
    for k in ("WSD sqrt 20% − cosine→0", "WSD sqrt 20% − linear→0"):
        add(f"WikiText-103 12k: − {k.split('− ')[1]}", res.get("RQ18", {}).get(k))
    add("124M model 12k: − cosine→0", res.get("RQ14", {}).get("WSD sqrt 20% − cosine→0"))
    for wd, d in res.get("RQ13", {}).items():
        add(f"weight decay {wd}: − cosine→10%", d)
    for wu, d in res.get("RQ16", {}).items():
        add(f"warmup {wu}: − cosine→10%", d.get("wsd_minus_cosine"))
    if items:
        fig, ax = plt.subplots(figsize=(6.2, 0.28 * len(items) + 1.2))
        y = list(range(len(items)))[::-1]
        ax.errorbar([p["mean"] for _, p in items], y,
                    xerr=[[p["mean"] - p["lo"] for _, p in items], [p["hi"] - p["mean"] for _, p in items]],
                    fmt="o", ms=3.5, color=C["sqrt"], capsize=2.5)
        ax.axvline(0, color="#888", lw=0.8)
        ax.axvspan(-MARGIN, MARGIN, color="#eeeeee", zorder=0)
        ax.set_yticks(y)
        ax.set_yticklabels([lab for lab, _ in items], fontsize=7.5)
        ax.set_xlabel("WSD (1−sqrt, 20%) − baseline (nats, 95% CI)")
        save(fig, "v2_forest")

    # 6. re-warming vs WSD continuation, seed 0
    curves = []
    for rw in (300, 1200):
        rs = [r for r in R.sel(schedule="rewarm", steps=24000, lr=V1_LR["cosine"], rewarm=rw, base_steps=12000)
              if r["config"]["seed"] == 0]
        if rs:
            curves.append((f"cosine 12k, re-warmed ({rw} steps) to 24k", rs[0], None))
    wb = [r for r in R.sel(None, True, schedule="wsd", steps=24000, lr=V1_LR["wsd"],
                           cooldown_shape="sqrt", cooldown_frac=0.2) if r["config"]["seed"] == 0]
    tr = [r for r in R.sel(schedule="constant", steps=19200, lr=V1_LR["wsd"]) if r["config"]["seed"] == 0]
    c24 = [r for r in R.sel(schedule="cosine", steps=24000, lr=V1_LR["cosine"], final_ratio=0.1)
           if r["config"]["seed"] == 0]
    if curves:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for (label, r, _), col in zip(curves, (C["linear0"], C["cos"])):
            cv = A.curve(r)
            ax.plot([x["step"] for x in cv], [x["val_loss"] for x in cv], color=col, lw=1.1, label=label)
        if tr and wb:
            cv = [x for x in A.curve(tr[0]) if x["step"] <= 19200] + A.curve(wb[0])
            ax.plot([x["step"] for x in cv], [x["val_loss"] for x in cv], color=C["sqrt"], lw=1.1,
                    label="WSD trunk + 1−sqrt cooldown at 24k")
        if c24:
            cv = A.curve(c24[0])
            ax.plot([x["step"] for x in cv], [x["val_loss"] for x in cv], color=C["cosine"], lw=1.0,
                    ls="--", label="cosine trained for 24k")
        ax.set_xlim(10000, 24000)
        ys = [l.get_ydata() for l in ax.get_lines()]
        xs = [l.get_xdata() for l in ax.get_lines()]
        vals = [y for x_, y_ in zip(xs, ys) for x, y in zip(x_, y_) if x >= 10000]
        if vals:
            ax.set_ylim(min(vals) - 0.02, max(vals) + 0.03)
        ax.set_xlabel("step")
        ax.set_ylabel("validation loss (nats)")
        ax.legend(frameon=False, fontsize=7.5)
        save(fig, "v2_rewarm")
    print(f"wrote v2 figures to {fig_dir}/")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["pilot", "pick_lr", "report"])
    p.add_argument("--out_dir", default="")
    p.add_argument("--no_figures", action="store_true")
    a = p.parse_args()
    {"pilot": cmd_pilot, "pick_lr": cmd_pick_lr, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
