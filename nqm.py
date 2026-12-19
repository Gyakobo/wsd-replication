"""
Noisy quadratic model (Zhang et al., NeurIPS 2019) of WSD cooldowns (v3, RQ23). CPU only.

    python nqm.py          # analysis/nqm.json, figures/v3_nqm.{png,pdf}; under a minute

Loss L = 1/2 sum_i h_i theta_i^2 with curvatures h_i = 1/i (i = 1..d). A minibatch of B
examples gives gradient h_i theta_i + noise of variance sigma2 h_i / B. We track the exact
expected second moments s_i = E[theta_i^2], so there is no sampling noise:

    SGD:         s <- (1 - lr h)^2 s + lr^2 sigma2 h / B,           lr = eta f(t)
    Adam-like:   the same with a per-coordinate lr = eta f(t) / sqrt(E[g_i^2]),
                 E[g_i^2] = h_i^2 s_i + sigma2 h_i / B              (RMSprop with exact v)

for a WSD schedule f(t) with a 1-sqrt cooldown, at a fixed budget of N examples
(T = N / B steps). For each (optimizer, B, eta) we find the cooldown fraction c* with the
lowest final loss, and the learning rate eta_half at which c* first reaches 0.5. If c*
depends on eta / B^k only, log eta_half grows with slope k in log B: theory for SGD in its
SDE regime gives k = 1 (linear scaling), and for Adam k = 1/2 (square-root scaling, Malladi
et al. 2022).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D, SIGMA2, N = 300, 0.01, 2 ** 16
H = 1.0 / np.arange(1, D + 1)
FRACS = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
BATCHES = [8, 16, 32, 64, 128, 256, 512]
ETAS = {"sgd": 2.0 ** np.arange(-8, 1.01, 0.5), "adam": 2.0 ** np.arange(-14, -4.99, 0.5)}


def final_loss(B, eta, frac, opt, sigma2=SIGMA2, n=N):
    T = n // B
    n_cool = int(round(frac * T))
    s = np.ones(D)
    noise = sigma2 * H / B
    for t in range(T):
        k = t - (T - n_cool)
        f = 1.0 if k < 0 else 1.0 - np.sqrt(k / n_cool)
        lr = eta * f if opt == "sgd" else eta * f / np.sqrt(H * H * s + noise)
        s = (1 - lr * H) ** 2 * s + lr * lr * noise
        if t % 64 == 0 and not (np.all(np.isfinite(s)) and s.max() < 1e6):
            return float("inf")
    return float(0.5 * np.sum(H * s))


def best_frac(B, eta, opt):
    L = np.array([final_loss(B, eta, f, opt) for f in FRACS])
    if not np.isfinite(L).any():
        return None, float("inf")
    return float(FRACS[int(np.argmin(L))]), float(L.min())


def eta_half(etas, cs):
    """First eta (log-interpolated) at which c* reaches 0.5, or None."""
    for i in range(1, len(etas)):
        a, b = cs[i - 1], cs[i]
        if a is not None and b is not None and a < 0.5 <= b:
            w = (0.5 - a) / (b - a)
            return float(np.exp(np.log(etas[i - 1]) + w * (np.log(etas[i]) - np.log(etas[i - 1]))))
    return None


def run():
    res = {"settings": dict(d=D, sigma2=SIGMA2, N=N, fracs=FRACS.tolist()), "opt": {}}
    for opt, etas in ETAS.items():
        rows = {}
        for B in BATCHES:
            out = [best_frac(B, e, opt) for e in etas]
            cs = [c for c, _ in out]
            L = [l for _, l in out]
            i = int(np.argmin(L))
            rows[B] = dict(etas=etas.tolist(), cstar=cs, loss=L, eta_best=float(etas[i]),
                           cstar_at_best=cs[i], eta_half=eta_half(etas, cs))
            print(f"{opt:4s} B={B:4d} best eta {etas[i]:.2e} c* there {cs[i]} | eta_half {rows[B]['eta_half']}")
        pts = [(np.log(B), np.log(r["eta_half"])) for B, r in rows.items() if r["eta_half"]]
        slope = float(np.polyfit(*zip(*pts), 1)[0]) if len(pts) >= 3 else None
        res["opt"][opt] = dict(rows={str(k): v for k, v in rows.items()}, slope_log_eta_half=slope)
        print(f"{opt}: slope of log eta_half vs log B = {slope}")
    os.makedirs(os.path.join(HERE, "analysis"), exist_ok=True)
    with open(os.path.join(HERE, "analysis", "nqm.json"), "w") as f:
        json.dump(res, f, indent=1)
    figure(res)
    return res


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4))
    cmap = plt.get_cmap("viridis")
    for col, opt in enumerate(("sgd", "adam")):
        rows = res["opt"][opt]["rows"]
        k = round(res["opt"][opt]["slope_log_eta_half"], 2)
        xl = rf"$\eta / B^{{{k:g}}}$ (exponent fitted)"
        for i, (B, r) in enumerate(rows.items()):
            e = np.array(r["etas"])
            c = np.array([np.nan if v is None else v for v in r["cstar"]])
            color = cmap(i / max(1, len(rows) - 1))
            ax[0, col].plot(e, c, "o-", ms=2.5, lw=1, color=color, label=f"B={B}")
            ax[1, col].plot(e / int(B) ** k, c, "o-", ms=2.5, lw=1, color=color)
        name = "SGD" if opt == "sgd" else "Adam-like"
        ax[0, col].set(xscale="log", xlabel=r"peak LR $\eta$", ylabel="best cooldown fraction",
                       title=f"{name} (noisy quadratic model)")
        ax[1, col].set(xscale="log", xlabel=xl, ylabel="best cooldown fraction")
    ax[0, 0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, "figures", f"v3_nqm.{ext}"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    run()
