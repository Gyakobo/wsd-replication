"""Tests for the v3 extension: noise estimator, arms and configs, theory model, analysis."""
import glob
import json
import math
import os
import sys
import types

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_v3  # noqa: E402
import noise  # noqa: E402
import nqm  # noqa: E402
import sweep  # noqa: E402
import v3  # noqa: E402
from conftest import tiny_cfg  # noqa: E402
from schedules import branch_start  # noqa: E402
from train import TrainConfig, ckpt_path, load_data, run  # noqa: E402

V3_FILES = sorted(glob.glob(os.path.join(ROOT, "configs", "v3_*.yaml")))


# --------------------------------------------------------------------------- noise estimator
def test_estimator_unbiased():
    """Per-example gradients G + xi, xi ~ N(0, sigma^2 I): tr S = d sigma^2, |G|^2 known."""
    rng = np.random.default_rng(0)
    d, sigma, b, m = 200, 0.5, 8, 64
    G = rng.normal(size=d) * 0.1
    g2s, ss = [], []
    for _ in range(400):
        micro = G + rng.normal(size=(m, d)) * sigma / math.sqrt(b)   # mean of b examples
        g2, s = noise.estimate(float(np.mean(np.sum(micro ** 2, 1))), float(np.sum(micro.mean(0) ** 2)), b, b * m)
        g2s.append(g2)
        ss.append(s)
    assert np.mean(ss) == pytest.approx(d * sigma ** 2, rel=0.03)
    assert np.mean(g2s) == pytest.approx(float(G @ G), rel=0.1)


def test_measure_on_tiny_checkpoint(tmp_path, tiny_data):
    cfg = tiny_cfg(tmp_path, tiny_data, schedule="constant", steps=20, save_at="20")
    run(cfg, verbose=False)
    model, opt, ck = noise.load_ckpt(cfg, ckpt_path(cfg, cfg.run_name(), 20))
    train, _ = load_data(cfg)
    m = noise.measure(model, opt, train, cfg, b_small=2, n_micro=8, repeats=2)
    for k in ("raw", "adam"):
        assert math.isfinite(m[k]["S"]) and m[k]["S"] > 0
        assert math.isfinite(m[k]["G2"])
    assert math.isfinite(m["loss"])
    # the preconditioner covers every parameter once
    params = [p for p in model.parameters() if p.requires_grad]
    assert noise.preconditioner(opt, params).numel() == sum(p.numel() for p in params)
    # measurement leaves the weights alone and is reproducible
    m2 = noise.measure(model, opt, train, cfg, b_small=2, n_micro=8, repeats=2)
    assert m2["raw"]["S"] == pytest.approx(m["raw"]["S"], rel=1e-5)


# --------------------------------------------------------------------------- arms and configs
def test_arms():
    assert len(v3.TRAIN) == 4 and len(v3.HELDOUT) == 4
    for a in v3.ARMS:
        assert a.steps * a.batch_size * 256 == v3.TOKENS
        assert max(a.noise_steps()) <= a.trunk_steps
    # training arms are v2's trunks: names unchanged
    assert v3.TRAIN[0].trunk_name(0) == "constant_lr0.0012_steps19200_s0"
    assert v3.TRAIN[3].trunk_name(1) == "constant_lr0.0024_steps1350_bs256_wu38_s1"
    # held-out arms tell the rules apart: some arm separates each pair of rules
    lin = {a.key: a.lr / a.batch_size for a in v3.ARMS}
    sq = {a.key: a.lr / math.sqrt(a.batch_size) for a in v3.ARMS}
    assert lin["b128_lr4.8"] == pytest.approx(lin["b32"])          # lin: like b32
    assert sq["b128_lr4.8"] > max(sq[a.key] for a in v3.TRAIN)     # sqrt: beyond every training arm


def all_v3_runs():
    for f in V3_FILES:
        for r in sweep.expand(f, {}):
            yield os.path.basename(f), r


def test_v3_branches_have_checkpoints():
    saves = {}
    for fname, r in all_v3_runs():
        if r["schedule"] == "constant":
            saves.setdefault(TrainConfig(**r).run_name(), set()).update(
                int(x) for x in str(r.get("save_at", "")).split(",") if x)
    for fname, r in all_v3_runs():
        if r.get("trunk"):
            start = branch_start(TrainConfig(**r).spec())
            if r["trunk"] in saves:
                assert start in saves[r["trunk"]], (fname, r)
            # otherwise a v2 trunk: sweep.py / noise.py re-train missing checkpoints


def test_v3_trunk_names_match_arms():
    names = {TrainConfig(**r).run_name() for _, r in all_v3_runs() if r["schedule"] == "constant"}
    for a in v3.HELDOUT:
        for s in v3.SEEDS:
            assert a.trunk_name(s) in names
    for _, r in all_v3_runs():
        if r.get("trunk"):
            arm = next(a for a in v3.ARMS if a.batch_size == r["batch_size"] and a.lr == r["lr"])
            assert r["trunk"] == arm.trunk_name(r["seed"])


def test_noise_retrain_plan(tmp_path):
    jobs = noise.todo(v3.ARMS[:1], [0], str(tmp_path / "ck"), str(tmp_path / "out"))
    (arm, s, name, steps, missing), = jobs
    assert steps == missing == arm.noise_steps()


# --------------------------------------------------------------------------- theory
def test_nqm_small():
    """Noisier training (smaller batch at the same LR) never wants a shorter cooldown."""
    c_small, _ = nqm.best_frac(8, 0.7, "sgd")
    c_big, _ = nqm.best_frac(64, 0.7, "sgd")
    assert c_small >= c_big
    assert nqm.eta_half([1, 2, 4], [0.1, 0.3, 0.7]) == pytest.approx(2 * 2 ** 0.5, rel=1e-6)


# --------------------------------------------------------------------------- analysis
def test_cstar_vertex():
    fr = [0.1, 0.2, 0.3, 0.4, 0.6, 0.8]
    means = [(math.log(f) - math.log(0.33)) ** 2 for f in fr]
    c, edge = analyze_v3.cstar_from_means(fr, means)
    assert c == pytest.approx(0.33, rel=1e-6) and not edge
    c, edge = analyze_v3.cstar_from_means(fr, list(range(6)))
    assert c == 0.1 and edge


def fake_cstar(arm):
    return min(0.8, 0.3 * (arm.lr / arm.batch_size / (1.2e-3 / 32)) ** 0.35)


def write_fake_branch(out, arm, seed, frac):
    r = dict(arm.branch_run(seed, frac), trunk=arm.trunk_name(seed))
    r.pop("trunk_steps")
    cfg = TrainConfig(**r)
    loss = 2.0 + 0.05 * (math.log(frac) - math.log(fake_cstar(arm))) ** 2 + 0.001 * seed
    start = branch_start(cfg.spec())
    s = dict(config=cfg.__dict__.copy(), name=cfg.run_name(), start_step=start, final_val_loss=loss,
             final_val_loss_big=loss, diverged=False, steps_done=cfg.steps)
    with open(os.path.join(out, cfg.run_name() + ".json"), "w") as f:
        json.dump(s, f)
    with open(os.path.join(out, cfg.run_name() + ".csv"), "w") as f:
        f.write("step,tokens,train_loss,val_loss,val_loss_big,lr,elapsed_s\n")
        f.write(f"{start},0,,{loss + 10 * arm.lr / arm.batch_size},,,0\n{cfg.steps},0,,{loss},{loss},,0\n")


def write_fake_noise(nd, arm, seed):
    for st in arm.noise_steps():
        bn = 20 + 40 * st / arm.steps
        m = dict(arm=arm.key, seed=seed, step=st, steps=arm.steps, heldout=arm.heldout,
                 raw=dict(B_noise=bn, S=bn, G2=1.0), adam=dict(B_noise=bn, S=1e3 * bn, G2=1.0))
        with open(os.path.join(nd, f"{arm.trunk_name(seed)}_step{st}.json"), "w") as f:
            json.dump(m, f)


def test_v3_pipeline(tmp_path, monkeypatch):
    out, nd = tmp_path / "results", tmp_path / "noise"
    out.mkdir()
    nd.mkdir()
    monkeypatch.setattr(analyze_v3, "HERE", str(tmp_path))
    monkeypatch.setattr(analyze_v3, "PRED_FILE", str(tmp_path / "analysis" / "v3_predictions.json"))
    ns = types.SimpleNamespace(out_dir=str(out), noise_dir=str(nd), force=False, no_figures=False)
    for arm in v3.ARMS:
        for s in v3.SEEDS:
            write_fake_noise(str(nd), arm, s)
    for arm in v3.TRAIN:
        for s in v3.SEEDS:
            for f in v3.FRACS:
                write_fake_branch(str(out), arm, s, f)
    analyze_v3.cmd_predict(ns)
    pred = json.load(open(tmp_path / "analysis" / "v3_predictions.json"))
    assert pred["fits"]["lin"]["b"] == pytest.approx(0.35, abs=0.05)
    with pytest.raises(SystemExit):
        analyze_v3.cmd_predict(ns)              # predictions are made once
    for arm in v3.HELDOUT:
        for s in v3.SEEDS:
            for f in v3.FRACS:
                write_fake_branch(str(out), arm, s, f)
    analyze_v3.cmd_report(ns)
    res = json.load(open(tmp_path / "analysis" / "claims_v3.json"))
    assert res["predictions_precommitted"] is True
    assert res["rq"]["RQ22"]["winner"] in ("lin", "meas")       # meas is proportional to lin here
    assert res["scores"]["lin"]["mae_log"] < res["scores"]["batch"]["mae_log"]
    assert res["rq"]["exponent"]["k"] == pytest.approx(1.0, abs=0.15)
    assert res["rq"]["RQ20"]["verdict"] == "grows in every arm"
    for name in ("v3_noise", "v3_cstar", "v3_curves"):
        assert (tmp_path / "figures" / f"{name}.pdf").exists()
