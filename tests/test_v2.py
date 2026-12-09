"""Tests for the v2 extension: new schedules, run names, sweep plumbing and analysis."""
import glob
import json
import math
import os
import random
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze  # noqa: E402
import analyze_v2  # noqa: E402
import sweep  # noqa: E402
from conftest import tiny_cfg  # noqa: E402
from schedules import ScheduleSpec, cooldown_start, factor  # noqa: E402
from train import TrainConfig, run  # noqa: E402

V2_FILES = sorted(glob.glob(os.path.join(ROOT, "configs", "v2_*.yaml")))
GRID = [6e-4, 1.2e-3, 2.4e-3, 4.8e-3]
FAKE_BEST = {"cosine0_12k": 2.4e-3, "linear0_12k": 4.8e-3, "cosine_gpt2s": 6e-4, "wsd_gpt2s": 3e-4,
             **{f"cosine_bs{b}": 4.8e-3 for b in (64, 128, 256)},
             **{f"wsd_bs{b}": 2.4e-3 for b in (64, 128, 256)}}


# --------------------------------------------------------------------------- schedules
def test_linear_schedule():
    s = ScheduleSpec("linear", 1000, 100, final_ratio=0.0)
    assert factor(100, s) == pytest.approx(1.0)
    assert factor(550, s) == pytest.approx(0.5)
    assert factor(1000, s) == pytest.approx(0.0)
    s10 = ScheduleSpec("linear", 1000, 100, final_ratio=0.1)
    assert factor(1000, s10) == pytest.approx(0.1)


def test_cos_cooldown():
    w = ScheduleSpec("wsd", 1000, 100, cooldown_frac=0.2, cooldown_shape="cos")
    c = ScheduleSpec("constant", 1000, 100)
    for t in range(0, 800):
        assert factor(t, w) == factor(t, c)
    assert factor(800, w) == 1.0
    assert factor(900, w) == pytest.approx(0.5)
    vals = [factor(t, w) for t in range(800, 1000)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))
    # half-cosine sits between 1-sqrt (lowest) and linear early in the cooldown... no: above linear
    lin = ScheduleSpec("wsd", 1000, 100, cooldown_frac=0.2, cooldown_shape="linear")
    assert factor(820, w) > factor(820, lin)


# --------------------------------------------------------------------------- names
def test_v1_names_unchanged():
    assert TrainConfig(schedule="cosine", steps=12000, lr=0.0024, seed=3).run_name() == \
        "cosine_lr0.0024_steps12000_s3"
    assert TrainConfig(schedule="constant", steps=19200, lr=0.0012).run_name() == \
        "constant_lr0.0012_steps19200_s0"


def test_new_tags():
    n = TrainConfig(schedule="linear", final_ratio=0.0, steps=1500, lr=0.0048, batch_size=256,
                    warmup=38, weight_decay=0.0, seed=1).run_name()
    assert n == "linear_to0_lr0.0048_steps1500_bs256_wu38_wd0_s1"


def all_v2_runs():
    runs = []
    for f in V2_FILES:
        if "pilot" in f:
            continue
        runs += [(os.path.basename(f), r) for r in sweep.expand(f, FAKE_BEST)]
    return runs


def test_v2_names_consistent():
    """A name may repeat across stages (e.g. a stage-A trunk reused in stage B), but then the
    two entries must be the same run, or the second would be skipped with the wrong settings."""
    seen = {}
    for fname, r in all_v2_runs():
        n = TrainConfig(**r).run_name()
        if n in seen:
            assert seen[n][1] == r, (n, seen[n][0], fname)
        else:
            seen[n] = (fname, r)


def test_every_branch_has_its_checkpoint():
    """Each AUTO trunk exists (listed earlier in the stages, or a finished v1 trunk) and saves
    the step the branch resumes from."""
    saves = {}
    v1 = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(ROOT, "results", "*.json"))}
    for fname, r in all_v2_runs():
        cfg = TrainConfig(**r)
        if r["schedule"] == "constant":
            saves.setdefault(cfg.run_name(), set()).update(int(x) for x in str(r.get("save_at", "")).split(",") if x)
        if r.get("trunk"):
            start = cooldown_start(cfg.spec())
            if r["trunk"] in saves:
                assert start in saves[r["trunk"]], (fname, r)
            else:
                assert r["trunk"] in v1, (fname, r)     # v1 trunk: sweep re-trains if needed


def test_cost_estimate():
    hours = sum(sweep.steps_trained(r) * sweep.sec_per_step(r) for _, r in all_v2_runs()) / 3600
    assert 60 < hours < 110


# --------------------------------------------------------------------------- sweep: retrunk
def test_retrunk_when_checkpoint_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "results"
    out.mkdir()
    trunk = dict(schedule="constant", steps=19200, lr=0.0012, seed=0)
    (out / (TrainConfig(**trunk).run_name() + ".json")).write_text("{}")
    branches = [dict(schedule="wsd", cooldown_shape=s, cooldown_frac=f, steps=12000, lr=0.0012, seed=0,
                     trunk=TrainConfig(**trunk).run_name()) for s in ("cos", "linear") for f in (0.2, 0.8)]
    re = sweep.retrunk_runs([dict(b, out_dir=str(out)) for b in branches])
    assert len(re) == 1
    r = re[0]
    assert r["name"] == "constant_lr0.0012_steps19200_s0"
    assert r["steps"] == 9600 and r["save_at"] == "2400,9600" and r["schedule"] == "constant"
    assert r["out_dir"] == sweep.RETRUNK_DIR and r["force"] is True
    # once the checkpoints exist, nothing to re-train
    for st in (2400, 9600):
        p = tmp_path / "checkpoints" / r["name"] / f"step{st}.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
    assert sweep.retrunk_runs([dict(b, out_dir=str(out)) for b in branches]) == []


def test_trunk_auto_resolves():
    r = sweep.resolve(dict(schedule="wsd", cooldown_shape="sqrt", cooldown_frac=0.2, steps=6000, lr=0.0024,
                           batch_size=64, warmup=150, seed=2, trunk="AUTO", trunk_steps=5400), {})
    assert r["trunk"] == "constant_lr0.0024_steps5400_bs64_wu150_s2"
    assert "trunk_steps" not in r


# --------------------------------------------------------------------------- branching with new settings
def test_branch_equals_scratch_new_settings(tmp_path, tiny_data):
    kw = dict(schedule="wsd", cooldown_frac=0.25, cooldown_shape="cos", weight_decay=0.0, warmup=9)
    _, scratch = run(tiny_cfg(tmp_path, tiny_data, **kw), verbose=False)
    tcfg = tiny_cfg(tmp_path, tiny_data, schedule="constant", steps=30, save_at="30",
                    weight_decay=0.0, warmup=9)
    _, trunk = run(tcfg, verbose=False)
    _, br = run(tiny_cfg(tmp_path, tiny_data, trunk=trunk["name"], **kw), verbose=False)
    assert br["final_val_loss_big"] == scratch["final_val_loss_big"]
    with pytest.raises(ValueError, match="weight_decay"):
        run(tiny_cfg(tmp_path, tiny_data, trunk=trunk["name"], **dict(kw, weight_decay=0.3)), verbose=False)


# --------------------------------------------------------------------------- analysis on fake data
def fake_loss(c, rng):
    """Made-up effects: LR optimum falls with horizon; larger batch -> shorter best cooldown."""
    L, lr, b = c["steps"], c["lr"], c["batch_size"]
    tokens = L * b * 256
    base = 1.2 + 4.0 / (tokens / 32e6) ** 0.5 + 0.3 * (c["n_layer"] == 12) * -1
    horizon = tokens / 98e6
    best = (0.0024 if c["schedule"] in ("cosine", "linear") else 0.0012) * (b / 32) ** 0.5 / horizon ** 0.15
    base += 0.05 * math.log2(lr / best) ** 2
    if c["schedule"] == "wsd":
        f = c["cooldown_frac"]
        fstar = 0.6 if b <= 32 else (0.4 if b <= 64 else 0.2)
        base += -0.02 + 0.03 * (f - fstar) ** 2 - 0.004 * (c["cooldown_shape"] == "sqrt")
    if c["final_ratio"] == 0.0:
        base -= 0.015
    return base + 0.002 * c["seed"] + rng.gauss(0, 0.0005)


def write_fake(out_dir, r):
    cfg = TrainConfig(**r)
    c = cfg.__dict__.copy()
    rng = random.Random(hash(cfg.run_name()) % 100000)
    loss = fake_loss(c, rng)
    start = cooldown_start(cfg.spec()) if c["trunk"] else 0
    s = dict(config=c, name=cfg.run_name(), start_step=start, final_val_loss=loss, final_val_loss_big=loss,
             big_evals={str(c["steps"]): loss}, diverged=False, steps_done=c["steps"],
             steps_trained=c["steps"] - start, tokens=0, minutes=1.0, peak_mem_gb=None)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, cfg.run_name() + ".json"), "w") as f:
        json.dump(s, f)
    with open(os.path.join(out_dir, cfg.run_name() + ".csv"), "w") as f:
        f.write("step,tokens,train_loss,val_loss,val_loss_big,lr,elapsed_s\n")
        f.write(f"{c['steps']},0,,{loss},{loss},,0\n")


def test_v2_pipeline(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    monkeypatch.setattr(analyze_v2, "HERE", str(tmp_path))
    monkeypatch.setattr(analyze_v2, "BEST_LR_FILE", str(tmp_path / "configs" / "best_lr.yaml"))
    monkeypatch.setattr(sweep, "BEST_LR_FILE", str(tmp_path / "configs" / "best_lr.yaml"))
    out = str(tmp_path / "results")
    # v1's runs that v2 reads
    for f in ("1_lr_sweep.yaml", "2_main.yaml", "3_extra_seeds.yaml"):
        for r in sweep.expand(os.path.join(ROOT, "configs", f), {"cosine": 0.0024, "wsd": 0.0012}):
            write_fake(out, r)
    (tmp_path / "configs" / "best_lr.yaml").write_text("cosine: 0.0024\nwsd: 0.0012\n")
    stage_a = [f for f in V2_FILES if "v2_1" in f]
    for f in stage_a:
        for r in sweep.expand(f, {}):
            write_fake(out, r)
    analyze_v2.cmd_pick_lr(types.SimpleNamespace(out_dir=out))
    best = sweep.load_best_lr()
    assert best["cosine"] == 0.0024 and "cosine_bs256" in best and "linear0_12k" in best
    for f in V2_FILES:
        if "pilot" in f or "v2_1" in f:
            continue
        for r in sweep.expand(f, best):
            write_fake(out, r)
    analyze_v2.cmd_report(types.SimpleNamespace(out_dir=out, no_figures=False))
    res = json.load(open(tmp_path / "analysis" / "claims_v2.json"))
    assert res["RQ9"]["cosine"]["verdict"] in ("reproduced", "inconclusive (same grid point)")
    fs = {int(b): d["sqrt"]["best_frac"] for b, d in res["RQ11"]["by_batch"].items()}
    assert fs[32] >= fs[256]
    assert res["RQ11"]["delta_40_20"]["sqrt_contrast"]["verdict"] == "reproduced"
    assert res["RQ14"]["lr_ratio"] > 0
    for name in ("v2_batch_cooldown", "v2_lr_horizon", "v2_decay_to_zero", "v2_wd_size_shapes"):
        assert (tmp_path / "figures" / f"{name}.pdf").exists()
    # v1 analysis still sees only v1's setting
    v1 = analyze.load(out)
    assert all(r["config"]["batch_size"] == 32 and r["config"]["n_layer"] == 6 and
               r["config"]["weight_decay"] == 0.1 for r in v1)
