"""End-to-end check of sweep expansion + analysis on fake results (no training)."""
import json
import os
import random
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import analyze  # noqa: E402
import sweep  # noqa: E402
from train import TrainConfig  # noqa: E402


def fake_loss(c, rng):
    """A made-up loss surface with the effects the paper reports, plus seed noise."""
    L, lr = c["steps"], c["lr"]
    base = 1.2 + 4.0 / (L / 1000) ** 0.5
    best = 0.0024 if c["schedule"] == "cosine" else 0.0012
    base += 0.05 * (abs(__import__("math").log2(lr / best))) ** 2
    if c["schedule"] == "wsd":
        base -= 0.005 * (c["cooldown_shape"] == "sqrt") * (L / 3000) ** 0.5
        base += 0.03 * (c["cooldown_frac"] == 0.05) - 0.005 * (c["cooldown_frac"] >= 0.1)
    if c["schedule"] == "cosine" and c["final_ratio"] == 0.0:
        base -= 0.01
    return base + 0.01 * c["seed"] + rng.gauss(0, 0.001)


def write_fake(out_dir, run):
    cfg = TrainConfig(**{k: v for k, v in run.items()})
    c = cfg.__dict__.copy()
    rng = random.Random(hash(cfg.run_name()) % 10_000)
    loss = fake_loss(c, rng)
    big = {}
    for s in [int(x) for x in str(c.get("big_eval_at", "")).split(",") if x]:
        big[str(s)] = fake_loss({**c, "steps": s}, rng) + 0.05   # mid-run: worse than a matched run
    big[str(c["steps"])] = loss
    start = 0
    if c["trunk"]:
        from schedules import cooldown_start
        start = cooldown_start(cfg.spec())
    summary = dict(config=c, name=cfg.run_name(), start_step=start, final_val_loss=loss + 0.002,
                   final_val_loss_big=loss, big_evals=big, diverged=False, steps_done=c["steps"],
                   steps_trained=c["steps"] - start, tokens=0, minutes=1.0, peak_mem_gb=None)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, cfg.run_name() + ".json"), "w") as f:
        json.dump(summary, f)
    with open(os.path.join(out_dir, cfg.run_name() + ".csv"), "w") as f:
        f.write("step,tokens,train_loss,val_loss,val_loss_big,lr,elapsed_s\n")
        for st in range(start, c["steps"] + 1, max(1, (c["steps"] - start) // 10)):
            f.write(f"{st},0,,{loss + 1.0 / (1 + st / 1000)},,,0\n")


def test_full_pipeline(tmp_path, monkeypatch):
    # redirect the repo-relative paths (configs/best_lr.yaml, analysis/, figures/) to tmp
    (tmp_path / "configs").mkdir()
    monkeypatch.setattr(analyze, "HERE", str(tmp_path))
    monkeypatch.setattr(sweep, "BEST_LR_FILE", str(tmp_path / "configs" / "best_lr.yaml"))
    out = str(tmp_path / "results")

    for r in sweep.expand(os.path.join(ROOT, "configs", "1_lr_sweep.yaml"), {}):
        write_fake(out, r)
    analyze.cmd_pick_lr(types.SimpleNamespace(out_dir=out))
    best = sweep.load_best_lr()
    assert best == {"cosine": 0.0024, "wsd": 0.0012}

    main_runs = sweep.expand(os.path.join(ROOT, "configs", "2_main.yaml"), best)
    assert len(main_runs) == 3 * (5 + 1 + 8 + 8) + 1
    names = [TrainConfig(**r).run_name() for r in main_runs]
    assert len(set(names)) == len(names), "two runs in the main sweep would share a name"
    # every branch's trunk appears earlier in the file, with the checkpoint it needs
    from schedules import cooldown_start
    seen = {}
    for r, n in zip(main_runs, names):
        if r.get("trunk"):
            assert r["trunk"] in seen
            assert str(cooldown_start(TrainConfig(**r).spec())) in seen[r["trunk"]].split(",")
        if r["schedule"] == "constant":
            seen[n] = r["save_at"]
        write_fake(out, r)
    hours = sum(sweep.steps_trained(r) for r in main_runs) * sweep.SEC_PER_STEP / 3600
    assert 8 < hours < 14

    analyze.cmd_report(types.SimpleNamespace(out_dir=out, no_figures=False))
    res = json.load(open(tmp_path / "analysis" / "claims.json"))
    assert res["C1"]["3000"]["verdict"] == "reproduced"
    assert res["C3"]["24000"]["verdict"] == "reproduced"
    assert res["C4"]["verdicts"]["sqrt"]["five_pct_nearly_matches"] in ("worse", "inconclusive")
    assert res["cosine_to_zero"]["verdict"] == "reproduced"
    assert abs(res["C6"]["fraction"] - 28200 / 45000) < 1e-9
    for f in ["loss_vs_length", "cooldown_length", "lr_sweep", "curves_12k"]:
        assert (tmp_path / "figures" / f"{f}.png").exists()


def test_pilot_config_expands():
    runs = sweep.expand(os.path.join(ROOT, "configs", "0_pilot.yaml"), {})
    names = [TrainConfig(**r).run_name() for r in runs]
    assert runs[2]["trunk"] == names[1]


def test_extra_seeds_config_expands():
    runs = sweep.expand(os.path.join(ROOT, "configs", "3_extra_seeds.yaml"), {"cosine": 1e-3, "wsd": 5e-4})
    names = {TrainConfig(**r).run_name() for r in runs}
    assert all(r["trunk"] in names for r in runs if r.get("trunk"))
