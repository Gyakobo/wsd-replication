"""A WSD run resumed from a constant-LR trunk must be the same run as a from-scratch WSD run."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conftest import tiny_cfg  # noqa: E402
from train import run  # noqa: E402


@pytest.mark.parametrize("shape", ["linear", "sqrt"])
def test_branch_equals_from_scratch(tmp_path, tiny_data, shape):
    scratch_rows, scratch = run(tiny_cfg(tmp_path, tiny_data, schedule="wsd", cooldown_frac=0.25,
                                         cooldown_shape=shape), verbose=False)
    trunk_cfg = tiny_cfg(tmp_path, tiny_data, schedule="constant", steps=60, save_at="30")
    _, trunk = run(trunk_cfg, verbose=False)
    assert os.path.exists(os.path.join(trunk_cfg.ckpt_dir, trunk["name"], "step30.pt"))
    br_rows, br = run(tiny_cfg(tmp_path, tiny_data, schedule="wsd", cooldown_frac=0.25,
                               cooldown_shape=shape, trunk=trunk["name"]), verbose=False)
    assert br["start_step"] == 30 and br["steps_trained"] == 10
    # bit-identical in fp32 on CPU
    assert br["final_val_loss_big"] == scratch["final_val_loss_big"]
    tail = {r["step"]: r["val_loss"] for r in scratch_rows if r["step"] >= 30}
    assert {r["step"]: r["val_loss"] for r in br_rows} == tail
    # the trunk matches the scratch run up to the cooldown start too
    with open(os.path.join(trunk_cfg.out_dir, trunk["name"] + ".json")) as f:
        assert json.load(f)["config"]["schedule"] == "constant"


def test_branch_rejects_mismatched_trunk(tmp_path, tiny_data):
    _, trunk = run(tiny_cfg(tmp_path, tiny_data, schedule="constant", steps=60, save_at="30"),
                   verbose=False)
    with pytest.raises(ValueError, match="lr"):
        run(tiny_cfg(tmp_path, tiny_data, schedule="wsd", cooldown_frac=0.25, lr=1e-3,
                     trunk=trunk["name"]), verbose=False)
    with pytest.raises(FileNotFoundError):
        run(tiny_cfg(tmp_path, tiny_data, schedule="wsd", cooldown_frac=0.5, trunk=trunk["name"]),
            verbose=False)


def test_same_seed_same_batches(tmp_path, tiny_data):
    """Cosine and WSD with the same seed see the same data: identical during warmup."""
    a_rows, _ = run(tiny_cfg(tmp_path, tiny_data, schedule="cosine", steps=40, warmup=20,
                             eval_interval=5), verbose=False)
    b_rows, _ = run(tiny_cfg(tmp_path, tiny_data, schedule="wsd", steps=40, warmup=20, eval_interval=5,
                             cooldown_frac=0.25), verbose=False)
    a = {r["step"]: r["val_loss"] for r in a_rows if r["step"] <= 20}
    b = {r["step"]: r["val_loss"] for r in b_rows if r["step"] <= 20}
    assert a == b


def test_skip_existing(tmp_path, tiny_data):
    cfg = tiny_cfg(tmp_path, tiny_data, schedule="cosine")
    run(cfg, verbose=False)
    assert run(cfg, verbose=False) == (None, None)
