import os

import numpy as np
import pytest


@pytest.fixture
def tiny_data(tmp_path):
    """Random-token train/val files, written like data/prepare.py writes TinyStories."""
    rng = np.random.default_rng(0)
    d = tmp_path / "data"
    d.mkdir()
    rng.integers(0, 500, 20_000, dtype=np.uint16).tofile(d / "train.bin")
    rng.integers(0, 500, 5_000, dtype=np.uint16).tofile(d / "val.bin")
    return str(d)


def tiny_cfg(tmp_path, data_dir, **kw):
    from train import TrainConfig
    base = dict(steps=40, warmup=5, lr=3e-3, batch_size=4, micro_batch=2, n_layer=1, n_head=2,
                n_embd=32, block_size=16, eval_interval=10, eval_iters=2, big_eval_iters=3,
                dtype="fp32", device="cpu", data_dir=data_dir, out_dir=str(tmp_path / "results"),
                ckpt_dir=str(tmp_path / "ckpt"))
    base.update(kw)
    return TrainConfig(**base)
