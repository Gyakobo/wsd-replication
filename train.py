"""
Train one small GPT on TinyStories with a chosen learning-rate schedule.

Three kinds of run:

  Ordinary run (cosine or WSD, trained from scratch):
      python train.py --schedule cosine --steps 12000 --lr 1.2e-3
      python train.py --schedule wsd --cooldown_frac 0.2 --cooldown_shape sqrt --steps 12000 --lr 6e-4

  Trunk (constant LR after warmup), saving checkpoints that cooldowns can branch from:
      python train.py --schedule constant --steps 19200 --lr 6e-4 --save_at 2400,4800,9600

  Branch (a WSD cooldown resumed from a trunk checkpoint):
      python train.py --schedule wsd --cooldown_frac 0.2 --steps 12000 --lr 6e-4 \
                      --trunk constant_lr0.0006_steps19200_s0
    The branch loads the trunk's checkpoint at the step where its cooldown starts
    (12000 - 0.2 * 12000 = 9600) and trains only the cooldown. Because the WSD schedule
    equals the constant schedule before that step, and model, optimizer and data-sampler
    state are all restored, the result is the same run as an ordinary WSD run
    (bit-identical in fp32 on CPU; see tests/test_branch.py).

Every run writes results/<name>.csv (one row per evaluation) and results/<name>.json
(config + final numbers). A run whose .json exists is skipped, so sweeps can be restarted.
"""
import argparse
import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch

from model import GPT, GPTConfig
from schedules import ScheduleSpec, branch_start, cooldown_start, factor


@dataclass
class TrainConfig:
    # --- schedule (see schedules.py) ---
    schedule: str = "cosine"        # cosine | linear | constant | wsd
    steps: int = 6000
    lr: float = 6e-4                # peak learning rate
    warmup: int = 300
    final_ratio: float = 0.1        # cosine: decay to lr * final_ratio
    cooldown_frac: float = 0.2      # wsd
    cooldown_shape: str = "sqrt"    # wsd: linear | sqrt | cos
    trunk: str = ""                 # wsd: constant trunk to branch from; rewarm: the cosine run
    base_steps: int = 0             # rewarm (v2): length of the finished cosine run
    rewarm: int = 0                 # rewarm (v2): re-warmup steps
    save_at: str = ""               # comma-separated steps at which to save checkpoints
    # --- optimizer (AdamW, same as Hägele et al.) ---
    batch_size: int = 32            # sequences per optimizer step
    micro_batch: int = 16           # sequences per forward/backward; memory only, not results
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    # --- model ---
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    block_size: int = 256
    # --- evaluation ---
    eval_interval: int = 200        # steps between (small) evaluations
    eval_iters: int = 20            # validation batches per small evaluation
    big_eval_iters: int = 200       # validation batches for the final (and big_eval_at) evaluation
    big_eval_at: str = ""           # extra steps with a big evaluation (e.g. mid-run cosine checkpoints)
    # --- bookkeeping ---
    seed: int = 0
    dtype: str = "bf16"             # bf16 (experiments) | fp32 (tests)
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir: str = "data"
    out_dir: str = "results"
    ckpt_dir: str = "checkpoints"
    name: str = ""
    force: bool = False

    def spec(self):
        return ScheduleSpec(schedule=self.schedule, steps=self.steps, warmup=self.warmup,
                            final_ratio=self.final_ratio, cooldown_frac=self.cooldown_frac,
                            cooldown_shape=self.cooldown_shape, base_steps=self.base_steps,
                            rewarm=self.rewarm)

    def run_name(self):
        if self.name:
            return self.name
        if self.schedule in ("cosine", "linear"):
            n = f"{self.schedule}{'' if self.final_ratio == 0.1 else f'_to{self.final_ratio:g}'}"
        elif self.schedule == "constant":
            n = "constant"
        elif self.schedule == "rewarm":
            n = f"rewarm{self.rewarm}_from{self.base_steps}"
            if self.final_ratio != 0.1:
                n += f"_to{self.final_ratio:g}"
            if self.trunk:
                n += "_branch"
        else:
            n = f"wsd_{self.cooldown_shape}{self.cooldown_frac:g}"
            if self.trunk:
                n += "_branch"
        n += f"_lr{self.lr:g}_steps{self.steps}"
        if (self.n_layer, self.n_head, self.n_embd) != (6, 6, 384):
            n += f"_L{self.n_layer}d{self.n_embd}"
        if self.batch_size != 32:
            n += f"_bs{self.batch_size}"
        # v2: tags only appear when a setting differs from v1, so v1 run names are unchanged
        if self.warmup != 300:
            n += f"_wu{self.warmup}"
        if self.weight_decay != 0.1:
            n += f"_wd{self.weight_decay:g}"
        if data_tag(self.data_dir):
            n += f"_{data_tag(self.data_dir)}"
        return f"{n}_s{self.seed}"


def data_tag(data_dir):
    """'' for v1's TinyStories folder (data/), else the folder's name, e.g. 'wt103'."""
    name = os.path.basename(os.path.normpath(data_dir))
    return "" if name == "data" else name


def int_list(s):
    return sorted({int(x) for x in s.split(",") if x.strip()}) if s else []


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
class Sampler:
    """Random (x, y) batches from the training data, with a restorable RNG state.

    The batch drawn at step t depends only on (seed, t), so two runs with the same seed see
    exactly the same data in the same order, whatever their schedule. Comparisons between
    schedules are therefore paired by seed.
    """

    def __init__(self, data, cfg):
        self.data, self.cfg = data, cfg
        self.gen = torch.Generator().manual_seed(cfg.seed * 1000)

    def next(self):
        B, T = self.cfg.batch_size, self.cfg.block_size
        ix = torch.randint(0, len(self.data) - T - 1, (B,), generator=self.gen)
        return to_xy(self.data, ix, T, self.cfg.device)


def to_xy(data, ix, T, device):
    x = torch.stack([torch.from_numpy(data[i: i + T].astype(np.int64)) for i in ix.tolist()])
    y = torch.stack([torch.from_numpy(data[i + 1: i + 1 + T].astype(np.int64)) for i in ix.tolist()])
    if device.startswith("cuda"):
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def load_data(cfg):
    train = np.memmap(os.path.join(cfg.data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val = np.memmap(os.path.join(cfg.data_dir, "val.bin"), dtype=np.uint16, mode="r")
    return train, val


EVAL_BATCH = 32


def fixed_val_batches(val, cfg, n_batches):
    """The same validation sequences for every run. A bigger n extends the same sequence."""
    g = torch.Generator().manual_seed(1234)
    return [torch.randint(0, len(val) - cfg.block_size - 1, (EVAL_BATCH,), generator=g)
            for _ in range(n_batches)]


# ---------------------------------------------------------------------------
# training pieces
# ---------------------------------------------------------------------------
def make_model(cfg):
    mcfg = GPTConfig(block_size=cfg.block_size, n_layer=cfg.n_layer,
                     n_head=cfg.n_head, n_embd=cfg.n_embd)
    return GPT(mcfg).to(cfg.device)


def make_opt(model, cfg):
    params = list(model.parameters())
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), fused=cfg.device.startswith("cuda"),
    )


def autocast(cfg):
    dev = cfg.device.split(":")[0]
    if cfg.dtype == "bf16":
        return torch.autocast(device_type=dev, dtype=torch.bfloat16)
    return torch.autocast(device_type=dev, enabled=False)


def train_step(model, opt, sampler, step, cfg, spec):
    lr = cfg.lr * factor(step, spec)
    for g in opt.param_groups:
        g["lr"] = lr
    x, y = sampler.next()
    n_micro = max(1, x.size(0) // cfg.micro_batch)
    total = 0.0
    for xm, ym in zip(x.chunk(n_micro), y.chunk(n_micro)):
        with autocast(cfg):
            _, loss = model(xm, ym)
        (loss / n_micro).backward()
        total += loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return total / n_micro, lr


@torch.no_grad()
def evaluate(model, val, batches, cfg):
    model.eval()
    losses = []
    for ix in batches:
        x, y = to_xy(val, ix, cfg.block_size, cfg.device)
        n = max(1, x.size(0) // cfg.micro_batch)
        for xm, ym in zip(x.chunk(n), y.chunk(n)):
            with autocast(cfg):
                _, loss = model(xm, ym)
            losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


# ---------------------------------------------------------------------------
# checkpoints (trunk -> branch)
# ---------------------------------------------------------------------------
def ckpt_path(cfg, run_name, step):
    return os.path.join(cfg.ckpt_dir, run_name, f"step{step}.pt")


def save_ckpt(path, model, opt, sampler, step, cfg):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), gen=sampler.gen.get_state(),
                    step=step, lr=cfg.lr, warmup=cfg.warmup, seed=cfg.seed,
                    weight_decay=cfg.weight_decay, data=data_tag(cfg.data_dir),
                    batch_size=cfg.batch_size, arch=(cfg.n_layer, cfg.n_head, cfg.n_embd,
                                                     cfg.block_size)), tmp)
    os.replace(tmp, path)   # never leave a half-written checkpoint behind


def load_branch_start(cfg, model, opt, sampler):
    """Restore the trunk at the step where this branch leaves it. Returns that step."""
    start = branch_start(cfg.spec())
    path = ckpt_path(cfg, cfg.trunk, start)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"trunk checkpoint {path} not found: run the trunk with --save_at including {start}")
    ck = torch.load(path, map_location=cfg.device, weights_only=False)
    # the branch is only the same run as a from-scratch WSD run if everything before the
    # cooldown matches the trunk
    mine = dict(lr=cfg.lr, warmup=cfg.warmup, seed=cfg.seed, batch_size=cfg.batch_size,
                arch=(cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.block_size))
    mine["weight_decay"] = cfg.weight_decay
    mine["data"] = data_tag(cfg.data_dir)
    for k, v in mine.items():
        if k not in ck:           # v1 checkpoints predate the weight-decay and data fields
            continue
        theirs = tuple(ck[k]) if k == "arch" else ck[k]
        if theirs != v:
            raise ValueError(f"trunk/branch mismatch on {k}: trunk {theirs}, branch {v}")
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    sampler.gen.set_state(ck["gen"].cpu())   # map_location moved it to the GPU; the sampler's RNG lives on the CPU
    return ck["step"]


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def run(cfg, train=None, val=None, write=True, verbose=True):
    """Train one config. Returns (rows, summary)."""
    tf32 = cfg.dtype != "fp32"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32

    spec = cfg.spec()   # validates the schedule settings
    if cfg.trunk and cfg.schedule not in ("wsd", "rewarm"):
        raise ValueError("--trunk only makes sense for a wsd or rewarm run")
    name = cfg.run_name()
    json_path = os.path.join(cfg.out_dir, name + ".json")
    if write and os.path.exists(json_path) and not cfg.force:
        print(f"[skip] {name} already done")
        return None, None
    if train is None:
        train, val = load_data(cfg)

    torch.manual_seed(cfg.seed)
    model = make_model(cfg)
    opt = make_opt(model, cfg)
    sampler = Sampler(train, cfg)
    start = load_branch_start(cfg, model, opt, sampler) if cfg.trunk else 0

    small_ix = fixed_val_batches(val, cfg, cfg.eval_iters)
    big_ix = fixed_val_batches(val, cfg, cfg.big_eval_iters)
    save_at = set(int_list(cfg.save_at))
    big_at = set(int_list(cfg.big_eval_at))
    tokens_per_step = cfg.batch_size * cfg.block_size
    rows, t0, train_losses, lr = [], time.time(), [], None
    if cfg.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    def log(step):
        row = dict(step=step, tokens=step * tokens_per_step,
                   train_loss=float(np.mean(train_losses)) if train_losses else None,
                   val_loss=evaluate(model, val, small_ix, cfg),
                   val_loss_big=evaluate(model, val, big_ix, cfg) if (step in big_at or step == cfg.steps) else None,
                   lr=lr, elapsed_s=round(time.time() - t0, 1))
        rows.append(row)
        if verbose:
            tl = f"{row['train_loss']:.4f}" if row["train_loss"] is not None else "  -   "
            big = f" | big {row['val_loss_big']:.4f}" if row["val_loss_big"] is not None else ""
            lr_s = f"{lr:.2e}" if lr is not None else "   -    "
            print(f"step {step:6d} | lr {lr_s} | train {tl} | val {row['val_loss']:.4f}{big} "
                  f"| {(time.time() - t0) / 60:5.1f} min", flush=True)
        return not math.isfinite(row["val_loss"])

    if verbose:
        print(f"run: {name}\nparams: {model.num_params() / 1e6:.1f}M | device: {cfg.device} | "
              f"dtype: {cfg.dtype} | start step {start}")
    log(start)
    diverged = False
    for step in range(start, cfg.steps):
        loss, lr = train_step(model, opt, sampler, step, cfg, spec)
        train_losses.append(loss)
        done = step + 1
        if done in save_at:
            save_ckpt(ckpt_path(cfg, name, done), model, opt, sampler, done, cfg)
        if done % cfg.eval_interval == 0 or done in big_at or done == cfg.steps:
            if log(done):
                diverged = True
                break
            train_losses = []

    final = rows[-1]
    summary = dict(config=asdict(cfg), name=name, start_step=start,
                   final_val_loss=final["val_loss"], final_val_loss_big=final["val_loss_big"],
                   big_evals={r["step"]: r["val_loss_big"] for r in rows if r["val_loss_big"] is not None},
                   diverged=diverged or not math.isfinite(final["val_loss"]),
                   steps_done=final["step"], steps_trained=final["step"] - start,
                   tokens=final["tokens"], minutes=round((time.time() - t0) / 60, 2),
                   peak_mem_gb=(round(torch.cuda.max_memory_allocated() / 1e9, 2)
                                if cfg.device.startswith("cuda") else None))
    if verbose:
        print(f"done: final val loss (big) {summary['final_val_loss_big']} | {summary['minutes']} min")
    if write:
        os.makedirs(cfg.out_dir, exist_ok=True)
        with open(os.path.join(cfg.out_dir, name + ".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)
    return rows, summary


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    for f in fields(TrainConfig):
        if f.type in (bool, "bool"):
            p.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"),
                           nargs="?", const=True, default=f.default)
        else:
            t = {"int": int, "float": float, "str": str}.get(f.type, f.type)
            p.add_argument(f"--{f.name}", type=t, default=f.default)
    return TrainConfig(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    run(parse_args())
