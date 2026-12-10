"""
Write the v2 extension's sweep files (configs/v2_*.yaml). Pre-registered in PROTOCOL.md,
section "Extension v2". Run from the repo root:  python scripts/make_v2_configs.py

Stage A tunes peak LRs (then `python analyze_v2.py pick_lr`); stage B uses them via BEST_<KEY>.
Runs that already exist from v1 keep their v1 names and are skipped by the sweep.
"""
import os

import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(HERE, "configs")

LENGTHS = [3000, 6000, 12000, 24000]
BATCHES = [64, 128, 256]                     # sequences of 256 tokens; v1 used 32
FRACS = [0.1, 0.2, 0.4, 0.6, 0.8]            # cooldown fractions of the batch study
GPT2S = dict(n_layer=12, n_head=12, n_embd=768, micro_batch=8)   # ~124M parameters
WT = dict(data_dir="data/wt103")             # WikiText-103 (data/prepare_wikitext.py)


def bs_setup(b):
    """Same token budget as v1's 12k steps (98.3M tokens) and the same warmup in tokens."""
    steps = 12000 * 32 // b
    return dict(batch_size=b, steps=steps, warmup=int(round(300 * 32 / b)))


def starts(steps, fracs):
    return ",".join(str(steps - int(round(f * steps))) for f in sorted(fracs, reverse=True))


def write(name, header, runs):
    path = os.path.join(CFG, name)
    with open(path, "w") as f:
        f.write("".join(f"# {line}\n" for line in header.strip().splitlines()))
        yaml.safe_dump({"base": {}, "runs": runs}, f, default_flow_style=None, sort_keys=False,
                       width=250)
    print(f"wrote {path}: {len(runs)} runs")


def stage_a():
    # A1: horizon-dependent LR (bs 32), and LR for the decay-to-zero baselines
    runs = []
    for s in (0, 1):
        for lr in (6e-4, 2.4e-3):            # 1.2e-3 trunks/branches exist from v1
            runs.append(dict(schedule="constant", steps=19200, lr=lr, seed=s,
                             save_at="2400,9600,19200"))
            for L in (3000, 12000, 24000):
                runs.append(dict(schedule="wsd", cooldown_shape="linear", cooldown_frac=0.2,
                                 steps=L, lr=lr, seed=s, trunk="AUTO", trunk_steps=19200))
        for lr in (1.2e-3, 2.4e-3, 4.8e-3):
            for L in (3000, 12000, 24000):
                runs.append(dict(schedule="cosine", steps=L, lr=lr, seed=s))
            runs.append(dict(schedule="cosine", final_ratio=0.0, steps=12000, lr=lr, seed=s))
            runs.append(dict(schedule="linear", final_ratio=0.0, steps=12000, lr=lr, seed=s))
    write("v2_1a_horizon_lr.yaml", """
v2 stage A1 (RQ9, RQ10): peak-LR sweeps at 3k, 12k and 24k steps (6k is v1's LR sweep), and
the LR of the decay-to-zero baselines at 12k. Seeds 0-1. Batch 32 x 256 as in v1.
""", runs)

    # A2: LR at each larger batch, same token budget
    runs = []
    for b in BATCHES:
        bs = bs_setup(b)
        for lr in (1.2e-3, 2.4e-3, 4.8e-3, 9.6e-3):
            runs.append(dict(schedule="cosine", lr=lr, seed=0, **bs))
        for lr in (6e-4, 1.2e-3, 2.4e-3, 4.8e-3):
            runs.append(dict(schedule="constant", lr=lr, seed=0, **dict(bs, steps=int(0.9 * bs["steps"])),
                             save_at=starts(bs["steps"], FRACS)))
            runs.append(dict(schedule="wsd", cooldown_shape="linear", cooldown_frac=0.2, lr=lr,
                             seed=0, trunk="AUTO", trunk_steps=int(0.9 * bs["steps"]), **bs))
    write("v2_1b_batch_lr.yaml", """
v2 stage A2 (RQ11): peak LR of cosine (to 10%) and WSD (20% linear) at batches of 64, 128 and
256 sequences, same token budget as v1's 12k steps (98.3M tokens), warmup scaled to the same
number of tokens. Seed 0. The WSD trunks save every cooldown start used in stage B2.
""", runs)

    # A3: GPT-2-small size
    runs = []
    for lr in (3e-4, 6e-4, 1.2e-3):
        runs.append(dict(schedule="cosine", steps=6000, lr=lr, seed=0, **GPT2S))
        runs.append(dict(schedule="constant", steps=4800, lr=lr, seed=0, save_at="4800", **GPT2S))
        runs.append(dict(schedule="wsd", cooldown_shape="linear", cooldown_frac=0.2, steps=6000,
                         lr=lr, seed=0, trunk="AUTO", trunk_steps=4800, **GPT2S))
    write("v2_1c_gpt2s_lr.yaml", """
v2 stage A3 (RQ14): peak LR of cosine and WSD for a 12 x 768 GPT (~124M parameters, the
GPT-2-small shape, not used in any other study of this setup), 6k steps, seed 0.
""", runs)

    # A4: WikiText-103
    runs = []
    for lr in (1.2e-3, 2.4e-3, 4.8e-3):
        runs.append(dict(schedule="cosine", steps=6000, lr=lr, seed=0, **WT))
    for lr in (6e-4, 1.2e-3, 2.4e-3):
        runs.append(dict(schedule="constant", steps=4800, lr=lr, seed=0, save_at="4800", **WT))
        runs.append(dict(schedule="wsd", cooldown_shape="linear", cooldown_frac=0.2, steps=6000,
                         lr=lr, seed=0, trunk="AUTO", trunk_steps=4800, **WT))
    write("v2_1d_wikitext_lr.yaml", """
v2 stage A4 (RQ18): peak LR of cosine and WSD on WikiText-103 (a corpus not used in any other
study of this setup), 6k steps, seed 0. Needs: python data/prepare_wikitext.py
""", runs)


def stage_a_edges():
    """Pre-registered grid-edge rule, applied after stage A (2026-12-10): pick_lr put cosine at
    24k on the low edge (1.2e-3) and WSD on WikiText-103 on the high edge (2.4e-3)."""
    runs = []
    for s in (0, 1):
        runs.append(dict(schedule="cosine", steps=24000, lr=6e-4, seed=s))
    runs.append(dict(schedule="constant", steps=4800, lr=4.8e-3, seed=0, save_at="4800", **WT))
    runs.append(dict(schedule="wsd", cooldown_shape="linear", cooldown_frac=0.2, steps=6000, lr=4.8e-3,
                     seed=0, trunk="AUTO", trunk_steps=4800, **WT))
    write("v2_1e_grid_edges.yaml", """
v2 stage A5: the pre-registered grid-edge rule. cosine_24k was best at the lowest LR tried
(1.2e-3), so 6e-4 is added (seeds 0-1); wsd_wt103 was best at the highest (2.4e-3), so 4.8e-3 is
added (seed 0). Then rerun: python analyze_v2.py pick_lr
""", runs)


def stage_b():
    # B1: decay-to-zero baselines at every length, 5 seeds, each at its own 12k-tuned LR
    runs = []
    for s in range(5):
        for L in LENGTHS:
            runs.append(dict(schedule="cosine", final_ratio=0.0, steps=L, lr="BEST_COSINE0_12K", seed=s))
            runs.append(dict(schedule="linear", final_ratio=0.0, steps=L, lr="BEST_LINEAR0_12K", seed=s))
    write("v2_2_decay_to_zero.yaml", """
v2 stage B1 (RQ12): cosine-to-0 and linear-to-0 (D2Z) at 3k, 6k, 12k and 24k steps, seeds 0-4,
each at the peak LR tuned for it at 12k (stage A1). Compared with v1's WSD runs (seeds 0-4).
""", runs)

    # B2: cooldown length x batch size
    runs = []
    for b in BATCHES:
        bs = bs_setup(b)
        trunk_steps = int(0.9 * bs["steps"])
        for s in range(3):
            runs.append(dict(schedule="cosine", lr=f"BEST_COSINE_BS{b}", seed=s, **bs))
            runs.append(dict(schedule="constant", lr=f"BEST_WSD_BS{b}", seed=s,
                             **dict(bs, steps=trunk_steps), save_at=starts(bs["steps"], FRACS)))
            for shape in ("linear", "sqrt"):
                for f in FRACS:
                    runs.append(dict(schedule="wsd", cooldown_shape=shape, cooldown_frac=f,
                                     lr=f"BEST_WSD_BS{b}", seed=s, trunk="AUTO",
                                     trunk_steps=trunk_steps, **bs))
    for s in range(3):                        # batch 32: v1 has 5-60%; add 80%
        for shape in ("linear", "sqrt"):
            runs.append(dict(schedule="wsd", cooldown_shape=shape, cooldown_frac=0.8, steps=12000,
                             lr=0.0012, seed=s, trunk="AUTO", trunk_steps=19200))
    write("v2_3_batch_cooldown.yaml", """
v2 stage B2 (RQ11): cooldown length (10/20/40/60/80%, linear and 1-sqrt) at each batch size,
seeds 0-2, each batch at its own tuned LRs; plus the 80% cooldown at batch 32 (v1 had 5-60%).
""", runs)

    # B3 + B4: weight decay, and a third cooldown shape
    runs = []
    for wd in (0.0, 0.3):
        for s in range(3):
            runs.append(dict(schedule="cosine", steps=12000, lr=0.0024, weight_decay=wd, seed=s))
            runs.append(dict(schedule="constant", steps=9600, lr=0.0012, weight_decay=wd, seed=s,
                             save_at="9600"))
            runs.append(dict(schedule="wsd", cooldown_shape="sqrt", cooldown_frac=0.2, steps=12000,
                             lr=0.0012, weight_decay=wd, seed=s, trunk="AUTO", trunk_steps=9600))
    for s in range(5):
        for f in (0.2, 0.4):
            for shape in ("cos", "linear", "sqrt"):
                runs.append(dict(schedule="wsd", cooldown_shape=shape, cooldown_frac=f, steps=12000,
                                 lr=0.0012, seed=s, trunk="AUTO", trunk_steps=19200))
    write("v2_4_wd_shapes.yaml", """
v2 stage B3 (RQ13): weight decay 0 and 0.3 (v1: 0.1) for cosine and WSD (1-sqrt 20%) at 12k,
seeds 0-2, at v1's LRs. Stage B4 (RQ15): a half-cosine cooldown shape beside linear and 1-sqrt
at 20% and 40% of 12k steps, seeds 0-4 (v1 runs are reused where they exist).
""", runs)

    # B5: GPT-2-small head-to-head
    runs = []
    for s in range(3):
        runs.append(dict(schedule="cosine", steps=12000, lr="BEST_COSINE_GPT2S", seed=s, **GPT2S))
        runs.append(dict(schedule="cosine", final_ratio=0.0, steps=12000, lr="BEST_COSINE_GPT2S", seed=s, **GPT2S))
        runs.append(dict(schedule="constant", steps=9600, lr="BEST_WSD_GPT2S", seed=s, save_at="9600", **GPT2S))
        for shape in ("linear", "sqrt"):
            runs.append(dict(schedule="wsd", cooldown_shape=shape, cooldown_frac=0.2, steps=12000,
                             lr="BEST_WSD_GPT2S", seed=s, trunk="AUTO", trunk_steps=9600, **GPT2S))
    write("v2_5_gpt2s.yaml", """
v2 stage B5 (RQ14): the core comparison (C2/C3 and cosine-to-0) at the 12 x 768 size, 12k steps,
seeds 0-2, at its stage-A3 LRs.
""", runs)


def stage_b_more():
    # B6: 4x longer training (48k steps = 393M tokens, still under one epoch), and rewarming
    runs = []
    for s in range(3):
        runs.append(dict(schedule="cosine", steps=48000, lr=0.0024, seed=s, big_eval_at="6000,12000,24000"))
        runs.append(dict(schedule="cosine", final_ratio=0.0, steps=48000, lr="BEST_COSINE0_12K", seed=s))
        runs.append(dict(schedule="linear", final_ratio=0.0, steps=48000, lr="BEST_LINEAR0_12K", seed=s))
        runs.append(dict(schedule="constant", steps=38400, lr=0.0012, seed=s, save_at="38400"))
        for shape in ("linear", "sqrt"):
            runs.append(dict(schedule="wsd", cooldown_shape=shape, cooldown_frac=0.2, steps=48000,
                             lr=0.0012, seed=s, trunk="AUTO", trunk_steps=38400))
        for rw in (300, 1200):                # continue v1's 12k cosine run to 24k
            runs.append(dict(schedule="rewarm", base_steps=12000, rewarm=rw, steps=24000, lr=0.0024,
                             seed=s, trunk="AUTO"))
    write("v2_6_long_rewarm.yaml", """
v2 stage B6 (RQ17, RQ19): 48k steps (4x v1's longest) for cosine, cosine-to-0, linear-to-0 and
WSD 20%, seeds 0-2; and continuing a finished 12k cosine run to 24k by re-warming (300 or 1200
steps) versus WSD's continuation (v1's 24k WSD runs). v1's 12k cosine runs saved no checkpoint,
so sweep.py re-trains them first (into results_retrunk/).
""", runs)

    # B7: warmup length
    runs = []
    for wu in (100, 1000, 3000):
        for s in range(3):
            runs.append(dict(schedule="cosine", steps=12000, lr=0.0024, warmup=wu, seed=s))
            runs.append(dict(schedule="constant", steps=9600, lr=0.0012, warmup=wu, seed=s, save_at="9600"))
            runs.append(dict(schedule="wsd", cooldown_shape="sqrt", cooldown_frac=0.2, steps=12000,
                             lr=0.0012, warmup=wu, seed=s, trunk="AUTO", trunk_steps=9600))
    write("v2_7_warmup.yaml", """
v2 stage B7 (RQ16): warmup of 100, 1000 and 3000 steps (v1: 300) for cosine and WSD 1-sqrt 20%
at 12k, seeds 0-2, at v1's LRs.
""", runs)

    # B8: WikiText-103 head-to-head
    runs = []
    for s in range(3):
        runs.append(dict(schedule="cosine", steps=12000, lr="BEST_COSINE_WT103", seed=s, **WT))
        runs.append(dict(schedule="cosine", final_ratio=0.0, steps=12000, lr="BEST_COSINE_WT103", seed=s, **WT))
        runs.append(dict(schedule="linear", final_ratio=0.0, steps=12000, lr="BEST_COSINE_WT103", seed=s, **WT))
        runs.append(dict(schedule="constant", steps=9600, lr="BEST_WSD_WT103", seed=s, save_at="7200,9600", **WT))
        for shape, f in (("linear", 0.2), ("sqrt", 0.2), ("sqrt", 0.4)):
            runs.append(dict(schedule="wsd", cooldown_shape=shape, cooldown_frac=f, steps=12000,
                             lr="BEST_WSD_WT103", seed=s, trunk="AUTO", trunk_steps=9600, **WT))
    write("v2_8_wikitext.yaml", """
v2 stage B8 (RQ18): the core comparison on WikiText-103 at 12k steps, seeds 0-2: cosine (to 10%
and to 0), linear-to-0, WSD 20% (both shapes) and 40% (1-sqrt), at the stage-A4 LRs.
""", runs)


def pilot():
    runs = [
        dict(schedule="cosine", steps=200, lr=0.0024, warmup=38, batch_size=256),
        dict(schedule="cosine", steps=200, lr=0.0006, **GPT2S),
        dict(schedule="constant", steps=480, lr=0.0012, weight_decay=0.0, warmup=150, save_at="360"),
        dict(schedule="wsd", cooldown_shape="cos", cooldown_frac=0.25, steps=480, lr=0.0012,
             weight_decay=0.0, warmup=150, trunk="AUTO", trunk_steps=480),
        dict(schedule="wsd", cooldown_shape="cos", cooldown_frac=0.25, steps=480, lr=0.0012,
             weight_decay=0.0, warmup=150),
        dict(schedule="linear", final_ratio=0.0, steps=480, lr=0.0012),
        dict(schedule="cosine", steps=360, lr=0.0024, save_at="360"),
        dict(schedule="rewarm", base_steps=360, rewarm=60, steps=600, lr=0.0024, trunk="AUTO"),
        dict(schedule="cosine", steps=200, lr=0.0024, data_dir="data/wt103"),
    ]
    for r in runs:
        r.update(out_dir="results_pilot_v2", ckpt_dir="checkpoints_pilot_v2")
    write("v2_0_pilot.yaml", """
v2 pilot (~15 min): timing at batch 256 and at the 12 x 768 size (checks it fits in 8 GB); a
branch with weight decay 0, scaled warmup and the new cosine cooldown shape against the same run
from scratch; a rewarm continuation; and a WikiText-103 run (needs data/prepare_wikitext.py).
Then: python analyze_v2.py pilot
""", runs)


if __name__ == "__main__":
    pilot()
    stage_a()
    stage_a_edges()
    stage_b()
    stage_b_more()
