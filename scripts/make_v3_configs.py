"""
Write the v3 extension's sweep files. Pre-registered in PROTOCOL.md, "Extension v3".
Run from the repo root:  python scripts/make_v3_configs.py

  configs/v3_1_trunks.yaml    held-out arms' constant-LR trunks
  configs/v3_1b_train30.yaml  the 30% cooldowns of the four training arms (v2 has 10-80%)
  configs/v3_2_heldout.yaml   held-out arms' cooldowns (1-sqrt, 10/20/30/40/60/80%)
  configs/v3_3_edges.yaml     written later by `python analyze_v3.py edges`, only if needed

Run stage 2 only after `python analyze_v3.py predict` has written and you have pushed
analysis/v3_predictions.json.
"""
import os
import sys

import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import v3  # noqa: E402

CFG = os.path.join(HERE, "configs")


def save_at(arm):
    fr = sorted(set(v3.FRACS + v3.EDGE_FRACS), reverse=True)
    return ",".join(str(v3.start(arm.steps, f)) for f in fr if v3.start(arm.steps, f) <= arm.trunk_steps)


def write(name, header, runs):
    path = os.path.join(CFG, name)
    with open(path, "w") as f:
        f.write("".join(f"# {line}\n" for line in header.strip().splitlines()))
        yaml.safe_dump({"base": {}, "runs": runs}, f, default_flow_style=None, sort_keys=False,
                       width=250)
    print(f"wrote {path}: {len(runs)} runs")


def stage1():
    runs = []
    for arm in v3.HELDOUT:
        for s in v3.SEEDS:
            runs.append(dict(arm.trunk_run(s), save_at=save_at(arm)))
    write("v3_1_trunks.yaml", """
v3 stage 1a (RQ20-RQ22): constant-LR trunks of the five held-out arms (seeds 0-2), saving every
cooldown start of the grid and its edge extensions. Next: python noise.py all
""", runs)
    runs = [arm.branch_run(s, 0.3) for arm in v3.TRAIN for s in v3.SEEDS]
    write("v3_1b_train30.yaml", """
v3 stage 1b: the 30% 1-sqrt cooldown of the four training arms (v2 has 10/20/40/60/80%). Run
after noise.py, which saves the checkpoints these branches start from. Next:
python analyze_v3.py predict, then commit and push analysis/v3_predictions.json.
""", runs)


def stage2():
    runs = [arm.branch_run(s, f) for arm in v3.HELDOUT for s in v3.SEEDS for f in v3.FRACS]
    write("v3_2_heldout.yaml", """
v3 stage 2 (RQ22): 1-sqrt cooldowns of 10/20/30/40/60/80% for the five held-out arms, seeds
0-2. Run only after analysis/v3_predictions.json is committed and pushed.
""", runs)


if __name__ == "__main__":
    stage1()
    stage2()
