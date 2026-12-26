"""
The v3 extension's arms (PROTOCOL.md, "Extension v3"): which noise temperature sets the best
cooldown length. Shared by scripts/make_v3_configs.py, noise.py and analyze_v3.py.

Every arm trains 98.3M tokens (v1's 12k steps at batch 32) with a WSD schedule and a 1-sqrt
cooldown; arms differ only in batch size and peak LR. The four TRAIN arms are v2's batch study
at its tuned WSD LRs; the five HELDOUT arms are chosen so that the competing rules predict
different best cooldown lengths.
"""
from dataclasses import dataclass

TOKENS = 12000 * 32 * 256          # 98.3M tokens
FRACS = [0.1, 0.2, 0.3, 0.4, 0.6, 0.8]
EDGE_FRACS = [0.05, 0.9]           # added only if an arm's best grid point is on the edge
NOISE_FRAC = 0.2                   # predictors use the noise measured where a 20% cooldown starts
SEEDS = [0, 1, 2]


@dataclass(frozen=True)
class Arm:
    key: str
    batch_size: int     # sequences of 256 tokens
    lr: float
    heldout: bool

    @property
    def steps(self):
        return 12000 * 32 // self.batch_size

    @property
    def warmup(self):
        return int(round(300 * 32 / self.batch_size))

    @property
    def trunk_steps(self):
        if self.batch_size == 32:
            return 19200                        # v1's shared constant trunk
        if not self.heldout:
            return int(0.9 * self.steps)        # v2's batch-study trunks
        return start(self.steps, min(EDGE_FRACS))   # v3: long enough for every cooldown

    def setting(self):
        """Settings shared by the arm's trunk and branches (TrainConfig fields)."""
        return dict(batch_size=self.batch_size, warmup=self.warmup, lr=self.lr)

    def trunk_run(self, seed):
        return dict(schedule="constant", steps=self.trunk_steps, seed=seed, **self.setting())

    def trunk_name(self, seed):
        from train import TrainConfig
        return TrainConfig(**self.trunk_run(seed)).run_name()

    def branch_run(self, seed, frac):
        return dict(schedule="wsd", cooldown_shape="sqrt", cooldown_frac=frac, steps=self.steps,
                    seed=seed, trunk="AUTO", trunk_steps=self.trunk_steps, **self.setting())

    def noise_steps(self):
        """Trunk steps whose gradient noise is measured: every cooldown start of the grid."""
        return sorted(start(self.steps, f) for f in FRACS)


def start(steps, frac):
    return steps - int(round(frac * steps))


TRAIN = [Arm("b32", 32, 1.2e-3, False), Arm("b64", 64, 1.2e-3, False),
         Arm("b128", 128, 2.4e-3, False), Arm("b256", 256, 2.4e-3, False)]
HELDOUT = [Arm("b32_lr0.6", 32, 6e-4, True), Arm("b128_lr4.8", 128, 4.8e-3, True),
           Arm("b16", 16, 1.2e-3, True), Arm("b512", 512, 2.4e-3, True)]
# Dropped 2026-12-25, before any held-out cooldown ran (PROTOCOL.md, "Changes after data
# collection (v3)"): its constant-LR trunk was unstable (seed 2's loss rose from 3.77 at step
# 400 to 4.66; seed 0 ended 0.26 nats above seed 1).
DROPPED = [Arm("b256_lr4.8", 256, 4.8e-3, True)]
ARMS = TRAIN + HELDOUT
