"""
Learning-rate schedules compared in this study (after Hägele et al., 2024).

Every schedule is a function of the step that returns a multiplier of the peak LR:

    lr(step) = peak_lr * factor(step, spec)

All schedules share the same linear warmup, so for step < warmup they are identical.

  cosine    warmup, then cosine decay from 1 to `final_ratio` over the remaining steps
            (final_ratio = 0.1 is the common LLM default; 0.0 = "cosine to zero")
  linear    warmup, then linear decay from 1 to `final_ratio` (0.0 = "linear decay to zero",
            D2Z, Bergsma et al. 2025)                                          [added in v2]
  constant  warmup, then 1 forever. Used for the trunk run that cooldowns branch from.
  wsd       warmup, constant, then a cooldown to 0 over the last `cooldown_frac` of the steps.
            The cooldown shape is "linear" (1 - p), "sqrt" (1 - sqrt(p)) or, in v2,
            "cos" (half a cosine, (1 + cos(pi p)) / 2), with p going 0 -> 1.

  rewarm    [v2] continue a finished cosine run: cosine over `base_steps` (as that run), then
            a linear re-warmup over `rewarm` steps from final_ratio back to 1, then a fresh
            cosine from 1 to final_ratio ending at `steps` (Hägele et al. 2024, Sec. 2).

Key property (tested in tests/test_schedules.py): a WSD schedule equals the constant schedule
for every step before its cooldown starts, so a WSD run can be resumed from a checkpoint of a
constant-LR trunk taken at `cooldown_start(spec)`.
"""
import math
from dataclasses import dataclass

SCHEDULES = ("cosine", "linear", "constant", "wsd", "rewarm")
SHAPES = ("linear", "sqrt", "cos")


@dataclass(frozen=True)
class ScheduleSpec:
    schedule: str = "cosine"
    steps: int = 6000           # total optimizer steps of the run
    warmup: int = 300
    final_ratio: float = 0.1    # cosine and linear
    cooldown_frac: float = 0.2  # wsd only: fraction of all steps spent cooling down
    cooldown_shape: str = "sqrt"  # wsd only
    base_steps: int = 0         # rewarm only: length of the finished cosine run
    rewarm: int = 0             # rewarm only: re-warmup steps

    def __post_init__(self):
        if self.schedule not in SCHEDULES:
            raise ValueError(f"unknown schedule {self.schedule!r}")
        if self.schedule == "wsd":
            if self.cooldown_shape not in SHAPES:
                raise ValueError(f"unknown cooldown shape {self.cooldown_shape!r}")
            if not 0.0 < self.cooldown_frac <= 1.0:
                raise ValueError("cooldown_frac must be in (0, 1]")
            if cooldown_start(self) < self.warmup:
                raise ValueError("cooldown would start before warmup ends")
        if self.schedule == "rewarm":
            if not (self.warmup < self.base_steps < self.base_steps + self.rewarm < self.steps):
                raise ValueError("rewarm needs warmup < base_steps < base_steps + rewarm < steps")


def cooldown_start(spec):
    """First step of the cooldown (WSD). Rounded to an integer step."""
    return spec.steps - int(round(spec.cooldown_frac * spec.steps))


def branch_start(spec):
    """Step at which a branch of this schedule leaves its trunk (WSD: cooldown start;
    rewarm: the end of the finished cosine run)."""
    if spec.schedule == "wsd":
        return cooldown_start(spec)
    if spec.schedule == "rewarm":
        return spec.base_steps
    raise ValueError(f"{spec.schedule} runs do not branch")


def _cosine(p, r):
    return r + 0.5 * (1.0 - r) * (1.0 + math.cos(math.pi * p))


def factor(step, spec):
    """LR multiplier for the update made at `step` (0-based)."""
    if step < spec.warmup:
        return (step + 1) / spec.warmup
    if spec.schedule == "constant":
        return 1.0
    if spec.schedule == "cosine":
        p = min(1.0, (step - spec.warmup) / max(1, spec.steps - spec.warmup))
        r = spec.final_ratio
        return r + 0.5 * (1.0 - r) * (1.0 + math.cos(math.pi * p))
    if spec.schedule == "rewarm":
        r = spec.final_ratio
        if step < spec.base_steps:
            return _cosine(min(1.0, (step - spec.warmup) / max(1, spec.base_steps - spec.warmup)), r)
        t = step - spec.base_steps
        if t < spec.rewarm:
            return r + (1.0 - r) * (t + 1) / spec.rewarm
        start = spec.base_steps + spec.rewarm
        return _cosine(min(1.0, (step - start) / max(1, spec.steps - start)), r)
    if spec.schedule == "linear":
        p = min(1.0, (step - spec.warmup) / max(1, spec.steps - spec.warmup))
        return 1.0 - (1.0 - spec.final_ratio) * p
    # wsd
    cs = cooldown_start(spec)
    if step < cs:
        return 1.0
    p = min(1.0, (step - cs) / max(1, spec.steps - cs))
    if spec.cooldown_shape == "linear":
        return 1.0 - p
    if spec.cooldown_shape == "cos":
        return 0.5 * (1.0 + math.cos(math.pi * p))
    return 1.0 - math.sqrt(p)
