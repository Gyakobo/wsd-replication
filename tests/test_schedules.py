import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from schedules import ScheduleSpec, cooldown_start, factor  # noqa: E402


def test_warmup_is_shared():
    specs = [ScheduleSpec("cosine", 1000, 100), ScheduleSpec("constant", 1000, 100),
             ScheduleSpec("wsd", 1000, 100, cooldown_frac=0.2, cooldown_shape="linear")]
    for t in range(100):
        vals = {factor(t, s) for s in specs}
        assert len(vals) == 1
    assert factor(99, specs[0]) == 1.0


def test_cosine_endpoints():
    s = ScheduleSpec("cosine", 1000, 100, final_ratio=0.1)
    assert factor(100, s) == pytest.approx(1.0)
    assert factor(1000, s) == pytest.approx(0.1)
    assert factor(550, s) == pytest.approx(0.55)          # halfway: mean of 1 and 0.1
    s0 = ScheduleSpec("cosine", 1000, 100, final_ratio=0.0)
    assert factor(1000, s0) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("shape", ["linear", "sqrt"])
@pytest.mark.parametrize("frac", [0.05, 0.1, 0.2, 0.4, 0.6])
def test_wsd_equals_constant_before_cooldown(shape, frac):
    w = ScheduleSpec("wsd", 12000, 300, cooldown_frac=frac, cooldown_shape=shape)
    c = ScheduleSpec("constant", 19200, 300)
    cs = cooldown_start(w)
    assert cs == 12000 - round(frac * 12000)
    for t in list(range(0, cs, 37)) + [cs - 1]:
        assert factor(t, w) == factor(t, c)
    assert factor(cs, w) == 1.0                              # cooldown starts at the peak
    assert factor(11999, w) < 0.05 if shape == "linear" else factor(11999, w) < 0.25
    # monotone non-increasing during the cooldown
    vals = [factor(t, w) for t in range(cs, 12000)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))


def test_sqrt_below_linear_during_cooldown():
    lin = ScheduleSpec("wsd", 1000, 100, cooldown_frac=0.2, cooldown_shape="linear")
    sq = ScheduleSpec("wsd", 1000, 100, cooldown_frac=0.2, cooldown_shape="sqrt")
    for t in range(801, 1000):
        assert factor(t, sq) < factor(t, lin)
    assert factor(900, sq) == pytest.approx(1 - math.sqrt(0.5))


def test_cooldown_starts_used_by_configs():
    # the trunk in configs/2_main.yaml saves exactly these steps
    starts = {cooldown_start(ScheduleSpec("wsd", L, 300, cooldown_frac=0.2)) for L in (3000, 6000, 12000, 24000)}
    starts |= {cooldown_start(ScheduleSpec("wsd", 12000, 300, cooldown_frac=f)) for f in (0.05, 0.1, 0.4, 0.6)}
    assert starts == {2400, 4800, 7200, 9600, 10800, 11400, 19200}


def test_bad_specs():
    with pytest.raises(ValueError):
        ScheduleSpec("step")
    with pytest.raises(ValueError):
        ScheduleSpec("wsd", 1000, 900, cooldown_frac=0.2)   # cooldown before warmup ends
    with pytest.raises(ValueError):
        ScheduleSpec("wsd", 1000, 100, cooldown_shape="cubic")
