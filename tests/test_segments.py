"""Tests for the third follow-up: SCS-style segment boundaries as reset points."""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from thresholds import scs_style, scs_boundaries
from feedback import (draw_delays, draw_outcomes, flag_changes, raise_on_false_alarms,
                      reset_points)
from streams import synthetic
from detectors import DETECTORS

rng = np.random.default_rng(3)
CAL = rng.normal(size=1000)


def step(n_before=2000, n_after=2000, jump=2.0):
    return np.r_[rng.normal(size=n_before), rng.normal(size=n_after) + jump]


def block_stream():
    """2,000 points, a 1,000-point block shifted up by 3 (labeled anomalous), 2,000 back."""
    s = np.r_[rng.normal(size=2000), rng.normal(size=1000) + 3.0, rng.normal(size=2000)]
    y = (rng.random(len(s)) < 0.02).astype(int)
    s[y == 1] += 4.0
    y[2000:3000] = 1
    return s, y


def test_boundaries_are_the_switches_of_scs_style():
    """Same segmenter: the switches logged inside scs_style are the boundaries, and logging
    them changes none of its alarms."""
    st = synthetic("repeat", 5)
    det = DETECTORS["iforest"](5).fit(st["fit"])
    streams = [(CAL, step()), (CAL, block_stream()[0]),
               (det.score(st["cal"]), det.score(st["X"]))]
    for cal, s in streams:
        log = []
        a = scs_style(cal, s, log=log)
        assert np.array_equal(a, scs_style(cal, s))
        _, sw = scs_boundaries(cal, s)
        assert len(log) > 0
        assert [(k, st_, g, re) for k, st_, _, g, re in sw] == log
        assert all(r == st_ for _, st_, r, _, _ in sw)       # window placement = segment start


def test_boundaries_are_past_only():
    s = step()
    for place in ("window", "split"):
        a, _ = scs_boundaries(CAL, s, place=place)
        for k in (1500, 2030, 2500):
            s2 = s.copy()
            s2[k:] += rng.normal(size=len(s) - k) * 3.0
            b, _ = scs_boundaries(CAL, s2, place=place)
            assert np.array_equal(a[:k + 1], b[:k + 1]), (place, k)


def test_boundaries_find_a_step_and_stay_quiet_without_one():
    s = step()
    _, sw = scs_boundaries(CAL, s)
    known, seg_start, reset, _, reopened = sw[0]
    assert 2000 < known <= 2100 and not reopened
    assert reset == known - 100 and reset < 2000              # the window starts before the step
    _, sw2 = scs_boundaries(CAL, s, place="split")
    assert sw2[0][0] == known and abs(sw2[0][2] - 2000) <= 10
    assert all(k > 2000 for k, *_ in sw)
    for place in ("window", "split"):
        last, sw = scs_boundaries(CAL, rng.normal(size=20_000), place=place)
        assert sw == [] and not last.any()


def test_reset_rules_by_name():
    s, y = block_stream()
    d = draw_delays(0, len(s), 100, "heavy")
    for how, last in (("flag", flag_changes(CAL, s)[0]), ("scs", scs_boundaries(CAL, s)[0]),
                      ("scs-split", scs_boundaries(CAL, s, place="split")[0])):
        assert np.array_equal(reset_points(CAL, s, how), last)
        assert np.array_equal(raise_on_false_alarms(CAL, s, y, d, 5, changes=how),
                              raise_on_false_alarms(CAL, s, y, d, 5, changes=last))
    assert np.array_equal(raise_on_false_alarms(CAL, s, y, d, 5),
                          raise_on_false_alarms(CAL, s, y, d, 5, changes="flag"))
    with pytest.raises(ValueError):
        reset_points(CAL, s, "segments")


def test_ambiguous_closures_are_never_looked_at_with_segment_resets():
    s, y = block_stream()
    d = draw_delays(0, len(s), 100, "heavy")
    ex = draw_outcomes(0, y, 0.5, 0.5)
    y2 = np.where(ex, y, 1 - y)
    for how in ("scs", "scs-split"):
        assert np.array_equal(raise_on_false_alarms(CAL, s, y, d, 5, explicit=ex, changes=how),
                              raise_on_false_alarms(CAL, s, y2, d, 5, explicit=ex, changes=how))


def test_window_start_lets_the_anomaly_back_in_and_the_split_does_not():
    """Seed 5, sustained anomaly, reference setting. The segmenter starts the segment after
    the anomaly inside the anomaly, so the anomaly's alarms count again and the cap goes up
    right after it. With the reset at the least-squares split, it does not."""
    st = synthetic("sustained", 5)
    det = DETECTORS["iforest"](5).fit(st["fit"])
    cal, s, y = det.score(st["cal"]), det.score(st["X"]), st["y"]
    end_win = [r for _, _, r, _, _ in scs_boundaries(cal, s)[1] if abs(r - 5000) < 200]
    end_spl = [r for _, _, r, _, _ in scs_boundaries(cal, s, place="split")[1]
               if abs(r - 5000) < 200]
    assert len(end_win) == 1 and end_win[0] < 5000
    assert len(end_spl) == 1 and abs(end_spl[0] - 5000) <= 10
    d = draw_delays(5, len(s), 100, "heavy")
    win, spl = [], []
    raise_on_false_alarms(cal, s, y, d, 5, changes="scs", log=win)
    raise_on_false_alarms(cal, s, y, d, 5, changes="scs-split", log=spl)
    assert any(ev["i"] >= 5000 and ev["lo"] < 5000 for ev in win)
    assert not any(ev["i"] >= 5000 for ev in spl)
