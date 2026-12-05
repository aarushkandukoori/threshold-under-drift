"""Third follow-up: SCS-style segment boundaries as the reset points of the evidence window.

The false-alarm rule (raise_on_false_alarms) counts alarms and returned labels only since the
latest reset point, and drops confirmations from before it. The second follow-up took those
points from the change test flag_changes(). Here they come from the online SCS-style segmenter
(thresholds.scs_boundaries: the segmentation inside scs_style, with its settings of 16 November,
100 recent points and 0.75 segment SDs, never tuned), placed two ways:
  since last SCS boundary              reset where the segmenter starts the new segment
  since last SCS boundary, LS split    reset at the least-squares split of the scores since
                                       the previous reset (the split APCA uses)
Both see past scores only, never labels. A confirmed false positive is still the only thing
that can raise the cap.

Same streams, seeds, delay and capacity settings and grading as run_confirmations.py. The
since-last-change version and the fixed threshold run again in the same jobs, as a check
against the saved fix_runs*.csv and explicit_runs*.csv.

Writes to results/:
  segment_runs.csv           Part A: every delay and capacity setting (Isolation Forest, seeds
                             0-9), the reference setting (kNN seeds 0-9, both detectors on
                             seeds 10-29)
  segment_raise_log.csv      one row per raise of the cap by the two new versions (Part A)
  segment_explicit_runs.csv  Part B: explicit confirmations only, at the reference setting
  segment_boundaries.csv     every reset point of the three reset rules, seeds 0-29
  segment_trace_two_anomalies_seed5.csv   thresholds over time for one run (figure 13)
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from streams import T
from thresholds import fixed, Q, scs_boundaries
from feedback import draw_delays, draw_outcomes, flag_changes, raise_on_false_alarms
from run_feedback import settings, REF
from run_confirmations import STREAMS, FS, GS, FP_RULE, grade, describe_raise, stream_scores

RES = os.path.join(os.path.dirname(__file__), "..", "results")
SEEDS = list(range(10))
FRESH = list(range(10, 30))
VERSIONS = {                     # version of the false-alarm rule -> reset rule
    FP_RULE + ", since last change": "flag",
    FP_RULE + ", since last SCS boundary": "scs",
    FP_RULE + ", since last SCS boundary, LS split": "scs-split",
}


def resets(cal, s):
    """last[t] and the list of reset points for each reset rule."""
    out = {}
    last, flags = flag_changes(cal, s)
    out["flag"] = (last, [dict(known_from=f, reset=st) for f, st in flags])
    for key, place in (("scs", "window"), ("scs-split", "split")):
        last, sw = scs_boundaries(cal, s, place=place)
        out[key] = (last, [dict(known_from=k, reset=r, segment_start=st, segment=g, reopened=int(re))
                           for k, st, r, g, re in sw])
    return out


def after_anomaly(name, i):
    """True for a raise triggered by a confirmation of a point right after the (first) anomaly."""
    return ((name == "sustained anomaly" and i >= 5000)
            or (name == "two anomalies" and 5000 <= i < 6000))


def job(args):
    name, seed, det_name = args
    kind, ramp, cal, s, y = stream_scores(name, seed, det_name)
    rs = resets(cal, s)
    base = dict(stream=name, seed=seed, detector=det_name)
    bounds = [dict(base, reset_rule=key, **b) for key, (_, lst) in rs.items() for b in lst]
    for key, (_, lst) in rs.items():
        if not lst:
            bounds.append(dict(base, reset_rule=key))      # a run with no reset point
    rows, raises, brows, trace = [], [], [], None
    fx = float(np.quantile(cal, Q))
    rows.append(dict(base, policy="fixed", labels="none", **grade(kind, ramp, fixed(cal, s), y)))

    # Part A: every delay and capacity setting for Isolation Forest on seeds 0-9
    ref = tuple(REF.values())
    todo = settings() if (det_name == "iforest" and seed in SEEDS) else [ref]
    for (m, sh, c) in todo:
        d = draw_delays(seed, len(s), m, sh)
        cfg = dict(base, median=m, shape=sh, capacity=c if c else 100)
        outs = {}
        for pol, key in VERSIONS.items():
            log = []
            o = raise_on_false_alarms(cal, s, y, d, c, changes=rs[key][0], info=True, log=log)
            outs[pol] = o
            n_after = sum(after_anomaly(name, ev["i"]) for ev in log)
            if key != "flag":
                for ev in log:
                    raises.append(dict(cfg, policy=pol,
                                       **describe_raise(ev, name, o["alarms"], o["checked"], y)))
            cap_6000 = max([fx] + [ev["cap_after"] for ev in log if ev["t"] < 6000])
            rows.append(dict(cfg, policy=pol, n_raised=o["raised"], n_raised_after_anomaly=n_after,
                             n_checked=int(o["checked"].sum()), cap_over_fixed_at_6000=cap_6000 - fx,
                             n_resets=len(rs[key][1]), **grade(kind, ramp, o["alarms"], y)))
        if name == "two anomalies" and seed == 5 and det_name == "iforest" and (m, sh, c) == ref:
            trace = pd.DataFrame({"t": np.arange(T), "score": s, "y": y, "fixed": np.full(T, fx),
                                  "last_change": rs["flag"][0], "last_scs": rs["scs"][0],
                                  "last_scs_split": rs["scs-split"][0],
                                  "thr_change": outs[FP_RULE + ", since last change"]["thr"],
                                  "thr_scs": outs[FP_RULE + ", since last SCS boundary"]["thr"],
                                  "thr_scs_split":
                                      outs[FP_RULE + ", since last SCS boundary, LS split"]["thr"]})

    # Part B: explicit confirmations only, at the reference setting
    m, sh, c = ref
    d = draw_delays(seed, len(s), m, sh)
    for g in GS:
        for f in FS:
            ex = draw_outcomes(seed, y, f, g)
            for pol, key in VERSIONS.items():
                log = []
                o = raise_on_false_alarms(cal, s, y, d, c, explicit=ex, changes=rs[key][0],
                                          info=True, log=log)
                ck = o["checked"]
                brows.append(dict(base, median=m, shape=sh, capacity=c, policy=pol,
                                  reading="explicit only", explicit_fp=f, explicit_inc=g,
                                  n_raised=o["raised"],
                                  n_raised_after_anomaly=sum(after_anomaly(name, ev["i"]) for ev in log),
                                  n_checked=int(ck.sum()), n_explicit=int((ck & ex).sum()),
                                  n_explicit_fp=int((ck & ex & (y == 0)).sum()),
                                  **grade(kind, ramp, o["alarms"], y)))
    return rows, raises, brows, bounds, trace


def main():
    os.makedirs(RES, exist_ok=True)
    t0 = time.time()
    jobs = [(n, sd, det) for sd in SEEDS + FRESH for det in ("iforest", "knn") for n in STREAMS]
    rows, raises, brows, bounds = [], [], [], []
    with Pool(int(os.environ.get("WORKERS", "3"))) as pool:
        for k, (r, rz, b, bd, tr) in enumerate(pool.imap(job, jobs)):
            rows += r
            raises += rz
            brows += b
            bounds += bd
            if tr is not None:
                tr.to_csv(os.path.join(RES, "segment_trace_two_anomalies_seed5.csv"), index=False,
                          float_format="%.6g")
            if (k + 1) % 30 == 0:
                print(f"{k + 1}/{len(jobs)} jobs ({time.time() - t0:.0f}s)", flush=True)
    for name, data in (("segment_runs", rows), ("segment_raise_log", raises),
                       ("segment_explicit_runs", brows), ("segment_boundaries", bounds)):
        pd.DataFrame(data).to_csv(os.path.join(RES, f"{name}.csv"), index=False, float_format="%.6g")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
