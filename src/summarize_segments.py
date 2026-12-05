"""Turn the third follow-up's runs into summary tables and figure 13.

Reads results/segment_runs.csv, segment_raise_log.csv, segment_explicit_runs.csv and
segment_boundaries.csv, plus the second follow-up's fix_runs*.csv and explicit_runs*.csv (for
the version of 24 November, which was not run again). Writes:
  segment_check.csv               the since-last-change version and the fixed threshold, run
                                  again, against the saved rows (should all match)
  summary_segment_boundaries.csv  where each reset rule put its reset points (30 seeds)
  summary_segments_ref.csv        every version at the reference setting
  summary_segments_settings.csv   the versions at every delay and capacity setting
  summary_segments_explicit.csv   explicit confirmations only, by share confirmed
  summary_segment_raises.csv      where the raises right after the anomaly came from
  fig13_segment_resets (.pdf and .png)
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from summarize_confirmations import metrics, is_ref, SAVE, REF

RES = os.path.join(os.path.dirname(__file__), "..", "results")
FP = "raise on confirmed false alarms"
OLD = FP                                           # version of 24 November (saved rows)
CHG = FP + ", since last change"
SCS = FP + ", since last SCS boundary"
SPL = FP + ", since last SCS boundary, LS split"
VERSIONS = [OLD, CHG, SCS, SPL]
SHORT = {OLD: "24 Nov rule", CHG: "since last change", SCS: "since last SCS boundary",
         SPL: "SCS boundary, LS split"}
RULE_OF = {CHG: "flag", SCS: "scs", SPL: "scs-split"}
TRUE = {"sudden": [2000], "sustained anomaly": [4000, 5000],
        "two anomalies": [4000, 5000, 6000, 7000]}
KEYS = ["stream", "seed", "detector", "policy", "median", "shape", "capacity"]
EKEYS = ["stream", "seed", "detector", "policy", "reading", "explicit_fp", "explicit_inc"]
COLS = ["n_raised", "n_raised_after_anomaly", "n_checked", "cap_over_fixed_at_6000", "fa", "recall",
        "fa_pre", "fa_first500", "recover", "fa_post", "recall_post", "missed", "fa_after_block",
        "recall_after_block", "missed2", "fa_between", "recall_between", "fa_drift", "recall_drift",
        "fa_after"]
ECOLS = ["n_raised", "n_checked", "n_explicit", "n_explicit_fp"] + COLS[4:]


def read(name):
    return pd.read_csv(os.path.join(RES, name))


def same(a, b):
    a, b = a.astype(float), b.astype(float)
    return bool(((a == b) | (a.isna() & b.isna())).all())


def check(seg, saved, sex, ssaved):
    """The rows run again must equal the saved ones, column by column."""
    out = []
    for pol, cols in ((CHG, COLS), ("fixed", COLS[4:])):
        a = seg[seg.policy == pol]
        keys = KEYS if pol == CHG else ["stream", "seed", "detector", "policy"]
        b = saved[saved.policy == pol]
        m = a.merge(b, on=keys, suffixes=("", "_saved"))
        bad = [c for c in cols if c in a and c + "_saved" in m and not same(m[c], m[c + "_saved"])]
        out.append(dict(part="A", policy=pol, rows_run_again=len(a), rows_matched=len(m),
                        columns_differing=" ".join(bad)))
    a = sex[sex.policy == CHG]
    m = a.merge(ssaved[(ssaved.policy == CHG) & (ssaved.reading == "explicit only")], on=EKEYS,
                suffixes=("", "_saved"))
    bad = [c for c in ECOLS if c + "_saved" in m and not same(m[c], m[c + "_saved"])]
    out.append(dict(part="B", policy=CHG, rows_run_again=len(a), rows_matched=len(m),
                    columns_differing=" ".join(bad)))
    return pd.DataFrame(out)


def boundary_summary(bd):
    out = []
    for (stream, det, rule), g in bd.groupby(["stream", "detector", "reset_rule"], sort=False):
        f = g.dropna(subset=["reset"])
        per_run = f.groupby("seed").size().reindex(sorted(bd.seed.unique()), fill_value=0)
        r = dict(stream=stream, detector=det, reset_rule=rule, runs=len(per_run),
                 resets_min=int(per_run.min()), resets_median=float(per_run.median()),
                 resets_max=int(per_run.max()), runs_without=int((per_run == 0).sum()))
        cps = TRUE.get(stream)
        if cps and len(f):
            near = np.array([min(cps, key=lambda c: abs(st - c)) for st in f.reset])
            off = f.reset.to_numpy() - near
            lag = f.known_from.to_numpy() - near
            r.update(runs_one_per_change=int((per_run == len(cps)).sum()),
                     offset_median=float(np.median(off)), offset_min=int(off.min()),
                     offset_max=int(off.max()), abs_offset_median=float(np.median(np.abs(off))),
                     share_before_change=float((off < 0).mean()),
                     lag_median=float(np.median(lag)), lag_max=int(lag.max()))
            if stream == "sustained anomaly":           # the reset at the anomaly's end
                e = off[near == 5000]
                r.update(end_resets=len(e), end_offset_median=float(np.median(e)),
                         end_offset_min=int(e.min()), end_offset_max=int(e.max()),
                         end_inside_anomaly=int((e < 0).sum()))
        out.append(r)
    return pd.DataFrame(out)


def raise_counts(runs, fixed_rows):
    """Over all 19 settings x 10 seeds (Isolation Forest): runs with a raise right after the
    anomaly, runs with a raise and no anomaly, and runs where the second anomaly was missed at
    exactly the fixed threshold's rate."""
    fx2 = fixed_rows[fixed_rows.stream == "two anomalies"].set_index("seed").missed2
    out = []
    for pol in VERSIONS:
        d = runs[runs.policy == pol]
        sb, co, two = (d[d.stream == s] for s in ("sustained anomaly", "no shift", "two anomalies"))
        out.append(dict(policy=pol, runs=len(sb),
                        runs_raised_after_anomaly=int((sb.n_raised_after_anomaly > 0).sum()),
                        seeds_raised_after_anomaly=" ".join(
                            str(x) for x in sorted(sb[sb.n_raised_after_anomaly > 0].seed.unique())),
                        runs_raised_no_shift=int((co.n_raised > 0).sum()),
                        seeds_raised_no_shift=" ".join(
                            str(x) for x in sorted(co[co.n_raised > 0].seed.unique())),
                        runs_raised_before_second=int((two.n_raised_after_anomaly > 0).sum()),
                        runs_second_missed_as_fixed=int(
                            np.isclose(two.missed2.to_numpy(), fx2.loc[two.seed].to_numpy()).sum()),
                        runs_missed_as_fixed=int(np.isclose(
                            sb.missed.to_numpy(),
                            fixed_rows[fixed_rows.stream == "sustained anomaly"].set_index("seed")
                            .missed.loc[sb.seed].to_numpy()).sum())))
    return pd.DataFrame(out)


def raise_sources(rz):
    """Raises right after the sustained anomaly (Isolation Forest, every setting, seeds 0-9):
    where the evidence window started and how much of it was the anomaly's."""
    out = []
    for pol in (SCS, SPL):
        a = rz[(rz.policy == pol) & (rz.stream == "sustained anomaly") & (rz.detector == "iforest")
               & (rz.i >= 5000) & (rz.seed < 10)]
        r = dict(policy=pol, raises_after_anomaly=len(a))
        if len(a):
            share = a.alarms_earlier / a.alarms
            r.update(window_start_minus_end_median=float((a.window_start - 5000).median()),
                     window_start_minus_end_min=int((a.window_start - 5000).min()),
                     window_start_minus_end_max=int((a.window_start - 5000).max()),
                     window_inside_anomaly=int((a.window_start < 5000).sum()),
                     alarms_from_anomaly_share_median=float(share.median()),
                     checked_share_anomaly_alarms_median=float(a.checked_share_earlier.median()),
                     est_median=float(a.est.median()),
                     true_fa_window_median=float(a.true_fa_window.median()),
                     raises_with_after_anomaly_evidence_only=int(a.raise_same_part.sum()),
                     seeds=" ".join(str(x) for x in sorted(a.seed.unique())))
        out.append(r)
    return pd.DataFrame(out)


def main():
    seg = read("segment_runs.csv")
    sex = read("segment_explicit_runs.csv")
    rz = read("segment_raise_log.csv")
    bd = read("segment_boundaries.csv")
    saved = pd.concat([read("fix_runs.csv"), read("fix_runs_fresh.csv")], ignore_index=True)
    ssaved = pd.concat([read("explicit_runs.csv"), read("explicit_runs_fresh.csv")],
                       ignore_index=True)

    chk = check(seg, saved, sex, ssaved)
    chk.to_csv(os.path.join(RES, "segment_check.csv"), index=False)
    print(chk.to_string(index=False))

    # all rows: the saved 24 November version + everything run again here
    old = saved[saved.policy == OLD]
    allrows = pd.concat([seg, old], ignore_index=True)
    main_seeds, fresh_seeds = allrows.seed < 10, allrows.seed >= 10

    boundary_summary(bd).round(4).to_csv(os.path.join(RES, "summary_segment_boundaries.csv"),
                                         index=False)

    ref = []
    for part, mask in (("seeds 0-9", main_seeds), ("seeds 10-29", fresh_seeds)):
        for det in ("iforest", "knn"):
            d = allrows[mask & (allrows.detector == det) & is_ref(allrows)]
            ref += [metrics(d, p, dict(seeds=part, detector=det)) for p in ["fixed"] + VERSIONS]
    ref = pd.DataFrame(ref)
    runs = allrows[main_seeds & (allrows.detector == "iforest") & allrows.policy.isin(VERSIONS)]
    fixed_rows = allrows[main_seeds & (allrows.detector == "iforest") & (allrows.policy == "fixed")]
    counts = raise_counts(runs, fixed_rows)
    ref = ref.merge(counts.drop(columns=["runs"]).add_suffix("_all_settings")
                    .rename(columns={"policy_all_settings": "policy"}), on="policy", how="left")
    ref.round(4).to_csv(os.path.join(RES, "summary_segments_ref.csv"), index=False)
    print(counts.to_string(index=False))

    sets = []
    for (m, sh, c), grp in runs.groupby(["median", "shape", "capacity"]):
        for p in VERSIONS:
            sets.append(metrics(grp, p, dict(median=m, shape=sh, capacity=c)))
    pd.DataFrame(sets).round(4).to_csv(os.path.join(RES, "summary_segments_settings.csv"),
                                       index=False)

    old_ex = ssaved[(ssaved.policy == OLD) & (ssaved.reading == "explicit only")]
    ex_all = pd.concat([sex, old_ex], ignore_index=True)
    exs = []
    for part, lo, hi in (("seeds 0-9", 0, 10), ("seeds 10-29", 10, 30)):
        for det in ("iforest", "knn"):
            sel = ex_all[(ex_all.detector == det) & (ex_all.seed >= lo) & (ex_all.seed < hi)]
            for (p, f, g), grp in sel.groupby(["policy", "explicit_fp", "explicit_inc"], sort=False):
                r = metrics(grp, p, dict(seeds=part, detector=det, explicit_fp=f, explicit_inc=g))
                sb = grp[grp.stream == "sustained anomaly"]
                if "n_raised_after_anomaly" in sb and sb.n_raised_after_anomaly.notna().any():
                    r["runs_raised_after_anomaly"] = int((sb.n_raised_after_anomaly > 0).sum())
                    r["runs_raised_no_shift"] = int(
                        (grp[grp.stream == "no shift"].n_raised > 0).sum())
                exs.append(r)
    exs = pd.DataFrame(exs)
    exs.round(4).to_csv(os.path.join(RES, "summary_segments_explicit.csv"), index=False)

    src = raise_sources(rz)
    src.round(4).to_csv(os.path.join(RES, "summary_segment_raises.csv"), index=False)
    print(src.to_string(index=False))

    figure(ref, counts, exs, bd)
    print("summaries and figure 13 written")


def figure(ref, counts, exs, bd):
    blue, orange, verm, green, gray = "#0072B2", "#E69F00", "#D55E00", "#009E73", "#7F7F7F"
    col = {OLD: blue, CHG: orange, SCS: verm, SPL: green}
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.62, wspace=0.55)

    # (a) one run: thresholds over time on the two-anomaly stream, seed 5
    a = fig.add_subplot(gs[0, :])
    tr = read("segment_trace_two_anomalies_seed5.csv")
    tr = tr[(tr.t >= 3500) & (tr.t < 7500)]
    for lo, hi in ((4000, 5000), (6000, 7000)):
        a.axvspan(lo, hi, color="#F2F2F2", lw=0)
    a.scatter(tr.t, tr.score, s=1.0, color="#BBBBBB", rasterized=True, label="scores")
    a.plot(tr.t, tr.fixed, color="black", ls=":", lw=1, label="fixed")
    a.plot(tr.t, tr.thr_change, color=orange, lw=1.4, ls="--", label=SHORT[CHG])
    a.plot(tr.t, tr.thr_scs, color=verm, lw=1.1, label=SHORT[SCS])
    a.plot(tr.t, tr.thr_scs_split, color=green, lw=1.1, ls="-.", label=SHORT[SPL])
    bottom = tr.score.min() - 0.012
    for colname, c, mk, dy in (("last_change", orange, "^", 0.0), ("last_scs", verm, "v", -0.012),
                               ("last_scs_split", green, "o", -0.024)):
        starts = tr[colname][tr[colname].diff().fillna(0) != 0].unique()
        for x in starts:
            if 3500 <= x < 7500:
                a.plot([x], [bottom + dy], marker=mk, color=c, ms=3.5, clip_on=False)
    top = tr.score.max() + 0.02
    a.text(4500, top, "anomaly 1", ha="center", va="top", fontsize=7.5)
    a.text(6500, top, "anomaly 2", ha="center", va="top", fontsize=7.5)
    a.set_ylim(bottom - 0.03, top + 0.005)
    a.set_xlim(3500, 7500)
    a.set_xlabel("Time (points); markers at the bottom = reset points, same colors", fontsize=7.5)
    a.set_ylabel("Isolation Forest score\nand threshold", fontsize=7.5)
    a.set_title("(a) One run, two identical anomalies (seed 5, reference setting)", fontsize=8,
                loc="left")
    a.legend(fontsize=6.6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=5,
             markerscale=4)

    # (b) runs with a raise of the cap
    a = fig.add_subplot(gs[1, 0])
    c = counts.set_index("policy")
    yk = np.arange(len(VERSIONS))
    aft = [int(c.loc[p, "runs_raised_after_anomaly"]) for p in VERSIONS]
    non = [int(c.loc[p, "runs_raised_no_shift"]) for p in VERSIONS]
    cols = [col[p] for p in VERSIONS]
    a.barh(yk - 0.2, aft, height=0.38, color=cols, label="right after the anomaly")
    a.barh(yk + 0.2, non, height=0.38, color="white", edgecolor=cols, hatch="////", lw=0.8,
           label="stream with no anomaly")
    for k in range(len(VERSIONS)):
        a.text(aft[k] + 2, k - 0.2, str(aft[k]), va="center", fontsize=6.5)
        a.text(non[k] + 2, k + 0.2, str(non[k]), va="center", fontsize=6.5)
    a.set_yticks(yk, [SHORT[p].replace("since last SCS boundary", "SCS boundary") for p in VERSIONS],
                 fontsize=6.8)
    a.invert_yaxis()
    a.set_xlim(0, max(aft + non) * 1.25 + 5)
    a.set_xlabel(f"Runs where the cap went up, of {int(c.loc[CHG, 'runs'])}\n"
                 "solid - right after the anomaly\nhatched - stream with no anomaly", fontsize=7)
    a.set_title("(b) Runs with a raise", fontsize=8, loc="left")

    # (c) where the reset after the anomaly lands
    a = fig.add_subplot(gs[1, 1])
    e = bd[(bd.stream == "sustained anomaly")].dropna(subset=["reset"]).copy()
    e = e[(e.reset - 5000).abs() < 300]
    n_runs = e[e.reset_rule == "flag"][["seed", "detector"]].drop_duplicates().shape[0]
    bins = np.arange(-110, 31, 5)
    for rule, p, ls_ in (("flag", CHG, "--"), ("scs", SCS, "-"), ("scs-split", SPL, "-.")):
        v = (e[e.reset_rule == rule].reset - 5000).clip(-110, 30)
        a.hist(v, bins=bins, histtype="step", color=col[p], lw=1.2, ls=ls_, label=SHORT[p])
    a.axvline(0, color="black", lw=0.8, ls=":")
    a.set_xlabel(f"Reset point minus t = 5,000, where\nthe anomaly ends (points, {n_runs} runs)",
                 fontsize=7)
    a.set_ylabel("Runs", fontsize=7)
    a.set_title("(c) Reset at the anomaly's end", fontsize=8, loc="left")
    a.text(-105, a.get_ylim()[1] * 0.93, "inside the\nanomaly", fontsize=6.3, va="top")

    # (d) recovery after a real shift vs explicit confirmations
    a = fig.add_subplot(gs[1, 2])
    q0 = exs[(exs.seeds == "seeds 0-9") & (exs.detector == "iforest") & (exs.explicit_inc == 1.0)]
    for p, ls_ in ((OLD, "-"), (CHG, "--"), (SCS, "-"), (SPL, "-.")):
        q = q0[q0.policy == p].sort_values("explicit_fp")
        yv = np.where(q.recover_never == q.n_seeds, np.nan, q.recover)
        a.plot(q.explicit_fp, yv, color=col[p], ls=ls_, marker="o", ms=2.2, lw=1.0, label=SHORT[p])
    a.set_yscale("log")
    a.set_yticks([300, 500, 1000, 2000], ["300", "500", "1000", "2000"])
    a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_xticks([0.1, 0.25, 0.5, 0.75, 1.0], ["0.1", "", "0.5", "", "1"])
    a.set_xlabel("Share of false positives\nexplicitly confirmed", fontsize=7)
    a.set_ylabel("Points to recover\nafter a real shift", fontsize=7)
    a.set_title("(d) Recovery", fontsize=8, loc="left")
    a.legend([a.lines[0]], [SHORT[OLD]], fontsize=6.3, frameon=False, loc="upper right")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(RES, f"fig13_segment_resets.{ext}"), bbox_inches="tight", **SAVE)
    plt.close(fig)


if __name__ == "__main__":
    main()
