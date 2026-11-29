"""Every number, table and data figure of the TCBB manuscript, generated from the saved result files.

    python scripts/make_paper_assets.py            (reads Experiments/, writes Tables/ and Figures/)

Tables/numbers.tex defines one LaTeX macro per in-text number; Reproducibility/provenance.csv records, for each
macro, table and figure, the file it came from.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "study"
EX, TAB, FIG = REV / "Experiments", REV / "Tables", REV / "Figures"

NAMES = {
    "fixed_delay": "Fixed delay", "fixed_delay_f1rule": "Fixed delay, F1 rule",
    "fixed_delay_history": "Fixed delay, history posterior",
    "fixed_delay_history_f1rule": "Fixed delay, history posterior, F1 rule",
    "raw_confidence_threshold": "Raw confidence threshold",
    "calibrated_confidence_threshold": "Calibrated confidence threshold", "patience": "Patience (stable label)",
    "calibrated_threshold_f1rule": "Threshold, F1 rule", "balanced_reward_stopping": "State model, balanced reward",
    "uniform_reward_stopping": "State model, uniform reward", "tabular_f1_stopping": "State model, F1 utility",
    "history_accuracy_stopping": "History regression, accuracy (primary)",
    "history_accuracy_stopping_ridge": "History regression, accuracy, ridge",
    "history_f1_stopping": "History regression, F1 utility",
    "history_f1_stopping_ridge": "History regression, F1 utility, ridge",
    "history_f1_stopping_historypost": "History regression, F1, history posterior"}
ORDER = list(NAMES)
STYLE = {"fixed_delay": ("#2a78d6", "o", "-", "Fixed delay"),
         "calibrated_confidence_threshold": ("#eb6834", "s", "--", "Calibrated threshold"),
         "uniform_reward_stopping": ("#1baf7a", "^", ":", "State model, uniform"),
         "history_accuracy_stopping": ("#4a3aa7", "D", "-.", "History regression (primary)")}
BUDGET_METHODS = list(STYLE)

macros, provenance = {}, []


def macro(name, value, source, fmt="{:.3f}"):
    macros[name] = fmt.format(value) if not isinstance(value, str) else value
    provenance.append({"item": "\\" + name, "value": macros[name], "source": str(source.relative_to(ROOT))})


def table(name, spec, header, rows, source):
    body = "\n".join(" & ".join(r) + r"\\" for r in rows)
    (TAB / f"{name}.tex").write_text(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header}\\\\\n\\midrule\n{body}\n"
                                     "\\bottomrule\n\\end{tabular}\n")
    provenance.append({"item": f"table {name}", "value": f"{len(rows)} rows", "source": str(source)})


def signed(x, d=3):
    return f"${x:+.{d}f}$"


def mouse_tables():
    dev_a = EX / "Proposed_Method/dev_mouse/budgets.csv"
    dev = pd.concat([pd.read_csv(dev_a), pd.read_csv(EX / "Proposed_Method/dev_mouse_extra/budgets.csv")])
    results = {s: pd.read_csv(EX / f"Independent_Validation/{s}/results.csv") for s in ("task2", "task1_test")}
    rows = []
    for m in ORDER:
        d = dev[(dev.method == m) & (dev.budget_frames == 3)].iloc[0]
        t = results["task2"][(results["task2"].method == m) & (results["task2"].budget_frames == 3)].iloc[0]
        u = results["task1_test"][(results["task1_test"].method == m) & (results["task1_test"].budget_frames == 3)].iloc[0]
        rows.append([NAMES[m], f"{d.macro_f1:.3f}", f"{d.mean_s:.3f}", f"{t.macro_f1:.3f}", f"{t.mean_s:.3f}",
                     f"{t.p90_s:.2f}", f"{u.macro_f1:.3f}", f"{u.mean_s:.3f}"])
    table("all_methods", "@{}lrrrrrrr@{}",
          r"& \multicolumn{2}{c}{Development} & \multicolumn{3}{c}{Task 2 (locked)} & \multicolumn{2}{c}{Task 1 test}\\"
          "\n" r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(l){7-8}" "\n"
          r"Method & F1 & Delay & F1 & Delay & P90 & F1 & Delay", rows, "Independent_Validation/*/results.csv")
    short = {"history_accuracy_stopping": "devPrimary", "calibrated_confidence_threshold": "devThreshold",
             "fixed_delay": "devFixed", "history_f1_stopping": "devHistFone", "fixed_delay_f1rule": "devFixedFone",
             "history_accuracy_stopping_ridge": "devRidge", "fixed_delay_history": "devFixedHist",
             "uniform_reward_stopping": "devUniform"}
    for m, key in short.items():
        d = dev[(dev.method == m) & (dev.budget_frames == 3)].iloc[0]
        macro(key, d.macro_f1, dev_a)
        macro(key + "Delay", d.mean_s, dev_a)
    for s, tag in (("task2", "two"), ("task1_test", "one")):
        path = EX / f"Independent_Validation/{s}/primary.json"
        j = json.loads(path.read_text())
        macro(tag + "Videos", str(j["videos"]), path)
        macro(tag + "Frames", f"{j['frames']:,}".replace(",", "{,}"), path)
        for c, name in zip(j["primary_comparisons"], ("Thr", "Fix")):
            macro(f"{tag}{name}Diff", c["difference"], path, "{:+.4f}")
            macro(f"{tag}{name}Lo", c["ci_low"], path, "{:+.4f}")
            macro(f"{tag}{name}Hi", c["ci_high"], path, "{:+.4f}")
            macro(f"{tag}{name}P", c["p_holm"], path, "{:.4f}")
        for m, key in (("history_accuracy_stopping", "Primary"), ("calibrated_confidence_threshold", "Threshold"),
                       ("fixed_delay", "Fixed"), ("uniform_reward_stopping", "Uniform"),
                       ("history_f1_stopping", "HistFone")):
            r = results[s][(results[s].method == m) & (results[s].budget_frames == 3)].iloc[0]
            macro(f"{tag}{key}", r.macro_f1, EX / f"Independent_Validation/{s}/results.csv")
            macro(f"{tag}{key}Delay", r.mean_s, EX / f"Independent_Validation/{s}/results.csv")
    # primary comparisons table
    rows = []
    for s, label in (("task2", "Task 2"), ("task1_test", "Task 1 test")):
        j = json.loads((EX / f"Independent_Validation/{s}/primary.json").read_text())
        for c, other in zip(j["primary_comparisons"], ("Calibrated threshold", "Fixed 3 frames")):
            rows.append([label, other, signed(c["difference"], 4), f"$[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]$",
                         f"{c['p_holm']:.4f}"])
    table("primary", "@{}llrlr@{}", r"Set & Comparator & $\Delta F_1$ & 95\% interval & Holm $p$", rows,
          "Independent_Validation/*/primary.json")
    # budgets, Task 2
    r = results["task2"]
    rows = []
    for m in BUDGET_METHODS:
        for b in (1, 2, 3, 6, 10):
            q = r[(r.method == m) & (r.budget_frames == b)]
            if len(q):
                q = q.iloc[0]
                rows.append([NAMES[m], str(b), f"{q.mean_s:.3f}", f"{q.p90_s:.3f}", f"{q.p95_s:.3f}", f"{q.macro_f1:.3f}"])
    table("budgets", "@{}lrrrrr@{}", "Method & Budget & Mean (s) & P90 & P95 & F1", rows,
          "Independent_Validation/task2/results.csv")
    sec = pd.read_csv(EX / "Independent_Validation/task2/secondary_comparisons.csv")
    q = sec[(sec.method == "history_accuracy_stopping") & (sec.budget_frames == 3)
            & (sec.versus == "uniform_reward_stopping|3")].iloc[0]
    for k, v in (("uniDiff", q.difference), ("uniLo", q.ci_low), ("uniHi", q.ci_high)):
        macro(k, v, EX / "Independent_Validation/task2/secondary_comparisons.csv", "{:+.4f}")
    per = pd.read_csv(EX / "Independent_Validation/task2/per_video.csv").pivot(index="video", columns="method", values="macro_f1")
    for other, key in (("calibrated_confidence_threshold|3", "Thr"), ("fixed_delay|3", "Fix")):
        macro(f"videosBetter{key}", str(int((per["history_accuracy_stopping|3"] > per[other]).sum())),
              EX / "Independent_Validation/task2/per_video.csv")
    ann = pd.read_csv(EX / "Independent_Validation/task2/per_annotator.csv")
    rows = []
    for a, g in ann.groupby("annotator"):
        v = g.set_index("method")
        rows.append([a.replace("annotator", "Annotator "), str(int(v.videos.iloc[0])),
                     *(f"{v.loc[k, 'macro_f1']:.3f}" for k in ("fixed_delay|3", "calibrated_confidence_threshold|3",
                                                              "history_accuracy_stopping|3"))])
    table("annotators", "@{}lrrrr@{}", "Annotator & Videos & Fixed & Threshold & Primary", rows,
          "Independent_Validation/task2/per_annotator.csv")
    # delay-matched check from the measured curves
    curve = pd.read_csv(EX / "Independent_Validation/task2/curve.csv")
    delay = float(macros["twoPrimaryDelay"])
    full = pd.read_csv(EX / "Independent_Validation/task2/results.csv")
    exact = full[(full.method == "history_accuracy_stopping") & (full.budget_frames == 3)].iloc[0]
    q = curve[curve.method == "calibrated_confidence_threshold"].sort_values("mean_s")
    matched = float(np.interp(exact.mean_s, q.mean_s, q.macro_f1))
    macro("twoThrMatchedDiff", exact.macro_f1 - matched, EX / "Independent_Validation/task2/curve.csv", "{:+.4f}")
    macro("twoDelayExcessMs", 1000 * (exact.mean_s - full[(full.method == "calibrated_confidence_threshold")
          & (full.budget_frames == 3)].mean_s.iloc[0]), EX / "Independent_Validation/task2/results.csv", "{:.0f}")
    # figure: F1 against delay
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.5))
    for ax, s, title in zip(axes, ("task2", "task1_test"), ("Task 2 (locked, 77 videos)", "Task 1 test (19 videos)")):
        c = pd.read_csv(EX / f"Independent_Validation/{s}/curve.csv")
        for m, (color, marker, line, label) in STYLE.items():
            g = c[c.method == m].sort_values("mean_s")
            if m == "fixed_delay":
                ax.plot(g.mean_s, g.macro_f1, color=color, marker=marker, linestyle=line, linewidth=1.4, markersize=4, label=label)
            else:
                ax.plot(g.mean_s, g.macro_f1, color=color, linestyle=line, linewidth=1.4, label=label)
                p = results[s][(results[s].method == m) & (results[s].budget_frames == 3)].iloc[0]
                ax.plot(p.mean_s, p.macro_f1, color=color, marker=marker, markersize=5, linestyle="none")
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Mean nominal observation delay (s)")
        ax.set_xlim(-0.01, 0.55)
        ax.grid(axis="y", alpha=0.25, linewidth=0.5)
        lo = min(c[c.method.isin(STYLE) & (c.mean_s <= 0.55)].groupby("method").macro_f1.quantile(0.05))
        ax.set_ylim(lo - 0.004, None)
    axes[0].set_ylabel("Class-averaged F1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(FIG / "pareto.pdf")
    plt.close(fig)
    provenance.append({"item": "figure pareto", "value": "", "source": "Independent_Validation/*/curve.csv"})


def behaviour_assets():
    path = EX / "Statistical_Analysis/behaviour_specific.csv"
    b = pd.read_csv(path)
    methods = BUDGET_METHODS
    short = {"fixed_delay": "Fixed", "calibrated_confidence_threshold": "Threshold",
             "uniform_reward_stopping": "State, uniform", "history_accuracy_stopping": "Primary"}
    rows = []
    for cls in ("attack", "investigation", "mount", "other"):
        for m in methods:
            r = b[(b["class"] == cls) & (b.method == m)].iloc[0]
            onset = "--" if cls == "other" else f"{r.median_s_onset_to_first_correct_label:.3f}"
            found = "--" if cls == "other" else f"{r.bouts_with_any_correct_frame:.3f}"
            rows.append([cls.capitalize() if m == methods[0] else "", short[m], f"{r.precision:.3f}", f"{r.recall:.3f}",
                         f"{r.f1:.3f}", f"{r.mean_delay_s:.3f}", f"{r.p90_delay_s:.2f}", f"{r.share_immediate:.2f}",
                         f"{r.share_maximum:.2f}", found, onset])
    table("behaviour", "@{}llrrrrrrrrr@{}",
          "Class & Policy & Prec. & Rec. & F1 & Delay & P90 & At 0 & At max & Bouts found & Onset (s)", rows, path.name)
    rows = []
    for cls in ("attack", "investigation", "mount"):
        for m in methods:
            r = b[(b["class"] == cls) & (b.method == m)].iloc[0]
            rows.append([cls.capitalize() if m == methods[0] else "", short[m],
                         *(f"{r[f'recall_{p}']:.3f}" for p in ("onset", "middle", "offset")),
                         *(f"{r[f'mean_delay_s_{p}']:.3f}" for p in ("onset", "middle", "offset"))])
    table("phases", "@{}llrrrrrr@{}", "Class & Policy & Rec. onset & middle & offset & Delay onset & middle & offset",
          rows, path.name)
    for cls, tag in (("attack", "att"), ("mount", "mnt")):
        for m, key in (("fixed_delay", "Fix"), ("calibrated_confidence_threshold", "Thr"), ("history_accuracy_stopping", "Pri")):
            r = b[(b["class"] == cls) & (b.method == m)].iloc[0]
            macro(f"{tag}Delay{key}", r.mean_delay_s, path)
            macro(f"{tag}Onset{key}", r.median_s_onset_to_first_correct_label, path)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.3))
    classes = ["attack", "investigation", "mount"]
    for ax, col, ylabel, cl in ((axes[0], "mean_delay_s", "Mean delay on true frames (s)", classes + ["other"]),
                                (axes[1], "median_s_onset_to_first_correct_label", "Median onset to first\ncorrect label (s)", classes)):
        x = np.arange(len(cl))
        for i, m in enumerate(methods):
            v = [b[(b["class"] == c) & (b.method == m)][col].iloc[0] for c in cl]
            ax.bar(x + (i - 1.5) * 0.2, v, width=0.18, color=STYLE[m][0], label=STYLE[m][3],
                   hatch=["", "///", "...", "xx"][i], edgecolor="white", linewidth=0.4)
        ax.set_xticks(x, [c.capitalize() for c in cl])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(FIG / "behaviour.pdf")
    plt.close(fig)
    provenance.append({"item": "figure behaviour", "value": "", "source": path.name})


def calibration_assets():
    path = EX / "Calibration/calibration.csv"
    c = pd.read_csv(path)
    a = c[c.scope == "all_frames"]
    rows = []
    for d in (0, 3, 6, 10, 15, 31):
        g = a[a.delay_frames == d].set_index("scores")
        rows.append([str(d), *(f"{g.loc[k, m]:.3f}" for m in ("ece", "brier", "nll") for k in ("raw", "temperature"))])
    table("calibration_all", "@{}rrrrrrr@{}",
          "Delay & ECE raw & scaled & Brier raw & scaled & NLL raw & scaled", rows, path.name)
    rows = []
    # reach groups of the THRESHOLD policy depend on past confidences only, as the accuracy bound's condition requires
    reach = c[(c.scope == "reach") & (c.method == "calibrated_confidence_threshold") & (c.budget_frames == 3)].sort_values("delay_frames")
    for _, r in reach.iterrows():
        rows.append([str(int(r.delay_frames)), f"{int(r.frames):,}", f"{r.accuracy:.3f}", f"{r.mean_confidence:.3f}",
                     signed(r.gap), f"$[{r.gap_ci_low:+.3f}, {r.gap_ci_high:+.3f}]$"])
    table("calibration_reach", "@{}rrrrrl@{}",
          "Delay & Frames reaching & Accuracy & Confidence & Gap & 95\\% interval", rows, path.name)
    worst = reach[(reach.delay_frames < 31) & (reach.delay_frames > 0)].gap
    macro("gapReachMin", -worst.max(), path)
    macro("gapReachMax", -worst.min(), path)
    macro("gapNeeded", -worst.min(), path)
    r = c[(c.scope == "early") & (c.method == "calibrated_confidence_threshold") & (c.budget_frames == 3)].iloc[0]
    macro("earlyThrAcc", r.accuracy, path)
    macro("eceRawZero", a[(a.delay_frames == 0) & (a.scores == "raw")].ece.iloc[0], path)
    macro("eceScaledZero", a[(a.delay_frames == 0) & (a.scores == "temperature")].ece.iloc[0], path)
    spath = EX / "Calibration/uncertainty_signals.csv"
    s = pd.read_csv(spath)
    names = {"one_minus_max_probability": "1 $-$ maximum probability", "entropy": "Entropy",
             "one_minus_margin": "1 $-$ margin", "seed_disagreement": "Seed disagreement",
             "variance_across_seeds": "Variance across seeds", "fitted_gain_to_6_frames": "Fitted gain regressor"}
    table("signals", "@{}lrr@{}", "Signal at delay 0 & AUC gain vs. rest & AUC gain vs. loss",
          [[names[r.signal], f"{r.auc_gain_vs_rest:.3f}", f"{r.auc_gain_vs_loss:.3f}"] for r in s.itertuples()], spath.name)
    macro("aucGainLossFit", s.set_index("signal").loc["fitted_gain_to_6_frames", "auc_gain_vs_loss"], spath)
    macro("aucGainLossBest", s[s.signal != "fitted_gain_to_6_frames"].auc_gain_vs_loss.max(), spath)
    spath = EX / "Statistical_Analysis/per_seed.csv"
    s = pd.read_csv(spath)
    rows = [[str(seed), *(f"{g.set_index('method').loc[m, 'macro_f1']:.3f} ({g.set_index('method').loc[m, 'mean_s']:.3f})"
                          for m in ("fixed_delay", "calibrated_confidence_threshold", "history_accuracy_stopping"))]
            for seed, g in s.groupby("seed")]
    table("seeds", "@{}rrrr@{}", "Seed & Fixed & Threshold & Primary", rows, spath.name)


def fly_assets():
    folds = {"Aggression": ["fights_fold3", "fights_fold2", "fights_fold5"], "Courtship": ["courtship_foldA", "courtship_foldB"]}
    data = {f: pd.read_csv(EX / f"Baselines/fly_causal/{f}/budgets.csv") for fs in folds.values() for f in fs}
    methods = ["fixed_delay", "calibrated_confidence_threshold", "balanced_reward_stopping", "uniform_reward_stopping",
               "history_accuracy_stopping", "history_f1_stopping"]
    rows = []
    for m in methods:
        cells = [NAMES[m].replace(" (primary)", "")]
        for task, fs in folds.items():
            v = pd.concat([data[f][(data[f].method == m) & (data[f].budget_frames == 3)] for f in fs])
            cells += [f"{v.macro_f1.mean():.3f}", f"{v.mean_s.mean():.3f}"]
            key = {"fixed_delay": "Fix", "calibrated_confidence_threshold": "Thr", "history_accuracy_stopping": "Pri"}.get(m)
            if key:
                macro(f"fly{task[:3]}{key}", v.macro_f1.mean(), EX / f"Baselines/fly_causal/{fs[0]}/budgets.csv")
        rows.append(cells)
    table("fly", "@{}lrrrr@{}", r"& \multicolumn{2}{c}{Aggression} & \multicolumn{2}{c}{Courtship}\\"
          "\n" r"Method & F1 & Delay & F1 & Delay", rows, "Baselines/fly_causal/*/budgets.csv")
    rows = []
    for task, fs in folds.items():
        for f in fs:
            g = data[f][data[f].budget_frames == 3].set_index("method")
            rows.append([f"{task} {f.split('fold')[1]}", signed(g.loc["history_accuracy_stopping", "macro_f1"] - g.loc["calibrated_confidence_threshold", "macro_f1"]),
                         signed(g.loc["history_accuracy_stopping", "macro_f1"] - g.loc["fixed_delay", "macro_f1"])])
    table("fly_folds", "@{}lrr@{}", r"Fold & Primary $-$ threshold & Primary $-$ fixed", rows, "Baselines/fly_causal")
    # fixed-delay scores: original versus causal preprocessing (validation sets also used for epoch selection)
    old = pd.read_csv(ROOT / "outputs/paper/lookahead/results.csv")
    new = pd.read_csv(ROOT / "outputs/causal/lookahead/results.csv")
    cols = {"fights": ["lunge_f1", "wing_threat_f1", "tussle_f1", "hold_f1"],
            "courtship": ["wing_extension_f1", "circle_f1", "copul_attempt_f1", "copulation_f1"]}
    rows = []
    for d in (0, 3, 6, 10, 15, 31):
        cells = [str(d)]
        for task, cs in cols.items():
            for t in (old, new):
                cells.append(f"{t[(t.data == task) & (t.look == d)][cs].mean(axis=1).mean():.3f}")
        rows.append(cells)
    table("fly_causal_change", "@{}rrrrr@{}",
          r"& \multicolumn{2}{c}{Aggression} & \multicolumn{2}{c}{Courtship}\\" "\n" "Delay & Original & Causal & Original & Causal",
          rows, "outputs/{paper,causal}/lookahead/results.csv")


def audit_assets():
    path = EX / "Causal_Preprocessing/mouse_causal_audit_by_session.csv"
    a = pd.read_csv(path).groupby("set").sum(numeric_only=True)
    labels = {"task1_train": "Task 1 train", "task1_validation": "Task 1 development", "task1_test": "Task 1 test",
              "task2_train": "Task 2 (train file)", "task2_test": "Task 2 (test file)"}
    table("audit_mouse", "@{}lrrrrr@{}", "Set & Keypoint rows & Filled & Stuck, original & Stuck, causal & Usability differs",
          [[v, *(f"{int(a.loc[k, c]):,}" for c in ("rows", "imputed_original", "frozen_original", "frozen_causal", "usable_differs"))]
           for k, v in labels.items()], path.name)
    macro("auditRows", f"{int(a.rows.sum()):,}".replace(",", "{,}"), path)
    macro("taskTwoDiffRows", str(int(a.loc[["task2_train", "task2_test"], "usable_differs"].sum())), path)
    path = EX / "Causal_Preprocessing/causal_feature_equality.csv"
    f = pd.read_csv(path)
    mouse, fly = f[f.data == "mouse"], f[f.data == "fly"]
    macro("mouseEqualFrames", f"{int(mouse.frames.sum()):,}".replace(",", "{,}"), path)
    assert mouse.frames_differ.sum() == 0
    macro("flyDiffShare", 100 * fly.frames_differ.sum() / fly.frames.sum(), path, "{:.1f}")
    macro("flyFilledShare", 100 * fly.imputed_rows_original.sum() / fly.pose_rows.sum(), path, "{:.2f}")


def runtime_assets():
    path = EX / "Runtime_Benchmarks/runtime_benchmarks.csv"
    r = pd.read_csv(path).set_index("component")
    items = [("pose_network", "Pose network (GPU)"), ("causal_features_180_frame_buffer", "Causal features, 180-frame buffer"),
             ("one_network", "One delay network"), ("one_ensemble_of_3", "One delay setting (3 networks)"),
             ("all_6_settings_18_networks", "All 6 settings (18 networks)"),
             ("loop:history_accuracy_stopping:policy_only", "Primary policy only"),
             ("loop:fixed_delay_3_frames:networks_and_policy", "Networks + policy: fixed"),
             ("loop:calibrated_confidence_threshold:networks_and_policy", "Networks + policy: threshold"),
             ("loop:history_accuracy_stopping:networks_and_policy", "Networks + policy: primary"),
             ("total_processing:fixed_delay_3_frames", "Total per frame: fixed"),
             ("total_processing:calibrated_confidence_threshold", "Total per frame: threshold"),
             ("total_processing:history_accuracy_stopping", "Total per frame: primary")]
    table("runtime", "@{}lrrrrr@{}", "Component (ms per frame) & Mean & Median & SD & P95 & P99",
          [[label, *(f"{r.loc[k, c]:.2f}" for c in ("mean_ms", "median_ms", "sd_ms", "p95_ms", "p99_ms"))] for k, label in items], path.name)
    for k, key in (("pose_network", "msPose"), ("causal_features_180_frame_buffer", "msFeatures"),
                   ("total_processing:fixed_delay_3_frames", "msTotalFix"),
                   ("total_processing:calibrated_confidence_threshold", "msTotalThr"),
                   ("total_processing:history_accuracy_stopping", "msTotalPri")):
        macro(key, r.loc[k, "mean_ms"], path, "{:.1f}")
    macro("fpsPrimary", r.loc["total_processing:history_accuracy_stopping", "frames_per_second"], path, "{:.1f}")
    cpath = EX / "Runtime_Benchmarks/stream_check.json"
    c = json.loads(cpath.read_text())
    macro("settingsPerFramePri", c["history_accuracy_stopping:mean_settings_evaluated_per_frame"], cpath, "{:.2f}")


def robustness_assets():
    path = EX / "Robustness/adaptive_robustness.csv"
    if not path.is_file():
        return
    r = pd.read_csv(path)
    expected = 1 + 5 * 3 * 3 + 2 * 3 * 3 + 3 * 3 * 3
    got = len(r[["kind", "level", "seed", "preprocessing"]].drop_duplicates())
    if got != expected:
        print(f"robustness incomplete: {got} of {expected} conditions")
        return
    kinds = [("noise", "Coordinate noise (px SD)"), ("correlated_noise", "Correlated noise (px SD)"),
             ("dropout", "Keypoint dropout"), ("gaps", "Whole-animal gaps"), ("frame_loss", "Frame loss")]
    clean = r[r.kind == "none"].set_index("method")
    rows = []
    fig, axes = plt.subplots(2, 5, figsize=(7.1, 3.2), sharex="col")
    for col, (kind, title) in enumerate(kinds):
        g = r[(r.kind == kind) & (r.preprocessing == "causal")]
        for m, (color, marker, line, label) in STYLE.items():
            q = g[g.method == m].groupby("level")[["macro_f1", "mean_s"]].agg(["mean", "std"])
            x = [0, *q.index]
            for ax, metric in ((axes[0, col], "macro_f1"), (axes[1, col], "mean_s")):
                y = [clean.loc[m, metric], *q[(metric, "mean")]]
                ax.errorbar(x, y, yerr=[0, *q[(metric, "std")]], color=color, marker=marker, linestyle=line,
                            linewidth=1.1, markersize=3, label=label, capsize=1.5)
        axes[0, col].set_title(title, fontsize=6.5)
        axes[0, col].tick_params(labelsize=6)
        axes[1, col].tick_params(labelsize=6)
        for level in sorted(g.level.unique()):
            cells = [title, f"{level:g}"]
            for m in BUDGET_METHODS:
                q = g[(g.level == level) & (g.method == m)]
                cells.append(f"{q.macro_f1.mean():.3f} ({q.mean_s.mean():.3f})")
            rows.append(cells)
    axes[0, 0].set_ylabel("F1", fontsize=7)
    axes[1, 0].set_ylabel("Mean delay (s)", fontsize=7)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.4)
    fig.savefig(FIG / "robustness.pdf")
    plt.close(fig)
    table("robustness", "@{}llrrrr@{}", "Perturbation & Level & Fixed & Threshold & State, uniform & Primary", rows, path.name)
    macro("robClean", clean.loc["history_accuracy_stopping", "macro_f1"], path)
    for kind, level, key in (("noise", 5, "robNoiseFive"), ("noise", 10, "robNoiseTen"), ("dropout", 0.2, "robDrop"),
                             ("dropout", 0.4, "robDropHigh"), ("gaps", 0.2, "robGap"), ("frame_loss", 0.2, "robFrame")):
        q = r[(r.kind == kind) & (r.level == level) & (r.preprocessing == "causal")].groupby("method").macro_f1.mean()
        macro(key + "Pri", q["history_accuracy_stopping"], path)
        macro(key + "Thr", q["calibrated_confidence_threshold"], path)


def replication_assets():
    path = EX / "HAR_Replication/results.csv"
    r = pd.read_csv(path).set_index("method")
    names = {"fixed_delay": "Fixed 0.1\\,s", "boosted_fixed_delay": "Fixed 0.1\\,s, boosted history",
             "patience": "Patience", "raw_confidence_threshold": "Raw threshold",
             "calibrated_confidence_threshold": "Calibrated threshold", "uniform_reward_stopping": "State model, uniform",
             "history_accuracy_stopping_ridge": "History regression, ridge", "calimera_style": "CALIMERA-style",
             "economy_gamma_style": "ECONOMY-style", "history_accuracy_stopping": "History regression (primary)"}
    table("har", "@{}lrrrrrr@{}",
          "Policy & F1 & Mean delay & Delay, transitions & Delay, others & Bouts found & Onset latency",
          [[names[k], f"{r.loc[k, 'macro_f1']:.3f}", f"{r.loc[k, 'mean_s']:.3f}", f"{r.loc[k, 'mean_s_transition']:.3f}",
            f"{r.loc[k, 'mean_s_other']:.3f}", f"{r.loc[k, 'bouts_found']:.3f}", f"{r.loc[k, 'median_onset_latency_s']:.2f}"]
           for k in names], path.name)
    for m, key in (("history_accuracy_stopping", "Pri"), ("calibrated_confidence_threshold", "Thr"), ("fixed_delay", "Fix")):
        for col, tag, fmt in (("macro_f1", "F", "{:.3f}"), ("mean_s", "Delay", "{:.3f}"), ("mean_s_transition", "DelayTr", "{:.3f}"),
                              ("mean_s_other", "DelayOther", "{:.3f}"), ("median_onset_latency_s", "Onset", "{:.2f}"),
                              ("bouts_found", "Found", "{:.3f}")):
            macro(f"har{tag}{key}", r.loc[m, col], path, fmt)
    path = EX / "HAR_Replication/primary.json"
    j = json.loads(path.read_text())
    for m, key in (("history_accuracy_stopping", "Pri"), ("fixed_delay", "Fix")):
        macro(f"harAcc{key}", r.loc[m, "accuracy"], path)
        macro(f"harPninety{key}", r.loc[m, "p90_s"], path, "{:.2f}")
        macro(f"harTrF{key}", r.loc[m, "transition_f1"], path)
    cpath = EX / "HAR_Replication/common_bouts.json"
    c = json.loads(cpath.read_text())["history_accuracy_stopping"]
    macro("commonBouts", str(c["found_by_both"]), cpath)
    for key, value, fmt in (("commonLater", 100 * c["share_later"], "{:.0f}"), ("commonEarlier", 100 * c["share_earlier"], "{:.0f}"),
                            ("commonPaired", c["median_paired_difference"], "{:.2f}"),
                            ("commonPri", c["median_latency_policy"], "{:.2f}"), ("commonFix", c["median_latency_fixed"], "{:.2f}"),
                            ("withinPri", 100 * c["share_detected_within_0.2s_policy"], "{:.0f}"),
                            ("withinFix", 100 * c["share_detected_within_0.2s_fixed"], "{:.0f}")):
        macro(key, value, cpath, fmt)
    apath = EX / "HAR_Replication/all_fixed_delays.csv"
    a = pd.read_csv(apath)
    table("har_fixed", "@{}rrrrr@{}", "Fixed delay (s) & Macro F1 & Transition F1 & Bouts found & Onset latency (s)",
          [[f"{q.delay_s:.2f}", f"{q.macro_f1:.3f}", f"{q.transition_f1:.3f}", f"{q.bouts_found:.3f}",
            f"{q.median_onset_latency_s:.2f}"] for q in a.itertuples()], apath.name)
    macro("bestFixedF", a.macro_f1.max(), apath)
    macro("fixedHalfOnset", a[np.isclose(a.delay_s, 0.5)].median_onset_latency_s.iloc[0], apath, "{:.2f}")
    spath = EX / "HAR_Replication/per_subject_summary.json"
    ps = json.loads(spath.read_text())
    for h, key in (("H1", "One"), ("H2", "Two"), ("H3", "Three"), ("H4", "Four")):
        macro(f"subj{key}", str(ps[h]["subjects_positive"]), spath)
        macro(f"flip{key}", ps[h]["exact_sign_flip_p_two_sided"], spath, "{:.3f}")
    fpath = EX / "HAR_Replication/false_alarms.csv"
    fa = pd.read_csv(fpath).set_index("method")
    for m, key in (("history_accuracy_stopping", "Pri"), ("fixed_delay", "Fix")):
        macro(f"falseRuns{key}", f"{int(fa.loc[m, 'false_runs']):,}".replace(",", "{,}"), fpath)
        macro(f"falseLong{key}", str(int(fa.loc[m, "false_runs_of_at_least_0.2s"])), fpath)
        macro(f"trPrec{key}", fa.loc[m, "transition_sample_precision"], fpath)
    table("har_false", "@{}lrrrrr@{}", "Policy & Predicted transition runs & False runs & False runs $\\ge$0.2\\,s & Precision & Recall",
          [[{"fixed_delay": "Fixed 0.1\\,s", "calibrated_confidence_threshold": "Calibrated threshold",
             "history_accuracy_stopping": "History regression"}[m], str(int(q.predicted_transition_runs)), str(int(q.false_runs)),
            str(int(q["false_runs_of_at_least_0.2s"])), f"{q.transition_sample_precision:.3f}", f"{q.transition_sample_recall:.3f}"]
           for m, q in fa.iterrows()], fpath.name)
    pv = pd.read_csv(EX / "HAR_Replication/per_subject_contrasts.csv")
    table("har_subjects", "@{}rrrrr@{}", "Subject & H1 & H2 & H3 (s) & H4 (s)",
          [[str(int(q.subject)), signed(q.H1), signed(q.H2), signed(q.H3, 2), signed(q.H4, 2)] for q in pv.itertuples()],
          "per_subject_contrasts.csv")
    macro("harSamples", f"{j['samples']:,}".replace(",", "{,}"), path)
    macro("harBouts", str(int(r.loc["fixed_delay", "transition_bouts"])), path)
    rows = []
    for fam, keys in (("family_a", ("harAOne", "harATwo")), ("family_b", ("harBOne", "harBTwo"))):
        for t, key in zip(j[fam], keys):
            macro(key, t["difference"], path, "{:+.3f}")
            macro(key + "Lo", t["ci_low"], path, "{:+.3f}")
            macro(key + "Hi", t["ci_high"], path, "{:+.3f}")
            macro(key + "P", t["p_holm"], path, "{:.4f}" if t["p_holm"] < 0.01 else "{:.3f}")
            rows.append([t["test"].replace(" - ", " $-$ "), signed(t["difference"]),
                         f"$[{t['ci_low']:+.3f}, {t['ci_high']:+.3f}]$", f"{t['p_holm']:.4f}"])
    table("har_tests", "@{}lrlr@{}", r"Pre-specified test & Difference & 95\% interval & Holm $p$", rows, "HAR_Replication/primary.json")
    share = (r.loc["history_accuracy_stopping", "mean_s"] - r.loc["history_accuracy_stopping", "mean_s_other"]) / (
        r.loc["history_accuracy_stopping", "mean_s_transition"] - r.loc["history_accuracy_stopping", "mean_s_other"])
    macro("harTransShare", 100 * share, EX / "HAR_Replication/results.csv", "{:.1f}")
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    order = ["fixed_delay", "calibrated_confidence_threshold", "uniform_reward_stopping", "history_accuracy_stopping"]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.2))
    x = np.arange(len(order))
    colors = [STYLE[m][0] for m in order]
    short = ["Fixed", "Thresh.", "State", "History"]
    axes[0].bar(x, r.loc[order, "macro_f1"], color=colors)
    axes[0].set_ylim(0.74, 0.80)
    axes[0].set_title("Macro F1 (axis starts at 0.74)", fontsize=7.5)
    for ax, cols, title in ((axes[1], ("mean_s", "mean_s_transition"), "Observation delay (s)"),):
        ax.bar(x - 0.19, r.loc[order, cols[0]], width=0.36, color=colors, label="all samples")
        ax.bar(x + 0.19, r.loc[order, cols[1]], width=0.36, color="white", edgecolor=colors, hatch="////", label="transitions")
        ax.set_title(title, fontsize=7.5)
        ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, handlelength=1.4)
    axes[2].bar(x, r.loc[order, "median_onset_latency_s"], color=colors)
    axes[2].set_title("Median transition onset latency (s)", fontsize=7.5)
    for ax in axes:
        ax.set_xticks(x, short, fontsize=6.5)
        ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "hidden_activity.pdf")
    plt.close(fig)
    provenance.append({"item": "figure hidden_activity", "value": "", "source": "HAR_Replication/results.csv"})


def posthoc_assets():
    path = EX / "Baselines/posthoc_early_classification/results.csv"
    r = pd.read_csv(path)
    for m, key in (("calimera_style", "cal"), ("economy_gamma_style", "eco")):
        for s, tag in (("task2", "Two"), ("task1_test", "One")):
            q = r[(r.method == m) & (r.set == s) & (r.budget_frames == 3)].iloc[0]
            macro(f"{key}{tag}", q.macro_f1, path)
            macro(f"{key}{tag}Delay", q.mean_s, path)
    cpath = EX / "Baselines/posthoc_early_classification/comparisons.csv"
    bpath = EX / "Baselines/posthoc_boosted_fixed/boosted_fixed_comparisons.csv"
    rows = []
    label = {"history_accuracy_stopping - calimera_style": "CALIMERA-style",
             "history_accuracy_stopping - economy_gamma_style": "ECONOMY-style",
             "history_accuracy_stopping - boosted fixed 3": "Fixed 0.1\\,s, boosted history"}
    for frame, source in ((pd.read_csv(cpath), cpath), (pd.read_csv(bpath), bpath)):
        for q in frame.itertuples():
            if q.comparison in label:
                tag = "Two" if q.set == "task2" else "One"
                key = {"CALIMERA-style": "cal", "ECONOMY-style": "eco"}.get(label[q.comparison], "boost")
                macro(f"{key}{tag}Diff", q.difference, source, "{:+.4f}")
                rows.append(["Task 2" if tag == "Two" else "Task 1 test", label[q.comparison], signed(q.difference, 4),
                             f"$[{q.ci_low:+.4f}, {q.ci_high:+.4f}]$"])
    rows.sort(key=lambda z: (z[0] != "Task 2", z[1]))
    table("posthoc", "@{}llrl@{}", r"Set & Primary minus & $\Delta F_1$ & 95\% interval", rows, "Baselines/posthoc_*")
    bfix = pd.read_csv(EX / "Baselines/posthoc_boosted_fixed/boosted_fixed.csv")
    q = bfix[(bfix.set == "task2") & (bfix.delay_frames == 3)].iloc[0]
    macro("boostTwo", q.macro_f1, EX / "Baselines/posthoc_boosted_fixed/boosted_fixed.csv")
    path = EX / "Robustness/adaptive_robustness.csv"
    r = pd.read_csv(path)
    for kind, level, key in (("dropout", 0.05, "holdDropLow"), ("dropout", 0.2, "holdDropMid"), ("dropout", 0.4, "holdDropHigh"),
                             ("frame_loss", 0.2, "holdFrame"), ("gaps", 0.2, "holdGap")):
        q = r[(r.kind == kind) & (r.level == level) & (r.method == "history_accuracy_stopping")].groupby("preprocessing").macro_f1.mean()
        for mode, tag in (("causal", "None"), ("causal_hold", "Hold"), ("original", "Orig")):
            if mode in q:
                macro(f"{key}{tag}", q[mode], path)
    rows = []
    for kind, title in (("dropout", "Keypoint dropout"), ("gaps", "Whole-animal gaps"), ("frame_loss", "Frame loss")):
        for level in sorted(r[r.kind == kind].level.unique()):
            q = r[(r.kind == kind) & (r.level == level) & (r.method == "history_accuracy_stopping")].groupby("preprocessing").macro_f1.mean()
            rows.append([title, f"{level:g}", *(f"{q[m]:.3f}" if m in q else "--" for m in ("original", "causal", "causal_hold"))])
    table("robustness_prep", "@{}llrrr@{}", "Perturbation & Level & Original (looks ahead) & No fill & Past-only hold", rows, path.name)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    for step in (mouse_tables, behaviour_assets, calibration_assets, fly_assets, audit_assets, runtime_assets, robustness_assets, posthoc_assets, replication_assets):
        step()
    (TAB / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    out = REV / "Reproducibility/provenance.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item", "value", "source"])
        w.writeheader()
        w.writerows(provenance)
    print(f"{len(macros)} macros, {len(list(TAB.glob('*.tex'))) - 1} tables, {len(list(FIG.glob('*.pdf')))} figures")


if __name__ == "__main__":
    main()
