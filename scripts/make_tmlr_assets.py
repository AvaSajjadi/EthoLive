"""Tables, figure and number macros added for the merged TMLR manuscript, generated from saved results.

    python scripts/fixed_delay_causal.py
    python scripts/posthoc_random_mixture.py
    python scripts/make_tmlr_assets.py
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
OUT = ROOT / "study/paper_assets"
FIXED = ROOT / "results/paper/fixed_delay_causal"
MIX = ROOT / "results/paper/random_mixture/summary.json"
SYN = ROOT / "outputs/paper/synthetic_lag/results.csv"

plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42})
STYLE = {"mouse": ("#2a78d6", "o", "Mouse"), "fights": ("#eb6834", "s", "Fly aggression"),
         "courtship": ("#1baf7a", "^", "Fly courtship")}
LOOKS = (0, 3, 6, 10, 15, 31)
macros, provenance = {}, []


def pretty(name):
    return name.replace("copul_attempt", "attempted copulation").replace("_", " ")


def macro(name, value, source):
    macros[name] = value
    provenance.append(("\\" + name, value, str(Path(source).relative_to(ROOT))))


def table(name, spec, header, rows, source):
    body = "\n".join(" & ".join(r) + r"\\" for r in rows)
    (OUT / f"Tables/{name}.tex").write_text(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header}\\\\\n\\midrule\n{body}\n"
                                            "\\bottomrule\n\\end{tabular}\n")
    provenance.append((f"table {name}", f"{len(rows)} rows", str(Path(source).relative_to(ROOT))))


def fixed_delay():
    t = pd.read_csv(FIXED / "summary.csv")
    stats = json.loads((FIXED / "stats.json").read_text())
    syn = pd.read_csv(SYN)
    rows = [[pretty(r.behavior), "mouse" if r.data == "mouse" else "fly",
             "1042" if r.median_bout_s > 100 else f"{r.median_bout_s:.2f}"] + [f"{r[f'K{k}']:.3f}" for k in LOOKS]
            for _, r in t.iterrows()]
    table("fixed_ladder", "@{}llr" + "r" * 6 + "@{}",
          r"Behavior & Animal & Bout (s) & 0 & 3 & 6 & 10 & 15 & 31", rows, FIXED / "summary.csv")
    for key, tag in (("all_K6", "rhoAll"), ("fly_only_K6", "rhoFly"), ("all_K31", "rhoCentre"), ("all_K3", "rhoThree"),
                     ("all_K10", "rhoTen"), ("all_K15", "rhoFifteen")):
        macro(tag, f"{stats[key]['rho']:.2f}", FIXED / "stats.json")
        macro(tag + "P", f"{stats[key]['p']:.3f}", FIXED / "stats.json")
    lunge = t.set_index("behavior").loc["lunge"]
    macro("lungeZero", f"{lunge.K0:.2f}", FIXED / "summary.csv")
    macro("lungeThree", f"{lunge.K3:.2f}", FIXED / "summary.csv")
    macro("lungeGain", f"{lunge.gain_K6:.2f}", FIXED / "summary.csv")
    macro("synMax", f"{syn.gain_K6.max():.2f}", SYN)
    gains = t[[f"gain_K{k}" for k in LOOKS[1:]]]
    macro("nonMono", str(int(sum((np.diff([r[f'K{k}'] for k in LOOKS]) < 0).any() for _, r in t.iterrows()))),
          FIXED / "summary.csv")

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.35), gridspec_kw={"width_ratios": [1, 1.15]})
    delay = np.array(LOOKS) / 30.0
    for name, color in (("lunge", "#eb6834"), ("copul_attempt", "#1baf7a"), ("circle", "#4a3aa7"),
                        ("wing_threat", "#888888"), ("attack", "#2a78d6")):
        r = t.set_index("behavior").loc[name]
        a.plot(delay, [r[f"K{k}"] for k in LOOKS], marker=".", color=color, label=pretty(name))
    a.set_xlabel("observation delay (s)"), a.set_ylabel("F1"), a.set_ylim(0.25, 1.08)
    a.legend(frameon=False, fontsize=6, ncol=2, loc="upper right")
    a.set_title("(a) selected behaviors", fontsize=8)
    for data, (color, marker, label) in STYLE.items():
        part = t[(t.data == data) & (t.median_bout_s < 100)]
        b.scatter(part.median_bout_s, part.gain_K6, color=color, marker=marker, s=18, label=label, zorder=3)
    for shape, line in zip(("geometric", "erlang4", "mixture"), ("-", "--", ":")):
        s = syn[(syn["shape"] == shape)].sort_values("median_s")
        b.plot(s.median_s, s.gain_K6, color="black", lw=0.8, ls=line, label=f"simulation: {shape}")
    b.set_xscale("log"), b.axhline(0, color="grey", lw=0.5)
    b.set_xlabel("median bout length (s)"), b.set_ylabel("F1 gain from 0.2 s")
    b.legend(frameon=False, fontsize=6)
    b.set_title("(b) gain against bout length", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "Figures/fixed_delay.pdf", metadata={"CreationDate": None})
    provenance.append(("figure fixed_delay", "2 panels", str((FIXED / "summary.csv").relative_to(ROOT))))


def mixture():
    s = {x["set"]: x for x in json.loads(MIX.read_text())}
    label = {"activity_test": ("Activity", "transitions"), "mouse_task2": ("Mouse Task 2", "attack"),
             "mouse_task1_test": ("Mouse Task 1 test", "attack")}
    rows = []
    for key, (name, _) in label.items():
        x = s[key]
        rows.append([name, f"{x['primary_f1']:.3f}", f"{x['best_random_f1']:.3f}",
                     f"${x['difference']:+.3f}$", f"$[{x['ci_low']:+.3f}, {x['ci_high']:+.3f}]$",
                     "/".join(f"{v:.2g}" for v in x["best_pair_s"])])
    table("mixture_f1", "@{}lrrrlr@{}",
          r"Set & Primary $F_1$ & Random $F_1$ & Difference & 95\% interval & Random pair (s)", rows, MIX)
    rows = []
    for key, x in s.items():
        for event, o in x["onsets"].items():
            rows.append([label[key][0], event, str(o["events"]), f"{o['primary_median_s']:.2f}",
                         f"{o['random_median_s']:.2f}", f"{o['primary_found']:.3f}", f"{o['random_found']:.3f}"])
    table("mixture_onset", "@{}llrrrrr@{}",
          r"Set & Event & Events & Onset, primary & Onset, random & Found, primary & Found, random", rows, MIX)
    for key, tag in (("activity_test", "mixAct"), ("mouse_task2", "mixTwo"), ("mouse_task1_test", "mixOne")):
        x = s[key]
        macro(tag + "F", f"{x['best_random_f1']:.3f}", MIX)
        macro(tag + "Diff", f"{x['difference']:+.3f}", MIX)
        macro(tag + "Lo", f"{x['ci_low']:+.3f}", MIX)
        macro(tag + "Hi", f"{x['ci_high']:+.3f}", MIX)
    macro("mixActOnset", f"{s['activity_test']['onsets']['transitions']['random_median_s']:.2f}", MIX)


def events():
    """Event-timing sensitivity from scripts/verify_independent.py, and baseline delays quoted in the text."""
    source = ROOT / "results/paper/verification/verification.json"
    v = json.loads(source.read_text())
    sets = [("Activity, transitions", v["activity"]["events"], "activity"),
            ("Task 2, attack", v["mouse_task2"]["events"]["attack"], "twoAtt"),
            ("Task 2, mount", v["mouse_task2"]["events"]["mount"], "twoMnt"),
            ("Task 1 test, attack", v["mouse_task1_test"]["events"]["attack"], "oneAtt"),
            ("Task 1 test, mount", v["mouse_task1_test"]["events"]["mount"], "oneMnt")]
    p, f = "history_accuracy_stopping", "fixed_delay"
    short = {"first correct sample (pre-specified)": ("1", "One"), "3 consecutive correct": ("3", "Three"),
             "5 consecutive correct": ("5", "Five")}
    rows = []
    for label, e, tag in sets:
        for name, row in e["definitions"].items():
            run, word = short[name]
            d = row["paired_primary_minus_fixed"]
            rows.append([label if run == "1" else "", run, f"{row[p]['found']:.2f}/{row[f]['found']:.2f}",
                         f"{row[p]['median_missed_as_never']:.2f}/{row[f]['median_missed_as_never']:.2f}",
                         f"{row[p]['within_0.5s_of_all']:.2f}/{row[f]['within_0.5s_of_all']:.2f}", str(d["n"]),
                         f"{d['median']:+.2f}", f"{100 * d['later']:.0f}/{100 * d['earlier']:.0f}"])
            macro(f"{tag}{word}Paired", f"{d['median']:.2f}", source)
            macro(f"{tag}{word}Later", f"{100 * d['later']:.0f}", source)
            macro(f"{tag}{word}Earlier", f"{100 * d['earlier']:.0f}", source)
            macro(f"{tag}{word}Pri", f"{row[p]['median_found']:.2f}", source)
            macro(f"{tag}{word}Fix", f"{row[f]['median_found']:.2f}", source)
            macro(f"{tag}{word}PriAll", f"{row[p]['median_missed_as_never']:.2f}", source)
            macro(f"{tag}{word}FixAll", f"{row[f]['median_missed_as_never']:.2f}", source)
            macro(f"{tag}{word}PriCommon", f"{row[p]['median_common']:.3f}", source)
            macro(f"{tag}{word}FixCommon", f"{row[f]['median_common']:.3f}", source)
            macro(f"{tag}{word}N", str(d["n"]), source)
    table("event_definitions", "@{}llccccrc@{}",
          r"Events & Run & Found P/F & Median P/F & By 0.5\,s P/F & Same & Paired diff. & Later/earlier (\%)", rows, source)
    base = ROOT / "study/Experiments/Baselines/posthoc_early_classification/results.csv"
    r = pd.read_csv(base)
    r = r[(r["set"] == "task2") & (r["method"] == "calimera_style")].set_index("budget_frames")
    macro("calStyleDelay", f"{r.loc[3, 'mean_s']:.3f}", base)
    macro("calStyleDelayLong", f"{r.loc[6, 'mean_s']:.3f}", base)
    macro("calStyleFLong", f"{r.loc[6, 'macro_f1']:.3f}", base)


def main():
    fixed_delay()
    mixture()
    events()
    (OUT / "Tables/numbers_new.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    with open(OUT / "Reproducibility/provenance_new.csv", "w", newline="") as f:
        csv.writer(f).writerows([("item", "value", "source")] + provenance)
    print(json.dumps(macros))


if __name__ == "__main__":
    main()
