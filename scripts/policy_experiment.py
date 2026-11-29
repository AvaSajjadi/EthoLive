"""All delay policies on one ladder, cross-fitted on development recordings. No test or Task 2 labels.

    python scripts/policy_experiment.py --npz outputs/adaptive/mouse.npz --split sessions --out DIR [--methods a,b]

Split: "sessions" puts alternate sorted recordings in the two halves (mouse); "time" cuts each recording at its
median frame (fly). Everything fitted is fitted on one half and applied to the other; both directions are pooled.
Writes curve.csv (every knob value), budgets.csv (knobs chosen on the fitting half for each delay budget) and
predictions.npz (per-frame class and rung for each method and budget).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from etholive import adaptive as ad                                    # noqa: E402
from etholive import policies as po                                    # noqa: E402

BUDGETS = (1, 2, 3, 6, 10)
FPS = 30.0


def load(path):
    d = np.load(path, allow_pickle=True)
    P, y = d["probs"].astype(float), d["labels"]
    keep = (y >= 0) & ~np.isnan(P).any(axis=(0, 2))
    classes = [str(c) for c in d["classes"]]
    background = classes.index("other")
    return {"P": P[:, keep], "y": y[keep], "session": d["session"][keep].astype(str), "frame": d["frame"][keep],
            "looks": d["looks"], "classes": classes, "background": background,
            "behaviors": [i for i in range(len(classes)) if i != background]}


def halves(d, split):
    if split == "sessions":
        first = set(sorted(set(d["session"]))[0::2])
        return np.where(np.isin(d["session"], list(first)), 0, 1)
    out = np.zeros(len(d["y"]), int)
    for sid in set(d["session"]):
        m = d["session"] == sid
        out[m] = (d["frame"][m] > np.median(d["frame"][m])).astype(int)
    return out


def row(d, pred, rung):
    f1, per = ad.macro_f1(pred, d["y"], d["behaviors"])
    delay = d["looks"][rung] / FPS
    return {"macro_f1": f1, **{f"f1_{d['classes'][c]}": v for c, v in zip(d["behaviors"], per)},
            "accuracy": float((pred == d["y"]).mean()), "mean_s": float(delay.mean()),
            "median_s": float(np.median(delay)), "p90_s": float(np.quantile(delay, 0.9)),
            "p95_s": float(np.quantile(delay, 0.95)), "max_s": float(delay.max())}


def run(d, split, methods, log=print, seed=0):
    half = halves(d, split)
    n = len(d["y"])
    curve, budget_rows, keep = [], [], {}
    for name in methods:
        t0 = time.time()
        by_knob, by_budget = {}, {}
        for f in (0, 1):
            fit, ev = half == f, half != f
            policy = po.make(name, d["looks"], d["behaviors"], d["background"], FPS, seed=seed).fit(d["P"][:, fit], d["y"][fit])
            prep_ev, prep_fit = policy.prepare(d["P"][:, ev]), policy.prepare(d["P"][:, fit])
            idx = np.flatnonzero(ev)
            for k, knob in enumerate(policy.grid()):
                rung = policy.choose(prep_ev, knob)
                pred = policy.emit(prep_ev, rung)
                store = by_knob.setdefault(k, (np.zeros(n, np.int8), np.zeros(n, np.int8), []))
                store[0][idx], store[1][idx] = pred, rung
                store[2].append(float(knob))
            if not name.startswith("fixed"):
                for B in BUDGETS:
                    knob, fit_delay = po.select_for_budget(policy, prep_fit, B)
                    rung = policy.choose(prep_ev, knob)
                    store = by_budget.setdefault(B, (np.zeros(n, np.int8), np.zeros(n, np.int8), [], []))
                    store[0][idx], store[1][idx] = policy.emit(prep_ev, rung), rung
                    store[2].append(float(knob))
                    store[3].append(fit_delay)
        for k, (pred, rung, knobs) in by_knob.items():
            curve.append({"method": name, "knob_index": k, "knob_half0": knobs[0], "knob_half1": knobs[1], **row(d, pred, rung)})
            if name.startswith("fixed"):
                B = int(d["looks"][k])
                keep[f"{name}|{B}|pred"], keep[f"{name}|{B}|rung"] = pred, rung
                budget_rows.append({"method": name, "budget_frames": B, **row(d, pred, rung)})
        for B, (pred, rung, knobs, fit_delay) in by_budget.items():
            keep[f"{name}|{B}|pred"], keep[f"{name}|{B}|rung"] = pred, rung
            budget_rows.append({"method": name, "budget_frames": B, "knob_half0": knobs[0], "knob_half1": knobs[1],
                                "fit_delay_frames": float(np.mean(fit_delay)), **row(d, pred, rung)})
        log(f"  {name}: {time.time() - t0:.0f} s", flush=True)
    return pd.DataFrame(curve), pd.DataFrame(budget_rows), keep


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--npz", required=True)
    ap.add_argument("--split", choices=("sessions", "time"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default=",".join(po.METHODS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load(a.npz)
    curve, budgets, keep = run(d, a.split, a.methods.split(","))
    curve.to_csv(out / "curve.csv", index=False)
    budgets.to_csv(out / "budgets.csv", index=False)
    np.savez_compressed(out / "predictions.npz", y=d["y"], session=d["session"], frame=d["frame"], **keep)
    show = budgets[budgets["budget_frames"].isin([0, 1, 2, 3, 6, 10])]
    print(show.pivot_table(index="method", columns="budget_frames", values="macro_f1").round(3).to_string())
    print("mean delay (s)")
    print(show.pivot_table(index="method", columns="budget_frames", values="mean_s").round(3).to_string())


if __name__ == "__main__":
    main()
