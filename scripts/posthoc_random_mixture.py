"""Post hoc diagnostic: what does delay assigned AT RANDOM achieve at the primary policy's mean delay?

Each sample is sent to rung a or rung b independently of its content, with the share chosen so that the expected mean
delay equals the primary policy's realized mean delay. Every pair of rungs that brackets that delay is tried. Macro F1
uses expected confusion counts. The best pair is picked WITH the evaluation labels and the matched delay is the
primary policy's evaluation delay, so both choices favour the random baseline. Both evaluation sets were already
scored once for the locked tests; this analysis is exploratory.

    python scripts/posthoc_random_mixture.py
"""

from __future__ import annotations

import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import har_study as har                                          # noqa: E402

OUT = ROOT / "results/paper/random_mixture"
REV = ROOT / "study/Experiments"
PRIMARY = "history_accuracy_stopping"
N_BOOT, N_DRAWS, SEED = 10000, 500, 20261128


def counts(pred, y, group, n_groups, classes):
    """(groups, classes, 3): true positives, predicted, actual."""
    out = np.zeros((n_groups, len(classes), 3))
    for k, c in enumerate(classes):
        for j, mask in enumerate(((pred == c) & (y == c), pred == c, y == c)):
            out[:, k, j] = np.bincount(group[mask], minlength=n_groups)
    return out


def f1(c):
    denom = c[..., 1] + c[..., 2]
    return np.nanmean(np.where(denom > 0, 2 * c[..., 0] / np.maximum(denom, 1e-12), np.nan), axis=-1)


def pairs(delays, target):
    """(a, b, share at b) for every pair of rungs whose delays bracket the target."""
    for a, b in itertools.combinations(range(len(delays)), 2):
        if delays[a] <= target <= delays[b]:
            yield a, b, (target - delays[a]) / (delays[b] - delays[a])


def bouts(y, session, frame, wanted):
    start = np.r_[True, (session[1:] != session[:-1]) | (np.diff(frame) != 1) | (y[1:] != y[:-1])]
    first = np.flatnonzero(start)
    return [(s, e) for s, e in zip(first, np.r_[first[1:], len(y)]) if y[s] in wanted]


def onset_draws(events, y, frame, preds, looks, fps, a, b, share, rng):
    """Median onset latency (s) and share of events found, over random assignments."""
    lo, hi = looks[a], looks[b]
    medians, found = [], []
    for _ in range(N_DRAWS):
        latency = []
        for s, e in events:
            late = rng.random(e - s) < share
            pred = np.where(late, preds[b][s:e], preds[a][s:e])
            hit = pred == y[s]
            if hit.any():
                when = frame[s:e] + np.where(late, hi, lo)
                latency.append((when[hit].min() - frame[s]) / fps)
        medians.append(np.median(latency))
        found.append(len(latency) / len(events))
    return float(np.mean(medians)), float(np.quantile(medians, 0.025)), float(np.quantile(medians, 0.975)), float(np.mean(found))


def analyse(name, P, y, group, session, frame, looks, fps, classes, primary_pred, primary_rung, events_of):
    rng = np.random.default_rng(SEED)
    looks = np.asarray(looks)
    preds = [P[m].argmax(1) for m in range(len(looks))]
    groups, index = np.unique(group, return_inverse=True)
    per_rung = [counts(p, y, index, len(groups), classes) for p in preds]
    mine = counts(primary_pred, y, index, len(groups), classes)
    target = float(looks[primary_rung].mean())
    table = []
    for a, b, share in pairs(looks, target):
        mixed = (1 - share) * per_rung[a] + share * per_rung[b]
        table.append({"set": name, "rung_a_s": looks[a] / fps, "rung_b_s": looks[b] / fps, "share_b": share,
                      "mean_s": target / fps, "macro_f1": float(f1(mixed.sum(0))), "a": a, "b": b})
    table = pd.DataFrame(table).sort_values("macro_f1", ascending=False)
    best = table.iloc[0]
    mixed = (1 - best.share_b) * per_rung[int(best.a)] + best.share_b * per_rung[int(best.b)]
    draws = rng.integers(0, len(groups), size=(N_BOOT, len(groups)))
    boot = np.array([f1(mine[d].sum(0)) - f1(mixed[d].sum(0)) for d in draws])
    summary = {"set": name, "units": int(len(groups)), "primary_f1": float(f1(mine.sum(0))), "primary_mean_s": target / fps,
               "best_random_f1": float(best.macro_f1), "best_pair_s": [float(best.rung_a_s), float(best.rung_b_s)],
               "difference": float(f1(mine.sum(0)) - best.macro_f1),
               "ci_low": float(np.quantile(boot, 0.025)), "ci_high": float(np.quantile(boot, 0.975)), "onsets": {}}
    for label, wanted in events_of.items():
        events = bouts(y, session, frame, wanted)
        latency = []
        for s, e in events:
            hit = np.flatnonzero(primary_pred[s:e] == y[s])
            if len(hit):
                latency.append(((frame[s:e] + looks[primary_rung[s:e]])[hit].min() - frame[s]) / fps)
        med, lo, hi, found = onset_draws(events, y, frame, preds, looks, fps, int(best.a), int(best.b), best.share_b, rng)
        summary["onsets"][label] = {"events": len(events), "primary_median_s": float(np.median(latency)),
                                    "primary_found": len(latency) / len(events), "random_median_s": med,
                                    "random_median_2.5": lo, "random_median_97.5": hi, "random_found": found}
    return table.drop(columns=["a", "b"]), summary


def activity():
    sys.modules["__main__"].BoostedFixed = har.BoostedFixed      # the pickle was written by har_study run as a script
    fitted, _ = pickle.loads((har.OUT / "policies.pkl").read_bytes())
    d = har.dataset("test", har.TEST_SUBJECTS)
    policy = fitted[PRIMARY]
    knob = json.loads((REV / "HAR_Replication/lock_manifest.json").read_text())["knobs"][PRIMARY]
    prep = policy.prepare(d["P"])
    rung = policy.choose(prep, knob)
    return analyse("activity_test", d["P"], d["y"], d["subject"], d["recording"], d["frame"], har.LOOKS, har.FPS,
                   list(range(12)), policy.emit(prep, rung), rung, {"transitions": har.TRANSITIONS})


def mouse(which):
    saved = np.load(REV / f"Independent_Validation/{which}/predictions.npz", allow_pickle=True)
    d = np.load(ROOT / f"outputs/eval/{which}.npz", allow_pickle=True)
    classes = [str(c) for c in d["classes"]]
    session, frame = saved["session"].astype(str), saved["frame"]
    every = pd.MultiIndex.from_arrays([d["session"].astype(str), d["frame"]])
    rows = every.get_indexer(pd.MultiIndex.from_arrays([session, frame]))
    assert (rows >= 0).all()
    P = d["probs"][:, rows]
    wanted = {c: [classes.index(c)] for c in ("attack", "mount")}
    return analyse(f"mouse_{which}", P, saved["y"], session, session, frame, d["looks"], 30.0,
                   [i for i, c in enumerate(classes) if c != "other"],
                   saved[f"{PRIMARY}|3|pred"].astype(int), saved[f"{PRIMARY}|3|rung"].astype(int), wanted)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tables, summaries = [], []
    for job in (activity, lambda: mouse("task2"), lambda: mouse("task1_test")):
        table, summary = job()
        tables.append(table)
        summaries.append(summary)
        print(json.dumps(summary, indent=2), flush=True)
    pd.concat(tables).to_csv(OUT / "all_pairs.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
