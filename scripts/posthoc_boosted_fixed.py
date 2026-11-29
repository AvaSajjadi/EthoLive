"""Post hoc control (planned AFTER Task 2 was scored; exploratory): is the gain from using the history, or from
choosing when to stop?

A FIXED delay d_m whose label comes from gradient-boosted trees on the same history features (outputs of settings
0..m) that the primary stopping rule sees, with the same tree settings. etholive/policies.py is not modified.

    python scripts/posthoc_boosted_fixed.py OUTDIR

Development: two-fold cross-fitting as in policy_experiment.py. Task 2 and Task 1 test: fitted on all development
sessions; paired bootstrap over videos against the primary policy and the plain fixed delay at 3 frames.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from etholive import policies as po                                       # noqa: E402
from locked_eval import BOOT_SEED, N_BOOT, counts_by_video, paired       # noqa: E402
from policy_experiment import halves, load, row                          # noqa: E402

REV = ROOT / "study/Experiments/Independent_Validation"


def fit(P, y, looks, behaviors, background):
    base = po.Base(looks, behaviors, background)
    cal = base.fit_base(P, y)
    models = [HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=500,
                                             l2_regularization=1.0, early_stopping=False, random_state=0)
              .fit(po.history_features(cal, m), y) for m in range(len(looks))]
    return base, models


def predict(base, models, P, m):
    return models[m].predict(po.history_features(base.calibrate(P), m))


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    d = load(ROOT / "outputs/adaptive/mouse.npz")
    half = halves(d, "sessions")
    rows = []
    dev = {m: np.zeros(len(d["y"]), int) for m in range(6)}
    for f in (0, 1):
        base, models = fit(d["P"][:, half == f], d["y"][half == f], d["looks"], d["behaviors"], d["background"])
        for m in range(6):
            dev[m][half != f] = predict(base, models, d["P"][:, half != f], m)
    for m in range(6):
        rows.append({"set": "development", "delay_frames": int(d["looks"][m]), **row(d, dev[m], np.full(len(d["y"]), m))})
    print("development done", flush=True)
    base, models = fit(d["P"], d["y"], d["looks"], d["behaviors"], d["background"])
    tests = []
    for name in ("task2", "task1_test"):
        z = np.load(REV / name / "predictions.npz", allow_pickle=True)
        raw = np.load(ROOT / f"outputs/eval/{name}.npz", allow_pickle=True)
        y, session = z["y"], z["session"].astype(str)
        position = pd.MultiIndex.from_arrays([raw["session"].astype(str), raw["frame"]]).get_indexer(
            pd.MultiIndex.from_arrays([session, z["frame"]]))
        assert (position >= 0).all()
        P = raw["probs"][:, position].astype(float)
        data = {**d, "y": y}
        videos, video = np.unique(session, return_inverse=True)
        draws = np.random.default_rng(BOOT_SEED).integers(0, len(videos), size=(N_BOOT, len(videos)))
        for m in range(6):
            pred = predict(base, models, P, m)
            rows.append({"set": name, "delay_frames": int(d["looks"][m]), **row(data, pred, np.full(len(y), m))})
            if m == 1:
                mine = counts_by_video(pred, y, video, len(videos), d["behaviors"])
                for other in ("history_accuracy_stopping", "calibrated_confidence_threshold", "fixed_delay"):
                    theirs = counts_by_video(z[f"{other}|3|pred"], y, video, len(videos), d["behaviors"])
                    first, second = (theirs, mine) if other == "history_accuracy_stopping" else (mine, theirs)
                    label = (f"{other} - boosted fixed 3" if other == "history_accuracy_stopping"
                             else f"boosted fixed 3 - {other}")
                    tests.append({"set": name, "comparison": label, **paired(first, second, draws)})
        print(name, "done", flush=True)
        pd.DataFrame(rows).to_csv(out / "boosted_fixed.csv", index=False)
    pd.DataFrame(tests).to_csv(out / "boosted_fixed_comparisons.csv", index=False)
    print(pd.DataFrame(rows)[["set", "delay_frames", "macro_f1", "mean_s"]].round(4).to_string(index=False))
    print(pd.DataFrame(tests).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
