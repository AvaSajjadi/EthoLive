"""The locked delay policies under SIMULATED pose errors (not real laboratory tracking errors).

CalMS21 Task 1 test videos (19; labels examined before; secondary and exploratory). Perturbations are applied to the
raw keypoints, then the full pipeline is rebuilt. Policies and knobs are the locked ones; nothing is refitted.

    noise            independent Gaussian noise per coordinate, SD in pixels
    correlated_noise AR(1) noise (rho 0.9) per keypoint with the same marginal SD
    dropout          each keypoint missing independently with this probability
    gaps             runs of 1-10 frames with one whole mouse missing, covering about this share of frames
    frame_loss       whole frames with no keypoints, with this probability (the timeline is kept)

Each with 3 random seeds, causal preprocessing; dropout and gaps also with the original (non-causal) preprocessing.

    python scripts/robustness_adaptive.py --out DIR
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from etholive import scopescore_mouse as sc                                     # noqa: E402
from etholive.calms21 import _read_json, _sessions, load_calms21                # noqa: E402
from eval_extract import one_session, teams                                     # noqa: E402
from policy_experiment import row                                               # noqa: E402

LEVELS = {"noise": (2, 5, 10), "correlated_noise": (2, 5, 10), "dropout": (0.05, 0.2, 0.4),
          "gaps": (0.05, 0.1, 0.2), "frame_loss": (0.05, 0.1, 0.2)}
SEEDS = (0, 1, 2)
METHODS = ("fixed_delay", "calibrated_confidence_threshold", "uniform_reward_stopping", "history_accuracy_stopping")


def perturb(poses, kind, level, rng):
    out = poses.copy()
    n = len(out)
    if kind == "noise":
        out[["x", "y"]] += rng.normal(0, level, (n, 2))
    elif kind == "correlated_noise":
        from scipy.signal import lfilter
        out = out.sort_values(["session", "mouse", "keypoint", "frame"])
        innovations = rng.normal(0, level * np.sqrt(1 - 0.9 ** 2), (n, 2))
        noise = np.empty((n, 2))
        sizes = out.groupby(["session", "mouse", "keypoint"], sort=False).size().to_numpy()
        start = 0
        for size in sizes:
            e = innovations[start:start + size].copy()
            e[0] = rng.normal(0, level, 2)
            noise[start:start + size] = lfilter([1.0], [1.0, -0.9], e, axis=0)
            start += size
        out[["x", "y"]] += noise
        out = out.loc[poses.index]
    elif kind == "dropout":
        out.loc[rng.random(n) < level, ["x", "y"]] = np.nan
    elif kind in ("gaps", "frame_loss"):
        frames = np.sort(out["frame"].unique())
        if kind == "frame_loss":
            out.loc[out["frame"].isin(frames[rng.random(len(frames)) < level]), ["x", "y"]] = np.nan
        else:
            mice = sorted(out["mouse"].unique())
            lost = {m: [] for m in mice}
            for _ in range(int(round(level * len(frames) / 5.5))):          # mean gap length 5.5 frames
                start, length = rng.integers(0, len(frames)), rng.integers(1, 11)
                lost[mice[rng.integers(0, len(mice))]].extend(frames[start:start + length])
            for m, f in lost.items():
                out.loc[(out["mouse"] == m) & out["frame"].isin(f), ["x", "y"]] = np.nan
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ladder = teams()
    fitted = pickle.loads((ROOT / "outputs/eval/fitted_policies.pkl").read_bytes())
    rev = ROOT / "study/Experiments/Independent_Validation"
    knobs = json.loads((rev / "lock_manifest.json").read_text())["knobs"]
    reference = np.load(rev / "task1_test/predictions.npz", allow_pickle=True)
    want = pd.MultiIndex.from_arrays([reference["session"].astype(str), reference["frame"]])
    y = reference["y"]
    recs = _sessions(_read_json(ROOT / "data/raw/calms21/calms21_task1_test.json"))
    clean = {sid: load_calms21({"g": {sid: recs[sid]}})[0] for sid in sorted(recs)}
    del recs
    gc.collect()

    conditions = [("none", 0, 0, "causal")]
    conditions += [(k, lv, s, "causal") for k, lvs in LEVELS.items() for lv in lvs for s in SEEDS]
    conditions += [(k, lv, s, "original") for k in ("dropout", "gaps") for lv in LEVELS[k] for s in SEEDS]
    # added after the runs above showed how fragile "leave gaps empty" is: past-only hold of up to 3 frames (post hoc)
    conditions += [(k, lv, s, "causal_hold") for k in ("dropout", "gaps", "frame_loss") for lv in LEVELS[k] for s in SEEDS]
    path = out / "adaptive_robustness.csv"
    done = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    rows = done.to_dict("records")
    have = {(r["kind"], float(r["level"]), int(r["seed"]), r["preprocessing"]) for r in rows}
    for kind, level, seed, mode in conditions:
        if (kind, float(level), seed, mode) in have:
            continue
        params = sc.ScopeParams(keypoint_smoothing=True, preprocessing=mode)
        probs, index = [], []
        for i, (sid, poses) in enumerate(clean.items()):
            rng = np.random.default_rng([seed, i, int(1000 * level), len(kind)])
            feats = sc.session_features(poses if kind == "none" else perturb(poses, kind, level, rng), params)
            p, _, frames, classes = one_session(ladder, feats, sid)
            probs.append(p)
            index.append(pd.MultiIndex.from_arrays([np.full(len(frames), sid), frames]))
        P = np.concatenate(probs, axis=1)
        position = index[0].append(index[1:]).get_indexer(want)
        assert (position >= 0).all()
        P = P[:, position].astype(float)
        assert not np.isnan(P).any()
        data = {"y": y, "looks": np.array([0, 3, 6, 10, 15, 31]), "classes": classes,
                "behaviors": [j for j, c in enumerate(classes) if c != "other"]}
        for method in METHODS:
            policy = fitted[method]
            prep = policy.prepare(P)
            knob = knobs[f"{method}|3"]["knob"]
            rung = policy.choose(prep, int(knob) if method.startswith("fixed") else knob)
            rows.append({"kind": kind, "level": level, "seed": seed, "preprocessing": mode, "method": method,
                         "mean_top_probability_delay0": float(P[0].max(1).mean()),
                         **row(data, policy.emit(prep, rung), rung)})
        pd.DataFrame(rows).to_csv(path, index=False)
        if kind == "none":
            old = pd.read_csv(rev / "task1_test/results.csv")
            for method in METHODS:
                expect = old[(old.method == method) & (old.budget_frames == 3)].macro_f1.iloc[0]
                got = [r for r in rows if r["kind"] == "none" and r["method"] == method][0]["macro_f1"]
                assert abs(expect - got) < 1e-9, (method, expect, got)
        print(kind, level, seed, mode, "done", flush=True)


if __name__ == "__main__":
    main()
