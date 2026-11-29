"""Secondary, exploratory analyses of the locked Task 2 evaluation (run after scoring; nothing here changes it).

  behaviour_specific.csv     per class: counts, bouts, precision, recall, F1, delays, by bout phase, onset latency
  calibration.csv            calibration per delay setting and for the frames that reach / stop at each setting,
                             with 95% intervals over videos
  uncertainty_signals.csv    which signal at delay 0 ranks the frames where waiting to 6 frames helps
  per_seed.csv               the three locked methods rebuilt with one network per delay setting (3 seeds)

    python scripts/secondary_analyses.py
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from etholive import adaptive as ad, policies as po                      # noqa: E402
from policy_experiment import load, row                                  # noqa: E402

REV = ROOT / "study"
EVAL = REV / "Experiments/Independent_Validation/task2"
LOOKS = np.array([0, 3, 6, 10, 15, 31])
METHODS = ("fixed_delay", "calibrated_confidence_threshold", "uniform_reward_stopping", "history_accuracy_stopping")
RNG = np.random.default_rng(20261127)


def bouts(mask, session, frame):
    """(start, end) row ranges of consecutive True frames within a video."""
    new = np.r_[True, (session[1:] != session[:-1]) | (np.diff(frame) != 1) | (mask[1:] != mask[:-1])]
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:], len(mask)]
    return [(s, e) for s, e in zip(starts, ends) if mask[s]]


def behaviour(d, classes):
    y, session, frame = d["y"], d["session"], d["frame"]
    rows = []
    for method in METHODS:
        pred, rung = d[f"{method}|3|pred"], d[f"{method}|3|rung"]
        delay = LOOKS[rung] / 30.0
        for c, name in enumerate(classes):
            mask = y == c
            tp = int(((pred == c) & mask).sum())
            runs = bouts(mask, session, frame)
            phase = np.full(len(y), "", dtype=object)
            for s, e in runs:                       # first and last half second of each bout
                phase[s:e] = "middle"
                phase[max(s, e - 15):e] = "offset"
                phase[s:min(e, s + 15)] = "onset"
            found, latency = 0, []
            for s, e in runs:                       # first correctly labelled frame of the bout: when is it emitted?
                hit = np.flatnonzero(pred[s:e] == c)
                if len(hit):
                    emitted = frame[s:e][hit] + LOOKS[rung[s:e][hit]]
                    found += 1
                    latency.append((emitted.min() - frame[s]) / 30.0)
            base = {"method": method, "class": name, "frames": int(mask.sum()), "bouts": len(runs),
                    "precision": tp / max(1, int((pred == c).sum())), "recall": tp / max(1, int(mask.sum())),
                    "f1": 2 * tp / max(1, int((pred == c).sum() + mask.sum())),
                    "mean_delay_s": delay[mask].mean(), "median_delay_s": np.median(delay[mask]),
                    "p90_delay_s": np.quantile(delay[mask], 0.9), "p95_delay_s": np.quantile(delay[mask], 0.95),
                    "share_immediate": (rung[mask] == 0).mean(), "share_maximum": (rung[mask] == 5).mean()}
            if name != "other":
                base.update({"bouts_with_any_correct_frame": found / max(1, len(runs)),
                             "median_s_onset_to_first_correct_label": float(np.median(latency)) if latency else np.nan,
                             "p90_s_onset_to_first_correct_label": float(np.quantile(latency, 0.9)) if latency else np.nan})
            for p in ("onset", "middle", "offset"):
                m = mask & (phase == p)
                base[f"recall_{p}"] = float((pred[m] == c).mean()) if m.any() else np.nan
                base[f"mean_delay_s_{p}"] = float(delay[m].mean()) if m.any() else np.nan
            rows.append(base)
    return pd.DataFrame(rows)


def gap_with_interval(conf, correct, video, mask, n_videos, n_boot=2000):
    """accuracy - mean confidence on the masked frames, with a bootstrap over videos."""
    if not mask.any():
        return None
    a = np.bincount(video[mask], weights=correct[mask].astype(float), minlength=n_videos)
    c = np.bincount(video[mask], weights=conf[mask], minlength=n_videos)
    n = np.bincount(video[mask], minlength=n_videos).astype(float)
    draws = RNG.integers(0, n_videos, size=(n_boot, n_videos))
    boot = (a[draws].sum(1) - c[draws].sum(1)) / np.maximum(n[draws].sum(1), 1)
    return {"frames": int(mask.sum()), "videos": int((n > 0).sum()), "accuracy": float(correct[mask].mean()),
            "mean_confidence": float(conf[mask].mean()), "gap": float((a.sum() - c.sum()) / n.sum()),
            "gap_ci_low": float(np.quantile(boot, 0.025)), "gap_ci_high": float(np.quantile(boot, 0.975))}


def ece(conf, correct, mask, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = mask & (conf > lo) & (conf <= hi)
        if m.any():
            total += m.sum() / mask.sum() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def calibration(d, P, classes, fitted):
    y = d["y"]
    videos, video = np.unique(d["session"], return_inverse=True)
    temps = fitted["calibrated_confidence_threshold"].temps
    cal = np.stack([ad.apply_temperature(P[m], temps[m]) for m in range(6)])
    conf, pred = cal.max(2), cal.argmax(2)
    rows = []
    for m in range(6):
        for kind, p in (("raw", P[m]), ("temperature", cal[m])):
            met = ad.calibration_metrics(p, y)
            rows.append({"scope": "all_frames", "scores": kind, "delay_frames": int(LOOKS[m]), "ece": met["ece"],
                         "brier": met["brier"], "nll": met["nll"], "accuracy": met["accuracy"]})
    groups = []
    for method in ("calibrated_confidence_threshold", "history_accuracy_stopping", "uniform_reward_stopping"):
        for budget in (1, 3, 6):
            rung = d[f"{method}|{budget}|rung"]
            for m in range(6):
                groups.append((method, budget, m, "reach", rung >= m))
                groups.append((method, budget, m, "stop", rung == m))
            correct_here = pred[rung, np.arange(len(y))] == y
            conf_here = conf[rung, np.arange(len(y))]
            for label, mask in (("early", rung < 5), ("mandatory_last", rung == 5)):
                g = gap_with_interval(conf_here, correct_here, video, mask, len(videos))
                if g:
                    rows.append({"scope": label, "method": method, "budget_frames": budget, "scores": "temperature",
                                 "ece": ece(conf_here, correct_here, mask), **g})
    for method, budget, m, scope, mask in groups:
        correct = pred[m] == y
        g = gap_with_interval(conf[m], correct, video, mask, len(videos))
        if g:
            rows.append({"scope": scope, "method": method, "budget_frames": budget, "delay_frames": int(LOOKS[m]),
                         "scores": "temperature", "ece": ece(conf[m], correct, mask), **g})
    for m in range(1, 6):                                  # a coarse look at calibration given the history
        switched = pred[m] != pred[m - 1]
        low_before = conf[m - 1] < 0.7
        for label, mask in (("history:same_class", ~switched), ("history:class_changed", switched),
                            ("history:previous_confidence_below_0.7", low_before),
                            ("history:previous_confidence_at_least_0.7", ~low_before)):
            g = gap_with_interval(conf[m], pred[m] == y, video, mask, len(videos))
            if g:
                rows.append({"scope": label, "delay_frames": int(LOOKS[m]), "scores": "temperature",
                             "ece": ece(conf[m], pred[m] == y, mask), **g})
        for c, name in enumerate(classes):
            g = gap_with_interval(conf[m], pred[m] == y, video, pred[m] == c, len(videos))
            if g:
                rows.append({"scope": f"predicted:{name}", "delay_frames": int(LOOKS[m]), "scores": "temperature",
                             "ece": ece(conf[m], pred[m] == y, pred[m] == c), **g})
    return pd.DataFrame(rows)


def signals(d, P, seeds, fitted):
    """At delay 0, among frames where waiting to 6 frames changes whether the label is right: which signal ranks the
    frames that GAIN above the others? Higher signal = more reason to wait."""
    y = d["y"]
    policy = fitted["history_accuracy_stopping"]
    cal = policy.calibrate(P)
    p0, p = cal[0], cal[0].argsort(1)
    n = len(y)
    now, later = P[0].argmax(1) == y, P[2].argmax(1) == y
    gain = later & ~now
    lose = now & ~later
    top = np.sort(p0, axis=1)
    x0 = po.history_features(cal, 0)
    table = {"one_minus_max_probability": 1 - top[:, -1], "entropy": -(p0 * np.log(np.clip(p0, 1e-12, 1))).sum(1),
             "one_minus_margin": 1 - (top[:, -1] - top[:, -2]),
             "seed_disagreement": 1 - np.mean(seeds[0].argmax(2) == P[0].argmax(1)[None], axis=0),
             "variance_across_seeds": seeds[0].var(axis=0)[np.arange(n), P[0].argmax(1)],
             "fitted_gain_to_6_frames": policy.gain[0, 2].predict(x0)}
    rows = []
    for name, s in table.items():
        rows.append({"signal": name, "frames": n, "share_gain": float(gain.mean()), "share_loss": float(lose.mean()),
                     "auc_gain_vs_rest": float(roc_auc_score(gain, s)),
                     "auc_gain_vs_loss": float(roc_auc_score(gain[gain | lose], s[gain | lose]))})
    return pd.DataFrame(rows)


def per_seed(classes, fitted_knobs, d_eval, P_seeds_eval, keep):
    dev = np.load(ROOT / "outputs/causal/adaptive/mouse.npz", allow_pickle=True)
    base = load(ROOT / "outputs/adaptive/mouse.npz")
    mask = (dev["labels"] >= 0) & ~np.isnan(dev["probs"]).any(axis=(0, 2))
    y_dev = dev["labels"][mask]
    data = {"y": d_eval["y"], "looks": LOOKS, "classes": classes, "behaviors": base["behaviors"]}
    rows = []
    for seed in range(3):
        P_dev = dev["probs_seeds"][:, seed][:, mask].astype(float)
        P_ev = P_seeds_eval[:, seed][:, keep].astype(float)
        for method in ("fixed_delay", "calibrated_confidence_threshold", "history_accuracy_stopping"):
            policy = po.make(method, LOOKS, base["behaviors"], base["background"], seed=seed).fit(P_dev, y_dev)
            prep = policy.prepare(P_ev)
            knob = 1 if method == "fixed_delay" else po.select_for_budget(policy, policy.prepare(P_dev), 3)[0]
            rung = policy.choose(prep, knob)
            rows.append({"seed": seed, "method": method, **row(data, policy.emit(prep, rung), rung)})
        print("seed", seed, "done", flush=True)
    return pd.DataFrame(rows)


def main():
    fitted = pickle.loads((ROOT / "outputs/eval/fitted_policies.pkl").read_bytes())
    d = dict(np.load(EVAL / "predictions.npz", allow_pickle=True))
    raw = np.load(ROOT / "outputs/eval/task2.npz", allow_pickle=True)
    classes = [str(c) for c in raw["classes"]]
    index = pd.MultiIndex.from_arrays([raw["session"].astype(str), raw["frame"]])
    position = index.get_indexer(pd.MultiIndex.from_arrays([d["session"].astype(str), d["frame"]]))
    assert (position >= 0).all()
    P = raw["probs"][:, position].astype(float)
    seeds_all = raw["probs_seeds"]
    out = REV / "Experiments/Calibration"
    behaviour(d, classes).to_csv(REV / "Experiments/Statistical_Analysis/behaviour_specific.csv", index=False)
    print("behaviour done", flush=True)
    calibration(d, P, classes, fitted).to_csv(out / "calibration.csv", index=False)
    print("calibration done", flush=True)
    signals(d, P, seeds_all[:, :, position].astype(float), fitted).to_csv(out / "uncertainty_signals.csv", index=False)
    print("signals done", flush=True)
    per_seed(classes, None, d, seeds_all, position).to_csv(REV / "Experiments/Statistical_Analysis/per_seed.csv", index=False)


if __name__ == "__main__":
    main()
