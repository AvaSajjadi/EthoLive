"""Locked evaluation of the mouse delay policies.

    python scripts/locked_eval.py lock                 fit every policy on all 14 development sessions, choose every
                                                       budget knob there, and write the fingerprints. No evaluation labels.
    python scripts/locked_eval.py score --set task2    read the labels and score, once. Refuses to run twice, or if any
    python scripts/locked_eval.py score --set task1_test   locked file changed.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from etholive import policies as po                                              # noqa: E402
from policy_experiment import BUDGETS, FPS, load, row                            # noqa: E402

REV = ROOT / "study/Experiments/Independent_Validation"
FITTED = ROOT / "outputs/eval/fitted_policies.pkl"
DEV = ROOT / "outputs/adaptive/mouse.npz"
PRIMARY, BUDGET = "history_accuracy_stopping", 3
COMPARATORS = (("calibrated_confidence_threshold", 3), ("fixed_delay", 3))
N_BOOT, BOOT_SEED = 10000, 20261127
LOCKED = ["etholive/policies.py", "etholive/adaptive.py", "etholive/quality.py", "etholive/scopescore_mouse.py",
          "scripts/locked_eval.py", "scripts/policy_experiment.py", "scripts/eval_extract.py",
          "outputs/adaptive/mouse.npz", "outputs/eval/task2.npz", "outputs/eval/task1_test.npz",
          "outputs/eval/fitted_policies.pkl"]
LABEL_FILES = {"task2": ["data/raw/calms21_task2/calms21_task2_train.json", "data/raw/calms21_task2/calms21_task2_test.json"],
               "task1_test": ["data/raw/calms21/calms21_task1_test.json"]}


def sha(path):
    h = hashlib.sha256()
    with open(ROOT / path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def knob_name(name, budget):
    return f"{name}|{budget}"


def lock():
    if (REV / "lock_manifest.json").exists():
        raise SystemExit("already locked; the lock is not rewritten")
    d = load(DEV)
    fitted, knobs = {}, {}
    for name in po.METHODS:
        t0 = time.time()
        policy = po.make(name, d["looks"], d["behaviors"], d["background"], FPS).fit(d["P"], d["y"])
        prep = policy.prepare(d["P"])
        for i, budget in enumerate(BUDGETS):
            if name.startswith("fixed"):
                if budget in list(d["looks"]):
                    knobs[knob_name(name, budget)] = {"knob": int(list(d["looks"]).index(budget)), "dev_delay_frames": float(budget)}
            else:
                knob, delay = po.select_for_budget(policy, prep, budget)
                knobs[knob_name(name, budget)] = {"knob": float(knob), "dev_delay_frames": delay}
        if name.startswith("fixed"):
            knobs[knob_name(name, 0)] = {"knob": 0, "dev_delay_frames": 0.0}
            for extra in (15, 31):
                knobs[knob_name(name, extra)] = {"knob": int(list(d["looks"]).index(extra)), "dev_delay_frames": float(extra)}
        fitted[name] = policy
        print(f"fitted {name} ({time.time() - t0:.0f} s)", flush=True)
    FITTED.write_bytes(pickle.dumps(fitted))
    REV.mkdir(parents=True, exist_ok=True)
    manifest = {"locked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "primary_method": PRIMARY, "primary_budget_frames": BUDGET, "comparators": COMPARATORS,
                "bootstrap": {"unit": "video", "resamples": N_BOOT, "seed": BOOT_SEED, "correction": "Holm, 2 tests"},
                "knobs": knobs, "sha256": {p: sha(p) for p in LOCKED}}
    (REV / "lock_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("locked")


def labels_for(name, sessions, frames):
    from etholive.calms21 import _read_json, _sessions, load_calms21
    want = set(sessions)
    table = []
    for path in LABEL_FILES[name]:
        recs = _sessions(_read_json(ROOT / path))
        for sid in sorted(recs):
            if sid in want:
                _, lab = load_calms21({"g": {sid: recs[sid]}})
                table.append(lab[["session", "frame", "label"]])
        del recs
        gc.collect()
    table = pd.concat(table).set_index(["session", "frame"])["label"]
    return table.reindex(pd.MultiIndex.from_arrays([sessions, frames])).to_numpy()


def counts_by_video(pred, y, video, n_videos, behaviors):
    """(videos, behaviours, 3): true positives, predicted, actual."""
    out = np.zeros((n_videos, len(behaviors), 3))
    for k, c in enumerate(behaviors):
        for j, mask in enumerate(((pred == c) & (y == c), pred == c, y == c)):
            out[:, k, j] = np.bincount(video[mask], minlength=n_videos)
    return out


def f1_of(counts):
    """counts (..., behaviours, 3) -> macro F1."""
    tp, pred, actual = counts[..., 0], counts[..., 1], counts[..., 2]
    d = pred + actual
    return np.nanmean(np.where(d > 0, 2 * tp / np.maximum(d, 1), np.nan), axis=-1)


def paired(a, b, draws):
    """Bootstrap over videos of F1(a) - F1(b); two-sided p from the share of resamples on the other side of 0."""
    point = float(f1_of(a.sum(0)) - f1_of(b.sum(0)))
    boot = np.empty(len(draws))
    for i, take in enumerate(draws):
        boot[i] = f1_of(a[take].sum(0)) - f1_of(b[take].sum(0))
    p = min(1.0, 2 * min((np.sum(boot <= 0) + 1) / (len(boot) + 1), (np.sum(boot >= 0) + 1) / (len(boot) + 1)))
    lo, hi = np.nanquantile(boot, [0.025, 0.975])
    return {"difference": point, "ci_low": float(lo), "ci_high": float(hi), "p_two_sided": float(p)}


def score(name):
    out = REV / name
    if (out / "primary.json").exists():
        raise SystemExit(f"{name} was already scored; it is not scored again")
    manifest = json.loads((REV / "lock_manifest.json").read_text())
    changed = [p for p, h in manifest["sha256"].items() if sha(p) != h]
    if changed:
        raise SystemExit(f"locked files changed: {changed}")
    fitted = pickle.loads(FITTED.read_bytes())
    d = np.load(ROOT / f"outputs/eval/{name}.npz", allow_pickle=True)
    classes = [str(c) for c in d["classes"]]
    background = classes.index("other")
    behaviors = [i for i in range(len(classes)) if i != background]
    session, frame = d["session"].astype(str), d["frame"]
    text = labels_for(name, session, frame)
    y = pd.Categorical(text, categories=classes).codes.astype(np.int64)
    P = d["probs"].astype(float)
    keep = (y >= 0) & ~np.isnan(P).any(axis=(0, 2))
    P, y, session, frame = P[:, keep], y[keep], session[keep], frame[keep]
    videos, video = np.unique(session, return_inverse=True)
    data = {"y": y, "looks": d["looks"], "classes": classes, "behaviors": behaviors}
    out.mkdir(parents=True, exist_ok=True)
    results, curve, predictions, counts = [], [], {}, {}
    for method, policy in fitted.items():
        prep = policy.prepare(P)
        for k, knob in enumerate(policy.grid()):
            rung = policy.choose(prep, knob)
            curve.append({"method": method, "knob_index": k, "knob": float(knob), **row(data, policy.emit(prep, rung), rung)})
        for key, chosen in manifest["knobs"].items():
            m, budget = key.split("|")
            if m != method:
                continue
            knob = int(chosen["knob"]) if method.startswith("fixed") else chosen["knob"]
            rung = policy.choose(prep, knob)
            pred = policy.emit(prep, rung)
            predictions[f"{key}|pred"], predictions[f"{key}|rung"] = pred.astype(np.int8), rung.astype(np.int8)
            counts[key] = counts_by_video(pred, y, video, len(videos), behaviors)
            results.append({"method": method, "budget_frames": int(budget), "dev_delay_frames": chosen["dev_delay_frames"],
                            **row(data, pred, rung)})
        print("scored", method, flush=True)
    res = pd.DataFrame(results).sort_values(["method", "budget_frames"])
    res.to_csv(out / "results.csv", index=False)
    pd.DataFrame(curve).to_csv(out / "curve.csv", index=False)
    np.savez_compressed(out / "predictions.npz", y=y, session=session, frame=frame, **predictions)

    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(videos), size=(N_BOOT, len(videos)))
    main_key = knob_name(PRIMARY, BUDGET)
    primary = []
    for other, budget in COMPARATORS:
        primary.append({"comparison": f"{PRIMARY} - {other}", **paired(counts[main_key], counts[knob_name(other, budget)], draws)})
    order = np.argsort([r["p_two_sided"] for r in primary])
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (len(primary) - i) * primary[j]["p_two_sided"]))
        primary[j]["p_holm"] = running
    delays = {r["method"]: r["mean_s"] for r in results if r["budget_frames"] == BUDGET}
    summary = {"set": name, "scored_at": datetime.now().astimezone().isoformat(timespec="seconds"),
               "videos": int(len(videos)), "frames": int(len(y)), "primary_comparisons": primary,
               "realized_mean_delay_s": {PRIMARY: delays[PRIMARY], **{o: delays[o] for o, _ in COMPARATORS}}}
    (out / "primary.json").write_text(json.dumps(summary, indent=2) + "\n")

    secondary = []
    for key, c in counts.items():
        method, budget = key.split("|")
        budget = int(budget)
        reference = knob_name("fixed_delay", budget if budget in (0, 3, 6, 10, 15, 31) else 3)
        if method != "fixed_delay":
            secondary.append({"method": method, "budget_frames": budget, "versus": reference, **paired(c, counts[reference], draws[:2000])})
        if method not in ("fixed_delay", PRIMARY) and knob_name(PRIMARY, budget) in counts:
            secondary.append({"method": PRIMARY, "budget_frames": budget, "versus": key,
                              **paired(counts[knob_name(PRIMARY, budget)], c, draws[:2000])})
    pd.DataFrame(secondary).to_csv(out / "secondary_comparisons.csv", index=False)

    per_video, per_group = [], []
    annotator = np.array([next((p for p in v.split("/") if p.startswith("annotator")), "task1") for v in videos])
    for key in (main_key, *(knob_name(o, b) for o, b in COMPARATORS)):
        f = f1_of(counts[key])
        per_video += [{"video": v, "method": key, "macro_f1": float(x)} for v, x in zip(videos, f)]
        for g in np.unique(annotator):
            per_group.append({"annotator": g, "method": key, "videos": int((annotator == g).sum()),
                              "macro_f1": float(f1_of(counts[key][annotator == g].sum(0)))})
    pd.DataFrame(per_video).to_csv(out / "per_video.csv", index=False)
    pd.DataFrame(per_group).to_csv(out / "per_annotator.csv", index=False)
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("lock", "score"))
    ap.add_argument("--set", choices=sorted(LABEL_FILES))
    a = ap.parse_args()
    lock() if a.action == "lock" else score(a.set)


if __name__ == "__main__":
    main()
