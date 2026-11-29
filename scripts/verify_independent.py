"""Independent recomputation of the headline statistics. Uses its own metric, bootstrap, sign-flip and event code.

Inputs: saved policy decisions (mouse) or saved probabilities + the locked fitted policies (activity), and for activity
the raw label file. Nothing is refitted or tuned. The sensitivity analyses at the end (other event definitions) were
added on 2026-11-28 after all scoring and are exploratory.

    python scripts/verify_independent.py OUTDIR
"""

from __future__ import annotations

import io
import itertools
import json
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
REV = ROOT / "study/Experiments"
PRIMARY, THRESHOLD, FIXED = "history_accuracy_stopping", "calibrated_confidence_threshold", "fixed_delay"


def f1_pooled(pred, y, classes):
    values = []
    for c in classes:
        tp = int(((pred == c) & (y == c)).sum()); fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        if 2 * tp + fp + fn:
            values.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(values))


def table(pred, y, unit, units, classes):
    return np.array([[[((pred == c) & (y == c) & (unit == u)).sum(), ((pred == c) & (y != c) & (unit == u)).sum(),
                       ((pred != c) & (y == c) & (unit == u)).sum()] for c in classes] for u in units], float)


def f1_from(t):
    den = 2 * t[..., 0] + t[..., 1] + t[..., 2]
    return np.nanmean(np.where(den > 0, 2 * t[..., 0] / np.where(den > 0, den, 1), np.nan), axis=-1)


def holm(ps):
    order = np.argsort(ps); out = np.empty(len(ps)); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j])); out[j] = run
    return out.tolist()


def boot_summary(point, boot):
    p = min(1.0, 2 * (min((boot <= 0).sum(), (boot >= 0).sum()) + 1) / (len(boot) + 1))
    return {"difference": float(point), "ci": np.quantile(boot, [0.025, 0.975]).round(5).tolist(), "p": float(p)}


def sign_flip(d):
    """Exact two-sided sign-flip test on the mean of paired per-unit differences."""
    d = np.asarray(d, float)
    all_means = np.array([np.mean(d * np.array(s)) for s in itertools.product((1, -1), repeat=len(d))])
    return float(np.mean(np.abs(all_means) >= abs(d.mean()) - 1e-15))


def true_events(y, rec, frame, wanted):
    out, start = [], 0
    for i in range(1, len(y) + 1):
        if i == len(y) or y[i] != y[start] or rec[i] != rec[i - 1] or frame[i] != frame[i - 1] + 1:
            if y[start] in wanted:
                out.append((start, i))
            start = i
    return out


def latency(pred, delay, y, frame, s, e, fps, run=1):
    """Seconds from the true onset to the emission of the label that completes the first `run` consecutive correct
    samples of the event. delay is per sample, in samples. NaN if the event has no such run."""
    best, length = np.inf, 0
    for i in range(s, e):
        length = length + 1 if pred[i] == y[i] else 0
        if length >= run:
            when = max(frame[j] + delay[j] for j in range(i - run + 1, i + 1))
            best = min(best, (when - frame[s]) / fps)
    return best if np.isfinite(best) else np.nan


def events_report(decisions, y, rec, frame, wanted, fps, unit):
    events = true_events(y, rec, frame, wanted)
    out = {"events": len(events), "definitions": {}}
    for run, name in ((1, "first correct sample (pre-specified)"), (3, "3 consecutive correct"), (5, "5 consecutive correct")):
        lat = {m: np.array([latency(p, d, y, frame, s, e, fps, run) for s, e in events]) for m, (p, d) in decisions.items()}
        common = np.all([~np.isnan(v) for v in lat.values()], axis=0)
        row = {}
        for m, v in lat.items():
            censored = np.where(np.isnan(v), np.inf, v)
            row[m] = {"found": float(np.mean(~np.isnan(v))), "median_found": float(np.nanmedian(v)),
                      "median_missed_as_never": float(np.median(censored)), "median_common": float(np.median(v[common])),
                      "within_0.2s_of_all": float(np.mean(censored <= 0.2 + 1e-9)),
                      "within_0.5s_of_all": float(np.mean(censored <= 0.5 + 1e-9)),
                      "within_1s_of_all": float(np.mean(censored <= 1.0 + 1e-9))}
        diff = lat[PRIMARY][common] - lat[FIXED][common]
        row["paired_primary_minus_fixed"] = {"n": int(common.sum()), "median": float(np.median(diff)),
                                             "later": float(np.mean(diff > 1e-9)), "earlier": float(np.mean(diff < -1e-9))}
        out["definitions"][name] = row
    return out


def activity():
    import har_study as har
    z = zipfile.ZipFile(har.ZIP)
    rows = np.loadtxt(io.BytesIO(z.read("RawData/labels.txt")), dtype=int)
    d = np.load(har.OUT / "test.npz")
    lab = np.full(d["probs"].shape[1], -100)
    start_of = {}
    for exp in np.unique(d["recording"]):
        start_of[exp] = int(np.flatnonzero(d["recording"] == exp)[0])
    raw_transitions = 0
    for exp, user, act, a, b in rows:
        if user in har.TEST_SUBJECTS:
            lab[start_of[exp] + a - 1: start_of[exp] + b] = act - 1
            raw_transitions += act >= 7
    keep = (lab >= 0) & ~np.isnan(d["probs"]).any(axis=(0, 2))
    P, y = d["probs"][:, keep].astype(float), lab[keep]
    subject, rec, frame = d["subject"][keep], d["recording"][keep], d["frame"][keep]
    sys.modules["__main__"].BoostedFixed = har.BoostedFixed
    fitted, _ = pickle.loads((har.OUT / "policies.pkl").read_bytes())
    knobs = json.loads((REV / "HAR_Replication/lock_manifest.json").read_text())["knobs"]
    decisions = {}
    for name in (PRIMARY, THRESHOLD, FIXED):
        pol = fitted[name]; prep = pol.prepare(P)
        rung = pol.choose(prep, int(knobs[name]) if name == FIXED else knobs[name])
        decisions[name] = (pol.emit(prep, rung), har.LOOKS[rung])
    units = np.array(sorted(set(subject))); classes = range(12)
    tabs = {m: table(p, y, subject, units, classes) for m, (p, _) in decisions.items()}
    rng = np.random.default_rng(7)                                       # deliberately not the study's seed
    draws = rng.integers(0, len(units), (10000, len(units)))
    res = {"test_subjects": len(units), "samples": int(len(y)), "transition_events_in_label_file": int(raw_transitions),
           "transition_share": float(np.isin(y, har.TRANSITIONS).mean()),
           "pooled_f1": {m: f1_pooled(p, y, classes) for m, (p, _) in decisions.items()},
           "mean_delay_s": {m: float(dl.mean() / har.FPS) for m, (_, dl) in decisions.items()}}
    tr = np.isin(y, har.TRANSITIONS)
    pd_ = decisions[PRIMARY][1] / har.FPS
    res["delay_transition_other_s"] = [float(pd_[tr].mean()), float(pd_[~tr].mean())]
    per_subject = {}
    for other, label in ((THRESHOLD, "H1"), (FIXED, "H2")):
        boot = f1_from(tabs[PRIMARY][draws].sum(1)) - f1_from(tabs[other][draws].sum(1))
        res[label] = boot_summary(res["pooled_f1"][PRIMARY] - res["pooled_f1"][other], boot)
        per_subject[label] = [f1_pooled(decisions[PRIMARY][0][subject == u], y[subject == u], classes)
                              - f1_pooled(decisions[other][0][subject == u], y[subject == u], classes) for u in units]
    sums = np.array([[[pd_[(subject == u) & m].sum(), ((subject == u) & m).sum()] for m in (tr, ~tr)] for u in units])
    gap = lambda s: s[..., 0, 0] / s[..., 0, 1] - s[..., 1, 0] / s[..., 1, 1]
    res["H3"] = boot_summary(gap(sums.sum(0)), gap(sums[draws].sum(1)))
    per_subject["H3"] = [float(gap(s)) for s in sums]
    events = true_events(y, rec, frame, har.TRANSITIONS)
    lat = {m: np.array([latency(*decisions[m], y, frame, s, e, har.FPS) for s, e in events]) for m in (PRIMARY, FIXED)}
    who = np.array([subject[s] for s, _ in events])
    boot = []
    for dr in draws:
        a = np.concatenate([lat[PRIMARY][who == units[i]] for i in dr]); b = np.concatenate([lat[FIXED][who == units[i]] for i in dr])
        boot.append(np.nanmedian(a) - np.nanmedian(b))
    res["H4"] = boot_summary(np.nanmedian(lat[PRIMARY]) - np.nanmedian(lat[FIXED]), np.array(boot))
    per_subject["H4"] = [float(np.nanmedian(lat[PRIMARY][who == u]) - np.nanmedian(lat[FIXED][who == u])) for u in units]
    res["holm_H1_H2"] = holm([res["H1"]["p"], res["H2"]["p"]]); res["holm_H3_H4"] = holm([res["H3"]["p"], res["H4"]["p"]])
    res["per_subject"] = {k: {"values": np.round(v, 4).tolist(), "positive": int(np.sum(np.array(v) > 0)),
                              "mean": float(np.mean(v)), "exact_sign_flip_p": sign_flip(v)} for k, v in per_subject.items()}
    res["events"] = events_report(decisions, y, rec, frame, har.TRANSITIONS, har.FPS, subject)
    return res


def mouse(which):
    z = np.load(REV / f"Independent_Validation/{which}/predictions.npz", allow_pickle=True)
    y, video, frame = z["y"], z["session"].astype(str), z["frame"]
    classes = [str(c) for c in np.load(ROOT / "outputs/adaptive/mouse.npz", allow_pickle=True)["classes"]]
    behaviors = [i for i, c in enumerate(classes) if c != "other"]
    looks = np.array([0, 3, 6, 10, 15, 31])
    decisions = {m: (z[f"{m}|3|pred"].astype(int), looks[z[f"{m}|3|rung"].astype(int)]) for m in (PRIMARY, THRESHOLD, FIXED)}
    units = np.unique(video)
    index = np.searchsorted(units, video)
    tabs = {}
    for m, (p, _) in decisions.items():
        t = np.zeros((len(units), len(behaviors), 3))
        for k, c in enumerate(behaviors):
            for j, mask in enumerate(((p == c) & (y == c), (p == c) & (y != c), (p != c) & (y == c))):
                t[:, k, j] = np.bincount(index[mask], minlength=len(units))
        tabs[m] = t
    draws = np.random.default_rng(7).integers(0, len(units), (10000, len(units)))
    res = {"videos": len(units), "frames": int(len(y)),
           "pooled_f1": {m: f1_pooled(p, y, behaviors) for m, (p, _) in decisions.items()},
           "mean_delay_s": {m: float(dl.mean() / 30) for m, (_, dl) in decisions.items()}}
    ps = []
    for other, label in ((THRESHOLD, "vs_threshold"), (FIXED, "vs_fixed")):
        boot = f1_from(tabs[PRIMARY][draws].sum(1)) - f1_from(tabs[other][draws].sum(1))
        res[label] = boot_summary(res["pooled_f1"][PRIMARY] - res["pooled_f1"][other], boot)
        res[label]["videos_better"] = int((f1_from(tabs[PRIMARY]) > f1_from(tabs[other])).sum())
        ps.append(res[label]["p"])
    res["holm"] = holm(ps)
    res["events"] = {classes[c]: events_report(decisions, y, video, frame, [c], 30.0, video) for c in behaviors
                     if classes[c] in ("attack", "mount")}
    return res


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    result = {"activity": activity(), "mouse_task2": mouse("task2"), "mouse_task1_test": mouse("task1_test")}
    (out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    a = result["activity"]
    print(json.dumps({k: v for k, v in a.items() if k != "events"}))
    for name, e in [("activity", a["events"])] + [(f"{s}:{k}", v) for s in ("mouse_task2", "mouse_task1_test") for k, v in result[s]["events"].items()]:
        print(f"\n== {name}: {e['events']} events")
        for dname, row in e["definitions"].items():
            print(" ", dname, "| paired", row["paired_primary_minus_fixed"])
            for m in (PRIMARY, THRESHOLD, FIXED):
                print("    %-32s " % m + " ".join(f"{k}={v:.3f}" for k, v in row[m].items()))
    for s in ("mouse_task2", "mouse_task1_test"):
        print(s, json.dumps({k: v for k, v in result[s].items() if k != "events"}))


if __name__ == "__main__":
    main()
