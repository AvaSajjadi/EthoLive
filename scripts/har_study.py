"""Replication of the delay-policy study on UCI HAPT (see Experiments/HAR_Replication/PROTOCOL.md).

    python scripts/har_study.py train     networks (labels of training and development subjects only)
    python scripts/har_study.py lock      fit every policy on development subjects; fingerprint everything
    python scripts/har_study.py score     load the test labels and score, once
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from etholive import adaptive as ad, policies as po                         # noqa: E402
from etholive import model as etholive                                      # noqa: E402
from posthoc_early_classification import Calimera, EconomyGamma             # noqa: E402

ZIP = ROOT / "data/raw/hapt_uci341/hapt.zip"
ZIP_SHA = "4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09"
OUT = ROOT / "outputs/har"
REV = ROOT / "study/Experiments/HAR_Replication"
TEST_SUBJECTS = (2, 4, 9, 10, 12, 13, 18, 20, 24)
FPS, LOOKS, WINDOW = 50.0, np.array([0, 5, 10, 17, 25, 52]), 63
CLASSES = ["walk", "walk_up", "walk_down", "sit", "stand", "lie", "stand_to_sit", "sit_to_stand", "sit_to_lie",
           "lie_to_sit", "stand_to_lie", "lie_to_stand"]
TRANSITIONS = list(range(6, 12))
BEHAVIORS, NO_BACKGROUND = list(range(12)), 11     # all 12 classes are scored; the F1 rule (unused here) needs an index
BUDGET, N_BOOT, SEED = 5, 10000, 20261127
POLICIES = ("fixed_delay", "calibrated_confidence_threshold", "raw_confidence_threshold", "patience",
            "uniform_reward_stopping", "history_accuracy_stopping", "history_accuracy_stopping_ridge")


def signals():
    """{(experiment, subject): (T, 6) float32}. No labels."""
    assert hashlib.sha256(ZIP.read_bytes()).hexdigest() == ZIP_SHA
    z = zipfile.ZipFile(ZIP)
    out = {}
    for name in z.namelist():
        if name.startswith("RawData/acc_"):
            exp, user = int(name[len("RawData/acc_exp"):][:2]), int(name.split("user")[1][:2])
            acc = np.loadtxt(io.BytesIO(z.read(name)), dtype=np.float32)
            gyro = np.loadtxt(io.BytesIO(z.read(name.replace("acc_", "gyro_"))), dtype=np.float32)
            out[exp, user] = np.concatenate([acc, gyro], axis=1)
    return out


def labels(data, subjects):
    """Per-sample labels (-100 unlabeled) for the recordings of the given subjects ONLY."""
    z = zipfile.ZipFile(ZIP)
    table = np.loadtxt(io.BytesIO(z.read("RawData/labels.txt")), dtype=int)
    out = {key: np.full(len(x), -100, np.int64) for key, x in data.items() if key[1] in subjects}
    for exp, user, activity, start, end in table:
        if user in subjects:
            out[exp, user][start - 1:end] = activity - 1
    return out


def split():
    rest = sorted(set(range(1, 31)) - set(TEST_SUBJECTS))
    dev = rest[2::3]
    return [s for s in rest if s not in dev], dev, list(TEST_SUBJECTS)


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Shifted(etholive.BehaviorNet):
    """Frame branch reads sample t - shift while the labels are moved `shift` samples later."""

    def __init__(self, shift):
        super().__init__(6, len(CLASSES), 64, 0.1, (1, 2, 4, 8, 16))
        self.shift = shift

    def forward(self, x):
        f = self.frame(x)
        if self.shift:
            k = min(self.shift, f.shape[1])
            f = torch.cat([f[:, :1].expand(-1, k, -1), f[:, :f.shape[1] - k]], dim=1)
        return f + self.memory(x)


def moved(y, k):
    out = np.full_like(y, -100)
    if k < len(y):
        out[k:] = y[:len(y) - k]
    return out


def probabilities(net, x):
    with torch.no_grad():
        return torch.softmax(net(torch.from_numpy(x)[None])[0], dim=-1).numpy()


def macro(pred, y):
    return ad.macro_f1(pred, y, BEHAVIORS)[0]


def train_one(x_train, y_train, x_dev, y_dev, k, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev_ = device()
    net = Shifted(k).to(dev_)
    ys = {key: moved(y, k) for key, y in y_train.items()}
    yv = {key: moved(y, k) for key, y in y_dev.items()}
    counts = np.bincount(np.concatenate([y[y >= 0] for y in ys.values()]), minlength=len(CLASSES))
    weights = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32, device=dev_)
    loss_fn = nn.CrossEntropyLoss(weight=weights, ignore_index=-100)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    keys = list(ys)
    X = [torch.from_numpy(x_train[key]).to(dev_) for key in keys]
    Y = [torch.from_numpy(ys[key]).to(dev_) for key in keys]
    lengths = np.array([len(y) for y in ys.values()], float)
    best, waited = None, 0
    for epoch in range(1, 41):
        net.train()
        for _ in range(300):
            which = rng.choice(len(keys), size=32, p=lengths / lengths.sum())
            starts = [int(rng.integers(0, int(lengths[i]) - 256)) for i in which]
            xb = torch.stack([X[i][s:s + 256] for i, s in zip(which, starts)])
            yb = torch.stack([Y[i][s:s + 256] for i, s in zip(which, starts)])
            loss = loss_fn(net(xb).reshape(-1, len(CLASSES)), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = np.concatenate([net(torch.from_numpy(x_dev[key])[None].to(dev_))[0].argmax(1).cpu().numpy() for key in yv])
        truth = np.concatenate(list(yv.values()))
        score = macro(pred[truth >= 0], truth[truth >= 0])
        if best is None or score > best[0]:
            best, waited = (score, epoch, {a: v.detach().cpu().clone() for a, v in net.state_dict().items()}), 0
        else:
            waited += 1
            if waited >= 6:
                break
    return {"state": best[2], "dev_macro_f1": best[0], "epoch": best[1], "shift": k, "seed": seed}


def prepared():
    data = signals()
    tr, dev, _ = split()
    stack = np.concatenate([x for key, x in data.items() if key[1] in tr])
    mean, std = stack.mean(0), stack.std(0) + 1e-8
    return {key: ((x - mean) / std).astype(np.float32) for key, x in data.items()}, mean, std


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    x, mean, std = prepared()
    tr, dev, _ = split()
    y = labels(x, set(tr) | set(dev))
    x_tr = {k: v for k, v in x.items() if k[1] in tr}
    x_dv = {k: v for k, v in x.items() if k[1] in dev}
    np.savez(OUT / "normalization.npz", mean=mean, std=std)
    for k in LOOKS:
        for seed in range(3):
            path = OUT / f"k{k}_seed{seed}.pt"
            if path.is_file():
                continue
            t0 = time.time()
            blob = train_one(x_tr, {a: y[a] for a in x_tr}, x_dv, {a: y[a] for a in x_dv}, int(k), seed)
            torch.save(blob, path)
            print(f"delay {k} seed {seed}: dev F1 {blob['dev_macro_f1']:.3f} at epoch {blob['epoch']} ({time.time() - t0:.0f} s)",
                  flush=True)
    # outputs for development and test recordings; the test labels are NOT loaded
    for name, subjects in (("dev", dev), ("test", list(TEST_SUBJECTS))):
        keys = sorted(k for k in x if k[1] in subjects)
        rungs = []
        for k in LOOKS:
            nets = []
            for seed in range(3):
                blob = torch.load(OUT / f"k{k}_seed{seed}.pt", map_location="cpu", weights_only=False)
                net = Shifted(int(k))
                net.load_state_dict(blob["state"])
                nets.append(net.eval())
            chunks = []
            for key in keys:
                p = np.mean([probabilities(n, x[key]) for n in nets], axis=0)
                aligned = np.full_like(p, np.nan)
                aligned[:len(p) - k] = p[k:]
                chunks.append(aligned)
            rungs.append(np.concatenate(chunks).astype(np.float32))
        np.savez_compressed(OUT / f"{name}.npz", probs=np.stack(rungs),
                            recording=np.concatenate([np.full(len(x[k]), k[0]) for k in keys]),
                            subject=np.concatenate([np.full(len(x[k]), k[1]) for k in keys]),
                            frame=np.concatenate([np.arange(len(x[k])) for k in keys]))
    print("outputs written (test without labels)", flush=True)


def dataset(name, subjects):
    d = np.load(OUT / f"{name}.npz")
    x = {key: np.zeros(0) for key in ()}
    data = signals()
    y = labels(data, set(subjects))
    keys = sorted(y, key=lambda k: k)
    truth = np.concatenate([y[k] for k in keys])
    assert (np.concatenate([np.full(len(y[k]), k[0]) for k in keys]) == d["recording"]).all()
    keep = (truth >= 0) & ~np.isnan(d["probs"]).any(axis=(0, 2))
    return {"P": d["probs"][:, keep].astype(float), "y": truth[keep], "subject": d["subject"][keep],
            "recording": d["recording"][keep], "frame": d["frame"][keep]}


def make(name):
    if name == "calimera_style":
        return Calimera(LOOKS, BEHAVIORS, NO_BACKGROUND, FPS)
    if name == "economy_gamma_style":
        return EconomyGamma(LOOKS, BEHAVIORS, NO_BACKGROUND, FPS)
    return po.make(name, LOOKS, BEHAVIORS, NO_BACKGROUND, FPS)


class BoostedFixed:
    def __init__(self, P, y):
        self.base = po.Base(LOOKS, BEHAVIORS, NO_BACKGROUND, FPS)
        cal = self.base.fit_base(P, y)
        self.model = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_leaf_nodes=15,
                                                    min_samples_leaf=500, l2_regularization=1.0, early_stopping=False,
                                                    random_state=0).fit(po.history_features(cal, 1), y)

    def predict(self, P):
        return self.model.predict(po.history_features(self.base.calibrate(P), 1))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def locked_files():
    files = [ROOT / "etholive/policies.py", ROOT / "etholive/adaptive.py", ROOT / "scripts/har_study.py",
             ROOT / "scripts/posthoc_early_classification.py", OUT / "dev.npz", OUT / "test.npz", OUT / "policies.pkl",
             REV / "PROTOCOL.md"]
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def lock():
    if (REV / "lock_manifest.json").exists():
        raise SystemExit("already locked")
    _, dev, _ = split()
    d = dataset("dev", dev)
    fitted, knobs = {}, {}
    for name in POLICIES + ("calimera_style", "economy_gamma_style"):
        policy = make(name).fit(d["P"], d["y"])
        prep = policy.prepare(d["P"])
        knobs[name] = 1 if name == "fixed_delay" else float(po.select_for_budget(policy, prep, BUDGET)[0])
        if hasattr(policy, "cache"):
            policy.halters(knobs[name])
        fitted[name] = policy
        print("fitted", name, flush=True)
    boosted = BoostedFixed(d["P"], d["y"])
    (OUT / "policies.pkl").write_bytes(pickle.dumps((fitted, boosted)))
    (REV / "lock_manifest.json").write_text(json.dumps(
        {"locked_at": datetime.now().astimezone().isoformat(timespec="seconds"), "knobs": knobs,
         "sha256": locked_files()}, indent=2) + "\n")
    print("locked")


def onsets(pred, rung, d):
    """Per true transition bout: (subject, seconds from bout start to emission of its first correct label or NaN)."""
    y, rec, frame = d["y"], d["recording"], d["frame"]
    start = np.r_[True, (rec[1:] != rec[:-1]) | (np.diff(frame) != 1) | (y[1:] != y[:-1])]
    first = np.flatnonzero(start)
    out = []
    for s, e in zip(first, np.r_[first[1:], len(y)]):
        if y[s] in TRANSITIONS:
            hit = np.flatnonzero(pred[s:e] == y[s])
            emitted = frame[s:e][hit] + LOOKS[rung[s:e][hit]]
            out.append((d["subject"][s], (emitted.min() - frame[s]) / FPS if len(hit) else np.nan))
    return pd.DataFrame(out, columns=["subject", "latency"])


def score():
    if (REV / "primary.json").exists():
        raise SystemExit("already scored; not scored again")
    manifest = json.loads((REV / "lock_manifest.json").read_text())
    changed = [k for k, v in manifest["sha256"].items() if sha(ROOT / k) != v]
    if changed:
        raise SystemExit(f"locked files changed: {changed}")
    fitted, boosted = pickle.loads((OUT / "policies.pkl").read_bytes())
    d = dataset("test", TEST_SUBJECTS)
    y = d["y"]
    decisions, rows = {}, []
    for name, policy in fitted.items():
        prep = policy.prepare(d["P"])
        knob = manifest["knobs"][name]
        rung = policy.choose(prep, int(knob) if name == "fixed_delay" else knob)
        decisions[name] = (policy.emit(prep, rung), rung)
    decisions["boosted_fixed_delay"] = (boosted.predict(d["P"]), np.ones(len(y), int))
    transition = np.isin(y, TRANSITIONS)
    for name, (pred, rung) in decisions.items():
        delay = LOOKS[rung] / FPS
        o = onsets(pred, rung, d)
        rows.append({"method": name, "macro_f1": macro(pred, y),
                     "transition_f1": ad.macro_f1(pred, y, TRANSITIONS)[0], "accuracy": float((pred == y).mean()),
                     "mean_s": delay.mean(), "p90_s": np.quantile(delay, 0.9),
                     "mean_s_transition": delay[transition].mean(), "mean_s_other": delay[~transition].mean(),
                     "transition_bouts": len(o), "bouts_found": float(o.latency.notna().mean()),
                     "median_onset_latency_s": float(o.latency.median())})
    res = pd.DataFrame(rows)
    res.to_csv(REV / "results.csv", index=False)
    subjects = np.array(sorted(set(d["subject"])))
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(subjects), size=(N_BOOT, len(subjects)))
    who = np.searchsorted(subjects, d["subject"])

    def counts(pred):
        out = np.zeros((len(subjects), 12, 3))
        for c in range(12):
            for j, mask in enumerate(((pred == c) & (y == c), pred == c, y == c)):
                out[:, c, j] = np.bincount(who[mask], minlength=len(subjects))
        return out

    def f1(c):
        denom = c[..., 1] + c[..., 2]
        return np.nanmean(np.where(denom > 0, 2 * c[..., 0] / np.maximum(denom, 1), np.nan), axis=-1)

    def summarise(point, boot, label):
        p = min(1.0, 2 * min((np.sum(boot <= 0) + 1), (np.sum(boot >= 0) + 1)) / (len(boot) + 1))
        return {"test": label, "difference": float(point), "ci_low": float(np.quantile(boot, 0.025)),
                "ci_high": float(np.quantile(boot, 0.975)), "p_two_sided": float(p)}

    primary = counts(decisions["history_accuracy_stopping"][0])
    family_a = []
    for other, label in (("calibrated_confidence_threshold", "H1 F1: primary - threshold"),
                         ("fixed_delay", "H2 F1: primary - fixed")):
        c = counts(decisions[other][0])
        boot = f1(primary[draws].sum(1)) - f1(c[draws].sum(1))
        family_a.append(summarise(f1(primary.sum(0)) - f1(c.sum(0)), boot, label))
    pred, rung = decisions["history_accuracy_stopping"]
    delay = LOOKS[rung] / FPS
    sums = np.array([[delay[(who == i) & m].sum(), ((who == i) & m).sum()] for i in range(len(subjects))
                     for m in (transition, ~transition)]).reshape(len(subjects), 2, 2)
    gap = lambda s: s[..., 0, 0] / s[..., 0, 1] - s[..., 1, 0] / s[..., 1, 1]
    family_b = [summarise(gap(sums.sum(0)), gap(sums[draws].sum(1)), "H3 delay: transition - other (primary)")]
    mine, base = onsets(*decisions["history_accuracy_stopping"], d), onsets(*decisions["fixed_delay"], d)
    a = [mine[mine.subject == s].latency.dropna().to_numpy() for s in subjects]
    b = [base[base.subject == s].latency.dropna().to_numpy() for s in subjects]
    boot = np.array([np.median(np.concatenate([a[i] for i in t])) - np.median(np.concatenate([b[i] for i in t]))
                     for t in draws])
    family_b.append(summarise(np.median(np.concatenate(a)) - np.median(np.concatenate(b)), boot,
                              "H4 onset latency: primary - fixed"))
    for family in (family_a, family_b):
        running = 0.0
        for i, j in enumerate(np.argsort([t["p_two_sided"] for t in family])):
            running = max(running, min(1.0, (len(family) - i) * family[j]["p_two_sided"]))
            family[j]["p_holm"] = running
    summary = {"scored_at": datetime.now().astimezone().isoformat(timespec="seconds"), "test_subjects": len(subjects),
               "samples": int(len(y)), "family_a": family_a, "family_b": family_b}
    (REV / "primary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(res.round(4).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    {"train": train, "lock": lock, "score": score}[sys.argv[1]]()
