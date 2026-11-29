"""Probabilities of the delay ladder, aligned to the labelled frame. Validation data only; no training.

For each dataset and each delay K in (0, 3, 6, 10, 15, 31) frames, the three-seed team trained by
scripts/lookahead_sweep.py is run once over the whole (unshifted) validation session. Its output at frame f uses frames
up to f and predicts the label of frame t = f - K, so it is stored at index t. The last K frames of a session get no
delay-K prediction (NaN). Writes outputs/adaptive/<data>.npz with
    probs   (n_K, N, C)  float32, aligned to target frames
    labels  (N,)         class index, -100 = not scored
    session (N,)         session id per frame
    frame   (N,)
    looks   (n_K,)       delays in frames
    classes (C,)         class names (order of the model file)

    python scripts/adaptive_extract.py --data mouse | courtship --fold A | courtship --fold B | fights --fold 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import lookahead_sweep as lw                                            # noqa: E402
from etholive import scope_model as sm                                  # noqa: E402

OUT = ROOT / "outputs/adaptive"


def team_probs(team, x):
    with torch.no_grad():
        return torch.softmax(team(torch.from_numpy(x)[None])[0], dim=-1).numpy()


def ladder(folder, feats, sessions, labels_by_session, classes, **kw):
    """Run every K team over unshifted features; returns the npz dict."""
    looks = list(lw.LOOKS)
    probs, lab, sess, frm = None, [], [], []
    per_k = []
    for k in looks:
        team, norm, info = lw.train_arm(folder, k, None, None, None, None, **kw)
        assert list(info["classes"]) == list(classes), (info["classes"], classes)
        arrays = sm.session_arrays(feats, None, sessions, info["feature_columns"], norm, classes=classes)
        chunks = []
        for sid in sessions:
            x, _, table = arrays[sid]
            p = team_probs(team, x)
            aligned = np.full_like(p, np.nan)
            if k < len(p):
                aligned[: len(p) - k] = p[k:]
            chunks.append(aligned)
            if k == looks[0]:
                f = table["frame"].to_numpy()
                lab.append(labels_by_session(sid, f))
                sess.append(np.full(len(f), sid, dtype=object))
                frm.append(f)
        per_k.append(np.concatenate(chunks).astype(np.float32))
        print(f"  K {k}: {per_k[-1].shape}", flush=True)
    return {"probs": np.stack(per_k), "labels": np.concatenate(lab).astype(np.int64),
            "session": np.concatenate(sess).astype(str), "frame": np.concatenate(frm).astype(np.int64),
            "looks": np.array(looks), "classes": np.array(classes)}


def label_lookup(labels, classes):
    by = {sid: g.set_index("frame")["label"] for sid, g in labels.groupby("session")}

    def f(sid, frames):
        s = by[sid].reindex(frames)
        codes = pd.Categorical(s, categories=list(classes)).codes.astype(np.int64)
        return np.where(codes < 0, -100, codes)
    return f


def mouse():
    from etholive.calms21 import check_manifest
    man = check_manifest(json.loads((ROOT / "splits/split_manifest.json").read_text()))
    val = sorted(man["validation"])
    feats = pd.read_parquet(ROOT / "data/processed_scope/geometry_swap_smooth.parquet")
    feats = feats[feats["session"].isin(val)]
    labels = pd.read_parquet(ROOT / "data/processed/labels.parquet")
    labels = labels[labels["session"].isin(val)]
    classes = list(sm.sp.MOUSE.classes)
    return ladder(lw.OUT / "mouse", feats, val, label_lookup(labels, classes), classes,
                  width=64, dilations=(1, 2, 4, 8, 16))


def courtship(fold):
    import train_fly_courtship as tc
    feats, labels = tc.tables()
    man = tc.manifest(fold)
    val = sorted(man["validation"])
    classes = list(tc.PACK.classes)
    return ladder(lw.OUT / f"courtship_fold{fold}", feats[feats["session"].isin(val)], val,
                  label_lookup(labels[labels["session"].isin(val)], classes), classes, species=tc.PACK)


def fights(fold):
    import train_fly_eyes2 as te
    import train_fly_lookahead as tl
    from etholive import flyvsfly as fv
    _, _, _, agg_f, agg_l, _ = te.fold_data(fold, True)
    am, _ = tl.FOLDS[fold]
    sid = fv.session_id(am)
    feats = te.features(f"agg{am}")
    feats = feats[feats["session"] == sid]
    classes = list(sm.sp.FLY.classes)
    return ladder(lw.OUT / f"fights_fold{fold}", feats, [sid], label_lookup(agg_l[agg_l["session"] == sid], classes),
                  classes, species=sm.sp.FLY)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, choices=["mouse", "courtship", "fights"])
    ap.add_argument("--fold", default=None)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    d = mouse() if a.data == "mouse" else courtship(a.fold) if a.data == "courtship" else fights(int(a.fold))
    name = a.data + (f"_fold{a.fold}" if a.fold else "")
    np.savez_compressed(OUT / f"{name}.npz", **d)
    ok = d["labels"] >= 0
    print(f"wrote {name}.npz: {ok.sum()} labelled frames, {len(set(d['session']))} sessions, classes {list(d['classes'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
