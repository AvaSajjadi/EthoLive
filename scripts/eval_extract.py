"""Mouse ladder outputs for evaluation recordings, with causal preprocessing. NO LABELS ARE WRITTEN.

    python scripts/eval_extract.py --set check     rebuild two validation sessions and compare with outputs/adaptive/mouse.npz
    python scripts/eval_extract.py --set task2     CalMS21 Task 2, both files (77 videos)
    python scripts/eval_extract.py --set task1_test

Writes outputs/eval/<set>.npz: probs (rungs, frames, classes), probs_seeds (rungs, 3, frames, classes), session,
frame, looks, classes. Labels are read only later, by scripts/locked_eval.py, after the protocol is locked.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import lookahead_sweep as lw                                                    # noqa: E402
from etholive import scope_model as sm, scopescore_mouse as sc                  # noqa: E402
from etholive.calms21 import _read_json, _sessions, check_manifest, load_calms21  # noqa: E402

OUT = ROOT / "outputs/eval"
FILES = {"task2": ["data/raw/calms21_task2/calms21_task2_train.json", "data/raw/calms21_task2/calms21_task2_test.json"],
         "task1_test": ["data/raw/calms21/calms21_task1_test.json"],
         "check": ["data/raw/calms21/calms21_task1_train.json"]}
PARAMS = sc.ScopeParams(keypoint_smoothing=True, preprocessing="causal")


def teams():
    out = []
    for k in lw.LOOKS:
        out.append(lw.train_arm(ROOT / "outputs/paper/lookahead/mouse", int(k), None, None, None, None,
                                width=64, dilations=(1, 2, 4, 8, 16)))
    return out


def one_session(ladder, feats, sid):
    probs, seeds = [], []
    for k, (team, norm, info) in zip(lw.LOOKS, ladder):
        x, _, table = sm.session_arrays(feats, None, [sid], info["feature_columns"], norm, classes=info["classes"])[sid]
        with torch.no_grad():
            tensor = torch.from_numpy(x)[None]
            mean = torch.softmax(team(tensor)[0], dim=-1).numpy()
            each = torch.stack([torch.softmax(net(tensor)[0], dim=-1) for net in team.nets]).numpy()
        a, b = np.full_like(mean, np.nan), np.full_like(each, np.nan)
        if k < len(mean):
            a[: len(mean) - k] = mean[k:]
            b[:, : len(mean) - k] = each[:, k:]
        probs.append(a.astype(np.float32))
        seeds.append(b.astype(np.float32))
    return np.stack(probs), np.stack(seeds), table["frame"].to_numpy(), list(info["classes"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", required=True, choices=sorted(FILES))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ladder = teams()
    parts = {k: [] for k in ("probs", "probs_seeds", "session", "frame")}
    only = None
    if a.set == "check":
        man = check_manifest(json.loads((ROOT / "splits/split_manifest.json").read_text()))
        only = sorted(man["validation"])[:2]
    for path in FILES[a.set]:
        recs = _sessions(_read_json(ROOT / path))
        for sid in sorted(recs) if only is None else only:
            t0 = time.time()
            poses, _labels_discarded = load_calms21({"g": {sid: recs[sid]}})
            feats = sc.session_features(poses, PARAMS)
            p, s, frames, classes = one_session(ladder, feats, sid)
            parts["probs"].append(p)
            parts["probs_seeds"].append(s)
            parts["session"].append(np.full(len(frames), sid))
            parts["frame"].append(frames)
            print(f"{sid}: {len(frames)} frames ({time.time() - t0:.0f} s)", flush=True)
            del poses, _labels_discarded, feats
            gc.collect()
        del recs
    d = {"probs": np.concatenate(parts["probs"], axis=1), "probs_seeds": np.concatenate(parts["probs_seeds"], axis=2),
         "session": np.concatenate(parts["session"]).astype(str), "frame": np.concatenate(parts["frame"]),
         "looks": np.array(lw.LOOKS), "classes": np.array(classes)}
    if a.set == "check":
        old = np.load(ROOT / "outputs/adaptive/mouse.npz", allow_pickle=True)
        keep = np.isin(old["session"].astype(str), only)
        ref = old["probs"][:, keep]
        same_nan = bool((np.isnan(ref) == np.isnan(d["probs"])).all())
        print(json.dumps({"frames": int(keep.sum()), "same_rows": bool((old["frame"][keep] == d["frame"]).all()),
                          "same_missing_pattern": same_nan,
                          "max_abs_prob_difference": float(np.nanmax(np.abs(ref - d["probs"])))}))
        return
    np.savez_compressed(OUT / f"{a.set}.npz", **d)
    print(f"wrote {a.set}.npz: {len(set(d['session']))} sessions, {d['probs'].shape[1]} frames, no labels")


if __name__ == "__main__":
    main()
