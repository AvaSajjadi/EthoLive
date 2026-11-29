"""Fly delay ladders under strictly causal preprocessing, and per-seed ladder outputs for every dataset.

Training reuses scripts/lookahead_sweep.py unchanged (same recipe, seeds, folds, epoch rule); only the fly feature
tables are rebuilt with preprocessing="causal" and everything is written to outputs/causal/. The original tables and
checkpoints are not touched. Mouse ladders are not retrained: causal features are bit-identical on the mouse train
and validation sessions (Experiments/Causal_Preprocessing/causal_feature_equality.csv).

Not changed, because neither affects what an evaluated frame can see at inference time:
  the frame-branch starting weights (fitted on training tracker points), and the camera scale of the Boy meets boy
  TRAINING movies (estimated from the whole training movie).

    python scripts/causal_ladders.py train --data fights --fold 3
    python scripts/causal_ladders.py extract --data fights --fold 3      (also: --data mouse)

Uses validation / development recordings only. No test recording is read.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import adaptive_extract as ax                                           # noqa: E402
import lookahead_sweep as lw                                            # noqa: E402
import train_fly_eyes2 as te                                            # noqa: E402
import train_fly_v2 as v2                                               # noqa: E402
from etholive import scope_model as sm                                  # noqa: E402
from etholive import scopescore_fly as sf                               # noqa: E402

ORIGINAL = ROOT / "outputs/paper/lookahead"
CAUSAL = ROOT / "outputs/causal/lookahead"
EYES_CAUSAL = ROOT / "data/processed_fly/eyes2_causal"
OUT_PROBS = ROOT / "outputs/causal/adaptive"


def use_causal_fly():
    EYES_CAUSAL.mkdir(parents=True, exist_ok=True)
    for poses in (ROOT / "data/processed_fly/eyes2").glob("*[0-9].parquet"):
        link = EYES_CAUSAL / poses.name
        if not link.exists():
            link.symlink_to(poses)
    te.EYES = EYES_CAUSAL
    v2.PARAMS = sf.FlyParams(preprocessing="causal")
    lw.OUT = CAUSAL


def copy_starts(folder_name):
    """Reuse the original frame-branch starting weights."""
    src, dst = ORIGINAL / folder_name, CAUSAL / folder_name
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.rglob("*.joblib"):
        target = dst / f.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)


class Recorder:
    """Wraps a trained team so that extraction also keeps every seed's probabilities."""

    def __init__(self):
        self.seeds = []

    def team_probs(self, team, x):
        with torch.no_grad():
            each = torch.stack([torch.softmax(net(torch.from_numpy(x)[None])[0], dim=-1) for net in team.nets])
            mean = torch.softmax(team(torch.from_numpy(x)[None])[0], dim=-1)
        self.seeds.append(each.numpy().astype(np.float32))
        return mean.numpy()


def extract(data, fold):
    if data == "mouse":
        lw.OUT = ORIGINAL
        call = ax.mouse
    else:
        use_causal_fly()
        call = (lambda: ax.fights(int(fold))) if data == "fights" else (lambda: ax.courtship(fold))
    rec = Recorder()
    ax.team_probs = rec.team_probs
    d = call()
    # the recorder saw the sessions in order, rung by rung: rebuild (rungs, seeds, frames, classes), aligned like probs
    n_sessions = len(rec.seeds) // len(d["looks"])
    per_rung = []
    for r, k in enumerate(d["looks"]):
        chunks = []
        for s in range(n_sessions):
            p = rec.seeds[r * n_sessions + s]
            aligned = np.full_like(p, np.nan)
            if k < p.shape[1]:
                aligned[:, : p.shape[1] - k] = p[:, k:]
            chunks.append(aligned)
        per_rung.append(np.concatenate(chunks, axis=1))
    d["probs_seeds"] = np.stack(per_rung)
    OUT_PROBS.mkdir(parents=True, exist_ok=True)
    name = data + (f"_fold{fold}" if fold else "")
    np.savez_compressed(OUT_PROBS / f"{name}.npz", **d)
    original = ROOT / f"outputs/adaptive/{name}.npz"
    if original.is_file():
        old = np.load(original, allow_pickle=True)["probs"]
        same = old.shape == d["probs"].shape
        diff = float(np.nanmax(np.abs(old - d["probs"]))) if same else float("nan")
        print(json.dumps({"name": name, "same_shape_as_original": same, "max_abs_prob_difference": diff}))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("train", "extract"))
    ap.add_argument("--data", required=True, choices=("mouse", "fights", "courtship"))
    ap.add_argument("--fold")
    a = ap.parse_args()
    if a.action == "extract":
        return extract(a.data, a.fold)
    if a.data == "mouse":
        raise SystemExit("mouse ladders need no retraining (identical features)")
    use_causal_fly()
    copy_starts(f"{a.data}_fold{a.fold}")
    CAUSAL.mkdir(parents=True, exist_ok=True)
    lw.run_fights(int(a.fold)) if a.data == "fights" else lw.run_courtship(a.fold)


if __name__ == "__main__":
    sys.exit(main())
