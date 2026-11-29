"""Fly pipeline information boundary: raw points after frame t + d must not change delay settings up to d.

Synthetic raw fly points (with gaps and head/abdomen swaps) -> swap fix -> quality flags -> features ->
normalisation -> the retrained causal delay networks. Camera-scale calibration is not part of this path: the
Aggression and Courtship recordings are processed without it (setup=None).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from etholive import scope_model as sm
from etholive import scopescore_fly as sf
from etholive.flyvsfly import FLIES, KEYPOINTS

ROOT = Path(__file__).resolve().parents[1]
LOOKS = (0, 3, 6, 10, 15, 31)
CAUSAL = sf.FlyParams(preprocessing="causal")


def raw_flies(n=260, seed=0, kind="clean"):
    rng = np.random.default_rng(seed)
    offsets = np.array([[0, 8], [0, 2], [0, -7], [-3, -9], [3, -9]], float)    # head, thorax, abdomen, wings
    centres = np.stack([np.cumsum(rng.normal(0, 0.6, (n, 2)), axis=0) + start for start in ((50, 70), (95, 75))], axis=1)
    xy = centres[:, :, None, :] + offsets[None, None] + rng.normal(0, 0.3, (n, 2, 5, 2))
    rows = pd.DataFrame([("s", FLIES[m], KEYPOINTS[k], t, t / 30.0, xy[t, m, k, 0], xy[t, m, k, 1], 0.9)
                         for t in range(n) for m in range(2) for k in range(5)],
                        columns=["session", "frame_mouse", "keypoint", "frame", "time_s", "x", "y", "score"])
    rows = rows.rename(columns={"frame_mouse": "mouse"})
    if kind == "gaps":                                          # a whole fly missing for 1..6 frames
        for start in range(20, n - 10, 17):
            hit = rows["frame"].between(start, start + start % 6) & (rows["mouse"] == FLIES[start % 2])
            rows.loc[hit, ["x", "y"]] = np.nan
    if kind == "swaps":                                         # head and abdomen exchanged on some frames
        hit = (rows["frame"] % 11 < 3) & rows["keypoint"].isin(["head", "abdomen"])
        rows.loc[hit, "keypoint"] = rows.loc[hit, "keypoint"].map({"head": "abdomen", "abdomen": "head"})
    return rows


def scrambled(poses, after, seed=9):
    rng = np.random.default_rng(seed)
    out = poses.copy()
    hit = out["frame"] > after
    out.loc[hit, "x"] = rng.uniform(0, 144, hit.sum())
    out.loc[hit, "y"] = rng.uniform(0, 144, hit.sum())
    out.loc[hit, "score"] = rng.uniform(0, 1, hit.sum())
    out.loc[hit & (rng.random(len(out)) < 0.3), ["x", "y"]] = np.nan
    return out


def numeric(features):
    cols = [c for c in features.columns if c not in ("session", "frame", "time_s", "tracking_ok")]
    return features.sort_values("frame")[cols].apply(pd.to_numeric, errors="coerce").to_numpy("float32")


@pytest.mark.parametrize("kind", ["clean", "gaps", "swaps"])
@pytest.mark.parametrize("boundary", [3, 29, 101, 180, 252])
def test_fly_features_ignore_later_raw_points(kind, boundary):
    poses = raw_flies(kind=kind)
    a = numeric(sf.session_features(poses, CAUSAL))
    b = numeric(sf.session_features(scrambled(poses, boundary), CAUSAL))
    assert np.array_equal(a[: boundary + 1], b[: boundary + 1], equal_nan=True)


def test_the_original_fly_configuration_does_look_ahead():
    """The test must be able to fail."""
    poses = raw_flies(kind="gaps")
    original = sf.FlyParams(preprocessing="original")
    leaked = any(not np.array_equal(numeric(sf.session_features(poses, original))[: b + 1],
                                    numeric(sf.session_features(scrambled(poses, b), original))[: b + 1], equal_nan=True)
                 for b in range(30, 48))
    assert leaked


@pytest.mark.parametrize("folder", ["fights_fold2", "fights_fold3", "fights_fold5", "courtship_foldA", "courtship_foldB"])
def test_every_fly_delay_network_respects_the_boundary(folder):
    path = ROOT / "outputs/causal/lookahead" / folder
    if not (path / "k31_seed2.pt").is_file():
        pytest.skip("causal fly networks not present")
    sys.path.insert(0, str(ROOT / "scripts"))
    import lookahead_sweep as lw
    ladder = [lw.train_arm(path, k, None, None, None, None) for k in LOOKS]

    def probs(poses):
        feats = sf.session_features(poses, CAUSAL)
        out = []
        for k, (team, norm, info) in zip(LOOKS, ladder):
            x, _, _ = sm.session_arrays(feats, None, ["s"], info["feature_columns"], norm, classes=info["classes"])["s"]
            with torch.no_grad():
                p = torch.softmax(team(torch.from_numpy(x)[None])[0], dim=-1).numpy()
            aligned = np.full_like(p, np.nan)
            aligned[: len(p) - k] = p[k:]
            out.append(aligned)
        return np.stack(out)

    poses = raw_flies(n=220, kind="gaps")
    base = probs(poses)
    target = 120
    for m, d in enumerate(LOOKS):
        changed = probs(scrambled(poses, target + d))
        assert np.allclose(changed[: m + 1, target], base[: m + 1, target], atol=1e-6, equal_nan=True)
