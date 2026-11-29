"""Whole-pipeline information boundary: raw keypoints after frame t + d must not change anything about target t.

Raw pose rows -> swap fix -> quality flags -> features -> normalisation -> delay network -> calibrated policy decision.
Uses the released mouse ladder checkpoints when present, on synthetic raw poses with injected gaps.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from etholive import policies as po
from etholive import scope_model as sm
from etholive import scopescore_mouse as sc
from etholive.calms21 import KEYPOINTS, MICE

ROOT = Path(__file__).resolve().parents[1]
LOOKS = (0, 3, 6, 10, 15, 31)
CAUSAL = sc.ScopeParams(keypoint_smoothing=True, preprocessing="causal")
ORIGINAL = sc.ScopeParams(keypoint_smoothing=True, preprocessing="original")


def raw_poses(n=260, seed=0, kind="clean", session="s"):
    rng = np.random.default_rng(seed)
    offsets = np.array([[0, 40], [-12, 25], [12, 25], [0, 15], [-18, -15], [18, -15], [0, -35]], float)
    centres = np.stack([np.cumsum(rng.normal(0, 2, (n, 2)), axis=0) + start for start in ((350, 280), (650, 280))], axis=1)
    xy = centres[:, :, None, :] + offsets[None, None] + rng.normal(0, 0.7, (n, 2, 7, 2))
    rows = pd.DataFrame([(session, MICE[m], KEYPOINTS[k], t, t / 30.0, xy[t, m, k, 0], xy[t, m, k, 1], 0.9)
                         for t in range(n) for m in range(2) for k in range(7)],
                        columns=["session", "mouse", "keypoint", "frame", "time_s", "x", "y", "score"])
    if kind == "missing":                                       # scattered single missing points
        rows.loc[rng.random(len(rows)) < 0.05, ["x", "y"]] = np.nan
    if kind == "gaps":                                          # whole mice missing for 1..6 frames
        for start in range(20, n - 10, 17):
            length = 1 + start % 6
            rows.loc[(rows["frame"].between(start, start + length - 1)) & (rows["mouse"] == MICE[start % 2]), ["x", "y"]] = np.nan
    if kind == "frozen":                                        # a tracker stuck for 40 frames
        still = rows[(rows["frame"] == 100)].set_index(["mouse", "keypoint"])[["x", "y"]]
        hit = rows["frame"].between(100, 139)
        rows.loc[hit, ["x", "y"]] = still.loc[list(zip(rows.loc[hit, "mouse"], rows.loc[hit, "keypoint"]))].to_numpy()
    return rows


def scrambled(poses, after, seed=9):
    """Every raw value of frames > after replaced by nonsense, including missingness and scores."""
    rng = np.random.default_rng(seed)
    out = poses.copy()
    hit = out["frame"] > after
    out.loc[hit, "x"] = rng.uniform(0, 1024, hit.sum())
    out.loc[hit, "y"] = rng.uniform(0, 570, hit.sum())
    out.loc[hit, "score"] = rng.uniform(0, 1, hit.sum())
    out.loc[hit & (rng.random(len(out)) < 0.3), ["x", "y"]] = np.nan
    return out


def numeric(features):
    cols = [c for c in features.columns if c not in ("session", "frame", "time_s", "tracking_ok")]
    return features.sort_values("frame")[cols].apply(pd.to_numeric, errors="coerce").to_numpy("float32")


@pytest.mark.parametrize("kind", ["clean", "missing", "gaps", "frozen"])
@pytest.mark.parametrize("boundary", [3, 29, 101, 113, 180, 252])
def test_causal_features_ignore_later_raw_observations(kind, boundary):
    poses = raw_poses(kind=kind)
    a = numeric(sc.session_features(poses, CAUSAL))
    b = numeric(sc.session_features(scrambled(poses, boundary), CAUSAL))
    assert np.array_equal(a[: boundary + 1], b[: boundary + 1], equal_nan=True)


@pytest.mark.parametrize("kind,boundary", [("gaps", 38), ("frozen", 104)])
def test_the_original_configuration_does_look_ahead(kind, boundary):
    """The test must be able to fail: the original preprocessing is detected as non-causal."""
    poses = raw_poses(kind=kind)
    leaked = False
    for b in range(boundary - 8, boundary + 12):
        x = numeric(sc.session_features(poses, ORIGINAL))
        y = numeric(sc.session_features(scrambled(poses, b), ORIGINAL))
        if not np.array_equal(x[: b + 1], y[: b + 1], equal_nan=True):
            leaked = True
            break
    assert leaked


HOLD = sc.ScopeParams(keypoint_smoothing=True, preprocessing="causal_hold")


@pytest.mark.parametrize("kind", ["clean", "missing", "gaps", "frozen"])
@pytest.mark.parametrize("boundary", [3, 22, 29, 41, 113, 180])
def test_past_only_hold_ignores_later_raw_observations(kind, boundary):
    poses = raw_poses(kind=kind)
    a = numeric(sc.session_features(poses, HOLD))
    b = numeric(sc.session_features(scrambled(poses, boundary), HOLD))
    assert np.array_equal(a[: boundary + 1], b[: boundary + 1], equal_nan=True)


def test_hold_changes_nothing_without_missing_points():
    poses = raw_poses(kind="clean")
    assert np.array_equal(numeric(sc.session_features(poses, HOLD)), numeric(sc.session_features(poses, CAUSAL)), equal_nan=True)


def test_short_recording_and_recording_boundaries():
    short = raw_poses(n=12, kind="gaps")
    assert len(sc.session_features(short, CAUSAL)) == 12
    first, second = raw_poses(n=90, seed=1, session="a"), raw_poses(n=90, seed=2, session="b")
    together = sc.session_features(pd.concat([first, second], ignore_index=True), CAUSAL)
    alone = sc.session_features(second, CAUSAL)
    assert np.array_equal(numeric(together[together["session"] == "b"]), numeric(alone), equal_nan=True)


def ladder():
    folder = ROOT / "outputs/paper/lookahead/mouse"
    if not (folder / "k31_seed2.pt").is_file():
        pytest.skip("ladder checkpoints not present")
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import lookahead_sweep as lw
    return [lw.train_arm(folder, k, None, None, None, None, width=64, dilations=(1, 2, 4, 8, 16)) for k in LOOKS]


def ladder_probs(teams, poses):
    feats = sc.session_features(poses, CAUSAL)
    out = []
    for k, (team, norm, info) in zip(LOOKS, teams):
        x, _, _ = sm.session_arrays(feats, None, ["s"], info["feature_columns"], norm, classes=info["classes"])["s"]
        with torch.no_grad():
            p = torch.softmax(team(torch.from_numpy(x)[None])[0], dim=-1).numpy()
        aligned = np.full_like(p, np.nan)
        aligned[: len(p) - k] = p[k:]
        out.append(aligned)
    return np.stack(out)


@pytest.mark.parametrize("kind", ["clean", "gaps"])
def test_every_delay_setting_and_every_stopping_decision_respects_the_boundary(kind):
    teams = ladder()
    poses = raw_poses(n=220, kind=kind)
    base = ladder_probs(teams, poses)
    target = 120
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 3000)
    fake = rng.dirichlet(np.ones(4), size=(6, 3000)) * 0.4 + 0.6 * np.eye(4)[y]
    policies = [po.make(n, np.array(LOOKS), [0, 1, 2], 3).fit(fake, y)
                for n in ("calibrated_confidence_threshold", "uniform_reward_stopping", "history_accuracy_stopping")]
    for m, d in enumerate(LOOKS):
        changed = ladder_probs(teams, scrambled(poses, target + d))
        # rungs 0..m of the target use raw frames <= target + d only
        assert np.allclose(changed[: m + 1, target], base[: m + 1, target], atol=1e-6, equal_nan=True)
        for policy in policies:
            for knob in policy.grid()[::10]:
                a_pred, a_rung = policy.run(base[:, [target]], knob)
                spliced = base[:, [target]].copy()
                spliced[: m + 1] = changed[: m + 1, [target]]
                spliced[m + 1:] = 0.25
                b_pred, b_rung = policy.run(spliced, knob)
                if a_rung[0] <= m:
                    assert (a_rung[0], a_pred[0]) == (b_rung[0], b_pred[0])
