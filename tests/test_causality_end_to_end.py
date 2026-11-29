"""Temporal causality from raw pose to behavior probabilities, through every preprocessing step of the mouse model.

Perturb all observations after frame t and require identical probabilities at frames <= t. The known exception is
quality.interpolate_short_gaps, which fills a gap of up to 3 missing frames from both sides: the second test shows that
only the frames inside such a gap can change, which is the documented limitation.
"""

from pathlib import Path

import numpy as np
import pytest

from etholive import scope_model as sm
from pose_fixtures import make_poses

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/etholive/mouse.pt"
pytestmark = pytest.mark.skipif(not MODEL.is_file(), reason="the mouse model file is not on this computer")
T_CUT = 200


def probs(behavior, poses):
    feats = behavior.session_features(poses).sort_values("frame")
    return feats["frame"].to_numpy(), behavior.proba(feats)


def scramble_after(poses, t, seed=1):
    rng = np.random.default_rng(seed)
    out = poses.copy()
    late = out["frame"] > t
    out.loc[late, "x"] = rng.uniform(0, 1024, late.sum())
    out.loc[late, "y"] = rng.uniform(0, 570, late.sum())
    out.loc[late, "score"] = rng.uniform(0, 1, late.sum())
    return out


def test_probabilities_up_to_t_do_not_depend_on_later_observations():
    behavior = sm.load_behavior(MODEL)
    poses = make_poses(300, seed=0)
    f0, p0 = probs(behavior, poses)
    f1, p1 = probs(behavior, scramble_after(poses, T_CUT))
    keep0, keep1 = f0 <= T_CUT, f1 <= T_CUT
    assert (f0[keep0] == f1[keep1]).all()
    assert np.abs(p0[keep0] - p1[keep1]).max() < 1e-6
    assert np.abs(p0[~keep0] - p1[~keep1]).max() > 1e-3          # the perturbation is not a no-op


def test_only_frames_inside_a_short_gap_before_t_can_see_past_t():
    behavior = sm.load_behavior(MODEL)
    poses = make_poses(300, seed=2)
    gap = poses["frame"].isin([T_CUT - 1, T_CUT]) & (poses["keypoint"] == poses["keypoint"].iloc[0])
    poses.loc[gap, ["x", "y"]] = np.nan                             # a 2-frame gap ending at t
    f0, p0 = probs(behavior, poses)
    f1, p1 = probs(behavior, scramble_after(poses, T_CUT, seed=3))
    diff = np.abs(p0 - p1).max(axis=1)
    early = f0 < T_CUT - 1
    assert diff[early].max() < 1e-6                                 # before the gap: unchanged
    # inside the gap the filled value uses frame t + 1, so these frames may change: this is the documented exception
    assert set(f0[(f0 <= T_CUT) & (diff > 1e-6)]) <= {T_CUT - 1, T_CUT}
