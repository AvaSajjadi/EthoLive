"""Activity-data ladder: raw sensor samples after t + d must not change the outputs of delay settings up to d."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_activity_ladder_respects_the_information_boundary():
    import har_study as har
    if not (har.OUT / "k52_seed2.pt").is_file() or not har.ZIP.is_file():
        pytest.skip("activity networks or data not present")
    x, mean, std = har.prepared()
    key = sorted(x)[0]
    signal = x[key][:1500]
    rng = np.random.default_rng(0)

    def ladder(values):
        out = []
        for k in har.LOOKS:
            nets = []
            for seed in range(3):
                blob = torch.load(har.OUT / f"k{k}_seed{seed}.pt", map_location="cpu", weights_only=False)
                net = har.Shifted(int(k))
                net.load_state_dict(blob["state"])
                nets.append(net.eval())
            p = np.mean([har.probabilities(n, values) for n in nets], axis=0)
            aligned = np.full_like(p, np.nan)
            aligned[:len(p) - k] = p[k:]
            out.append(aligned)
        return np.stack(out)

    base = ladder(signal)
    for target in (70, 400, 1200):
        for m, d in enumerate(har.LOOKS):
            changed = signal.copy()
            changed[target + d + 1:] = rng.normal(0, 5, changed[target + d + 1:].shape).astype(np.float32)
            other = ladder(changed)
            assert np.allclose(other[: m + 1, target], base[: m + 1, target], atol=1e-6)


def test_activity_stopping_decisions_and_labels_ignore_later_delay_settings():
    """For the locked policies: if a sample stops at step m, nothing from steps after m can change the step or the label.
    Uses saved test-subject probabilities; no label is read."""
    import pickle
    import har_study as har
    if not (har.OUT / "policies.pkl").is_file() or not (har.OUT / "test.npz").is_file():
        pytest.skip("locked activity policies or outputs not present")
    sys.modules["__main__"].BoostedFixed = har.BoostedFixed
    fitted, _ = pickle.loads((har.OUT / "policies.pkl").read_bytes())
    probs = np.load(har.OUT / "test.npz")["probs"]
    ok = np.flatnonzero(~np.isnan(probs).any(axis=(0, 2)))
    P = probs[:, ok[:: max(1, len(ok) // 3000)]].astype(float)
    rng = np.random.default_rng(0)
    for name, policy in fitted.items():
        grid = [1] if name == "fixed_delay" else list(policy.grid())[::12]
        prep = policy.prepare(P)
        for knob in grid:
            rung = policy.choose(prep, knob)
            pred = policy.emit(prep, rung)
            for m in range(len(har.LOOKS) - 1):
                changed = P.copy()
                changed[m + 1:] = rng.dirichlet(np.ones(P.shape[2]), size=changed[m + 1:].shape[:2])
                prep2 = policy.prepare(changed)
                rung2 = policy.choose(prep2, knob)
                pred2 = policy.emit(prep2, rung2)
                here = rung <= m
                assert np.array_equal(rung2[here], rung[here]), (name, knob, m)
                assert np.array_equal(pred2[here], pred[here]), (name, knob, m)
