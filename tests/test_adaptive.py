"""Adaptive delay (etholive.adaptive): calibration, stopping rule, its causality and its monotonicity in lam."""

import numpy as np
import pytest

from etholive import adaptive as ad

LOOKS = np.array([0, 3, 6, 10])


def synthetic(n=4000, C=3, seed=0, sharpen=(0.5, 1.0, 1.5, 2.5)):
    """Rungs whose evidence about the true class grows with delay."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, C, n)
    probs = []
    noise = rng.normal(size=(n, C))
    for s in sharpen:
        logits = noise * 1.0 + s * np.eye(C)[y] + 0.3 * rng.normal(size=(n, C))
        p = np.exp(logits - logits.max(1, keepdims=True))
        probs.append(p / p.sum(1, keepdims=True))
    return np.stack(probs), y


def test_temperature_one_is_identity_and_fit_lowers_nll():
    p, y = synthetic()
    assert np.allclose(ad.apply_temperature(p[0], 1.0), p[0], atol=1e-9)
    t = ad.fit_temperature(p[0], y)
    before = ad.calibration_metrics(p[0], y)["nll"]
    after = ad.calibration_metrics(ad.apply_temperature(p[0], t), y)["nll"]
    assert after <= before + 1e-9


def test_calibration_metrics_on_a_perfect_classifier():
    y = np.array([0, 1, 2, 1])
    p = np.eye(3)[y]
    m = ad.calibration_metrics(p, y)
    assert m["ece"] == pytest.approx(0.0) and m["brier"] == pytest.approx(0.0) and m["accuracy"] == 1.0


def test_threshold_rule_stops_at_first_confident_rung_and_never_beyond_the_last():
    conf = np.array([[0.2, 0.9, 0.1], [0.95, 0.95, 0.2], [0.99, 0.99, 0.3]])
    assert list(ad.run_threshold(conf, 0.9)) == [1, 0, 2]


def test_infinite_waiting_cost_stops_at_the_first_rung_and_zero_cost_never_stops_early_when_later_is_better():
    p, y = synthetic()
    model = ad.fit_stopping(p, y, LOOKS)
    assert (model.decide(p, lam=1e6) == 0).all()
    choice = model.decide(p, lam=0.0)
    assert choice.mean() > 0                 # with no cost, waiting is chosen where it pays


def test_stopping_regions_grow_with_the_cost_of_waiting():
    p, y = synthetic(seed=1)
    model = ad.fit_stopping(p, y, LOOKS)
    lams = [0.0, 0.01, 0.05, 0.2, 1.0, 5.0]
    stops = [model.values(l) for l in lams]
    for a, b in zip(stops[:-1], stops[1:]):
        for m in range(len(LOOKS)):
            assert not (a[m] & ~b[m]).any()                       # every stopping state stays stopping
    choices = np.stack([model.decide(p, l) for l in lams])
    assert (np.diff(choices, axis=0) <= 0).all()                  # per frame, the delay never grows with lam


def test_decision_at_rung_m_does_not_depend_on_later_rungs():
    p, y = synthetic(seed=2)
    model = ad.fit_stopping(p, y, LOOKS)
    choice = model.decide(p, lam=0.05)
    q = p.copy()
    rng = np.random.default_rng(3)
    later = rng.dirichlet(np.ones(p.shape[2]), size=p.shape[1])
    q[2:] = later[None]                                           # change rungs 2 and 3 only
    choice_q = model.decide(q, lam=0.05)
    early = choice < 2
    assert (choice_q[early] == choice[early]).all()               # frames decided at rungs 0, 1 are unchanged


def test_maximum_delay_is_enforced():
    p, y = synthetic(seed=4)
    model = ad.fit_stopping(p, y, LOOKS)
    assert model.decide(p, lam=0.0).max() <= len(LOOKS) - 1


def test_macro_f1_matches_hand_count():
    y = np.array([0, 0, 1, 1, 2])
    pred = np.array([0, 1, 1, 1, 2])
    f, per = ad.macro_f1(pred, y, behaviors=[0, 1])
    assert per[0] == pytest.approx(2 / 3) and per[1] == pytest.approx(0.8)
    assert f == pytest.approx((2 / 3 + 0.8) / 2)
