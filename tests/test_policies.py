"""Tests of the shared policy interface (synthetic ladders)."""

import numpy as np
import pytest

from etholive import adaptive as ad
from etholive import policies as po

LOOKS = (0, 3, 6, 10, 15, 31)
BEHAVIORS, BACKGROUND, C = [0, 1, 2], 3, 4


def ladder(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.choice(C, size=n, p=[0.06, 0.25, 0.04, 0.65])
    base = rng.normal(0, 1.2, size=(n, C))
    P = []
    for m in range(len(LOOKS)):
        logit = base + (0.8 + 0.25 * m) * np.eye(C)[y] + rng.normal(0, 0.5, size=(n, C))
        p = np.exp(logit)
        P.append(p / p.sum(1, keepdims=True))
    return np.stack(P), y


@pytest.fixture(scope="module")
def data():
    return ladder(seed=0), ladder(n=1500, seed=1)


@pytest.mark.parametrize("name", po.METHODS)
def test_decision_and_label_do_not_depend_on_later_rungs(data, name):
    (P, y), (Q, _) = data
    policy = po.make(name, LOOKS, BEHAVIORS, BACKGROUND).fit(P, y)
    knobs = policy.grid()
    knobs = [knobs[0], knobs[len(knobs) // 2], knobs[-1]]
    for knob in knobs:
        pred, rung = policy.run(Q, knob)
        for m in range(len(LOOKS) - 1):
            changed = Q.copy()
            changed[m + 1:] = ladder(n=len(Q[0]), seed=100 + m)[0][m + 1:]
            pred2, rung2 = policy.run(changed, knob)
            done = rung <= m
            assert np.array_equal(rung2[done], rung[done])
            assert np.array_equal(pred2[done], pred[done])
            assert (rung2[~done] > m).all()


@pytest.mark.parametrize("name", [n for n in po.METHODS if "stopping" in n])
def test_a_higher_waiting_cost_never_waits_longer(data, name):
    (P, y), (Q, _) = data
    policy = po.make(name, LOOKS, BEHAVIORS, BACKGROUND).fit(P, y)
    prep = policy.prepare(Q)
    previous = None
    for lam in policy.grid():
        rung = policy.choose(prep, lam)
        if previous is not None:
            assert (rung <= previous).all()
        previous = rung


def test_f1_utility_is_the_gradient_of_macro_f1():
    rng = np.random.default_rng(3)
    y = rng.choice(C, size=20000, p=[0.1, 0.2, 0.1, 0.6])
    pred = np.where(rng.random(len(y)) < 0.7, y, rng.choice(C, size=len(y)))
    n, K = len(y), len(BEHAVIORS)
    tp = np.array([np.sum((pred == c) & (y == c)) for c in BEHAVIORS]) / n
    D = np.array([np.sum(pred == c) + np.sum(y == c) for c in BEHAVIORS]) / n
    rule = po.F1Rule(2 * tp / D, D, BEHAVIORS, BACKGROUND)
    # change one background prediction to each class and compare with the true change of macro F1
    for c in BEHAVIORS:
        for truth in (c, BACKGROUND):
            i = np.flatnonzero((pred == BACKGROUND) & (y == truth))[0]
            new = pred.copy()
            new[i] = c
            exact = ad.macro_f1(new, y, BEHAVIORS)[0] - ad.macro_f1(pred, y, BEHAVIORS)[0]
            first_order = rule.utility(np.array([c]), np.array([truth]))[0] / n
            assert exact == pytest.approx(first_order, rel=2e-3)


def test_exact_f1_change_identity():
    """F1' - F1 = (2 dTP - F1 dD) / D' for any two prediction vectors."""
    rng = np.random.default_rng(4)
    for _ in range(200):
        y = rng.integers(0, C, 60)
        a, b = rng.integers(0, C, 60), rng.integers(0, C, 60)
        for c in BEHAVIORS:
            tp = [np.sum((p == c) & (y == c)) for p in (a, b)]
            D = [np.sum(p == c) + np.sum(y == c) for p in (a, b)]
            if 0 in D:
                continue
            f = [2 * t / d for t, d in zip(tp, D)]
            assert f[1] - f[0] == pytest.approx((2 * (tp[1] - tp[0]) - f[0] * (D[1] - D[0])) / D[1])


def test_f1_rule_finds_the_threshold_of_half_the_best_f1_in_the_binary_case():
    rng = np.random.default_rng(5)
    q = rng.beta(0.3, 3.0, 200000)
    y = np.where(rng.random(len(q)) < q, 0, 1)
    eta = np.stack([q, 1 - q], axis=1)
    rule = po.fit_f1_rule(eta, y, [0], 1, iters=60)
    thresholds = np.linspace(0.01, 0.9, 300)
    scores = [ad.macro_f1(np.where(q > t, 0, 1), y, [0])[0] for t in thresholds]
    best = max(scores)
    assert ad.macro_f1(rule.predict(eta), y, [0])[0] == pytest.approx(best, abs=2e-3)
    # F1 is flat near its maximum, so the threshold phi / 2 is only loosely identified
    assert rule.phi[0] / 2 == pytest.approx(best / 2, abs=0.02)


def test_budget_selection_never_exceeds_the_budget_on_fitting_data(data):
    (P, y), _ = data
    for name in ("calibrated_confidence_threshold", "history_f1_stopping", "uniform_reward_stopping"):
        policy = po.make(name, LOOKS, BEHAVIORS, BACKGROUND).fit(P, y)
        prep = policy.prepare(P)
        for budget in (1, 3, 6):
            _, delay = po.select_for_budget(policy, prep, budget)
            assert delay <= budget
