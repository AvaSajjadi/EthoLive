"""Numerical checks of the statements in the paper. They do not replace the proofs."""

import itertools

import numpy as np

from etholive import adaptive as ad


def policy_value(stop, reward, trans, looks, lam, start, fps=30.0):
    """Exact expected value of a Markov stopping rule: stop[m][s] says whether to stop in state s at step m."""
    M, value, mass = len(looks) - 1, 0.0, start.copy()
    for m in range(M + 1):
        here = mass * (stop[m] if m < M else 1)
        value += (here * reward[m]).sum()
        mass = mass - here
        if m < M:
            value -= lam * (looks[m + 1] - looks[m]) / fps * mass.sum()
            mass = mass @ trans[m]
    return value


def random_model(rng, M=3, S=3):
    looks = np.cumsum(np.r_[0, rng.integers(1, 6, M)])
    reward = rng.random((M + 1, 1, S))
    trans = [rng.dirichlet(np.ones(S), S) for _ in range(M)]
    return ad.StoppingModel(looks, 30.0, np.ones(M + 1), [None] * (M + 1), reward, trans, 1, S), looks, reward[:, 0], trans


def test_backward_induction_matches_exhaustive_search_over_all_markov_rules():
    rng = np.random.default_rng(0)
    for _ in range(40):
        model, looks, reward, trans = random_model(rng)
        lam, start = rng.uniform(0, 2), rng.dirichlet(np.ones(3))
        best = max(policy_value(np.array(bits, float).reshape(3, 3), reward, trans, looks, lam, start)
                   for bits in itertools.product((0, 1), repeat=9))
        mine = policy_value(np.array([s[0] for s in model.values(lam)[:-1]], float), reward, trans, looks, lam, start)
        assert abs(best - mine) < 1e-10


def test_both_stopping_rules_never_stop_later_when_waiting_costs_more():
    rng = np.random.default_rng(1)
    for _ in range(200):
        model, *_ = random_model(rng, M=5, S=4)
        lams = np.sort(rng.uniform(0, 5, 6))
        for low, high in zip(lams, lams[1:]):
            for a, b in zip(model.values(low), model.values(high)):
                assert np.all(b >= a)                                        # stopping regions only grow
    looks = np.array([0, 3, 6, 10, 15, 31])
    gains = {m: rng.normal(0, 0.1, 5 - m) for m in range(5)}

    def first_stop(lam):
        return next((m for m in range(5) if np.max(gains[m] - lam * (looks[m + 1:] - looks[m]) / 30) <= 0), 5)

    taus = [first_stop(l) for l in np.linspace(0, 3, 200)]
    assert all(a >= b for a, b in zip(taus, taus[1:]))


def test_delay_budget_bound_and_its_attainment():
    rng = np.random.default_rng(2)
    for _ in range(2000):
        n, dmax = 50, 1.0
        D = rng.uniform(0, dmax, n) * rng.random(n) ** 3
        A = rng.random(n) < rng.uniform(0.02, 0.9)
        if A.any():
            assert D[A].mean() <= min(dmax, D.mean() / A.mean()) + 1e-12
    for pi, B in ((0.05, 0.1), (0.5, 0.1)):
        extreme = min(1.0, B / pi)
        assert pi * extreme <= B + 1e-12


def test_threshold_accuracy_bound_on_exactly_calibrated_and_miscalibrated_laws():
    rng = np.random.default_rng(3)
    for _ in range(2000):
        theta, eps = rng.uniform(0.5, 0.95), rng.uniform(0, 0.2)
        weight = rng.dirichlet(np.ones(6))                                   # probability of each early-stop history
        confidence = rng.uniform(theta, 1, 6)
        accuracy = np.clip(confidence + rng.uniform(-eps, eps, 6), 0, 1)     # |P(correct | H) - confidence| <= eps
        assert (weight * accuracy).sum() >= theta - eps - 1e-12
