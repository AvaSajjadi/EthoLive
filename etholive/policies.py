"""One interface for every delay policy compared in the adaptive-delay study.

A policy is fitted on fitting data only and then, for each target frame, looks at the ladder outputs
p_0, p_1, ... in order. At rung m it may use p_0..p_m only. It returns the emitted class and the rung.

    policy.fit(P_fit, y_fit)                    P: (M+1, N, C) rung probabilities aligned to target frames
    pred, rung = policy.run(P, param)           param: the waiting knob (cost, threshold, patience or rung)
    policy.grid()                               the knob values used to meet a delay budget

Three choices are separated so that each can be tested on its own:
    decision   how the emitted class is chosen at a rung: "argmax" or "f1" (plug-in rule for macro F1)
    utility    what the stopping rule values: "accuracy", "balanced" or "f1"
    state      what the stopping rule sees: the tabular (class, confidence bin) state of etholive.adaptive,
               or features of the whole history p_0..p_m with least-squares regression

The F1 utility. For behaviour class c with current F1 phi_c and D_c = P(pred = c) + P(y = c), emitting c on a
frame has marginal value u(c, y) = (2 [y = c] - phi_c) / (K D_c); emitting background has value 0. This is the
gradient of macro F1 with respect to the confusion rates. It is a first-order surrogate, not macro F1 itself:
(phi, D) are found by a damped fixed-point iteration on the fitting data.

Regression stopping. For every pair m < j the gain E[u_j - u_m | history at m] is regressed on fitting data;
the rule stops at m when no later j has estimated gain above the waiting cost lam (d_j - d_m) / fps. This values
the best FIXED later rung (as in non-myopic cost-based early classification, e.g. the ECONOMY family), which is
a lower bound on the optimal continuation value; it needs no refit when lam changes.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from . import adaptive as ad

EPS = 1e-12
LAMS = np.concatenate([[0.0], np.geomspace(1e-4, 1e3, 71)])
TAUS = np.concatenate([np.linspace(0.3, 0.99, 70), [0.993, 0.995, 0.997, 0.998, 0.999, 0.9995, 1.01]])


# --- the F1-aware decision rule -------------------------------------------------------------------

class F1Rule:
    """Emit argmax_c (2 eta_c - phi_c) / D_c over behaviour classes, or background when none is positive."""

    def __init__(self, phi, D, behaviors, background):
        self.phi, self.D = np.asarray(phi, float), np.asarray(D, float)
        self.behaviors, self.background = np.asarray(behaviors), int(background)

    def scores(self, eta):
        """eta (N, C) -> expected utility of each behaviour (N, K)."""
        return (2 * eta[:, self.behaviors] - self.phi) / (len(self.behaviors) * self.D)

    def predict(self, eta):
        s = self.scores(eta)
        k = s.argmax(1)
        return np.where(s[np.arange(len(s)), k] > 0, self.behaviors[k], self.background)

    def utility(self, pred, y):
        """Realised u(pred, y) per frame."""
        out = np.zeros(len(pred))
        for i, c in enumerate(self.behaviors):
            m = pred == c
            out[m] = (2.0 * (y[m] == c) - self.phi[i]) / (len(self.behaviors) * self.D[i])
        return out


def fit_f1_rule(eta, y, behaviors, background, iters=30, damping=0.5):
    """Fixed point of (phi, D) on fitting data; keeps the iterate with the best fitting macro F1."""
    n = len(y)
    actual = np.array([(y == c).sum() for c in behaviors], float)

    def stats(pred):
        phi, D = [], []
        for i, c in enumerate(behaviors):
            tp = np.sum((pred == c) & (y == c))
            d = np.sum(pred == c) + actual[i]
            phi.append(2 * tp / max(d, 1))
            D.append(max(d, 1) / n)
        return np.array(phi), np.array(D)

    pred = eta.argmax(1)
    phi, D = stats(pred)
    best = (-1.0, phi, D)
    for _ in range(iters):
        rule = F1Rule(phi, D, behaviors, background)
        pred = rule.predict(eta)
        score = ad.macro_f1(pred, y, behaviors)[0]
        if score > best[0]:
            best = (score, phi.copy(), D.copy())
        new_phi, new_D = stats(pred)
        phi = damping * phi + (1 - damping) * new_phi
        D = damping * D + (1 - damping) * new_D
    return F1Rule(best[1], best[2], behaviors, background)


# --- history features ------------------------------------------------------------------------------

def history_features(cal, m):
    """Features of calibrated outputs of rungs 0..m only. cal: (M+1, N, C)."""
    h = cal[: m + 1]
    logp = np.log(np.clip(h, 1e-6, 1.0))
    top = np.sort(h[m], axis=1)
    pred = h.argmax(2)                                                     # (m+1, N)
    cols = [logp[m],
            top[:, -1:], top[:, -1:] - top[:, -2:-1],                      # confidence, margin
            -(h[m] * logp[m]).sum(1, keepdims=True)]                       # entropy
    if m:
        cols += [logp[:m].transpose(1, 0, 2).reshape(h.shape[1], -1),      # earlier outputs
                 h[m] - h[m - 1],                                          # last change
                 (pred[1:] != pred[:-1]).sum(0)[:, None],                  # number of class changes
                 (pred[:m] == pred[m]).mean(0)[:, None]]                   # agreement with now
    return np.concatenate(cols, axis=1).astype(np.float32)


def _regressor(kind, seed):
    if kind == "ridge":
        return Ridge(alpha=10.0)
    return HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=500, l2_regularization=1.0, early_stopping=False,
                                         random_state=seed)


# --- policies ----------------------------------------------------------------------------------------

class Base:
    """Shared: temperatures per rung, a posterior estimate per rung, and a decision rule per rung."""

    def __init__(self, looks, behaviors, background, fps=30.0, decision="argmax", posterior="temperature"):
        self.looks = np.asarray(looks)
        self.behaviors, self.background, self.fps = list(behaviors), int(background), fps
        self.decision, self.posterior = decision, posterior

    def calibrate(self, P):
        return np.stack([ad.apply_temperature(P[m], self.temps[m]) for m in range(len(self.looks))])

    def eta_rung(self, cal, m):
        if self.posterior == "temperature":
            return cal[m]
        model = self.post[m]
        out = np.zeros_like(cal[m])
        out[:, model.classes_] = model.predict_proba(history_features(cal, m))
        return out

    def decisions(self, cal):
        """Emitted class if stopping at each rung: (M+1, N). Rung m uses rungs 0..m only."""
        M1 = len(self.looks)
        if self.decision == "argmax" and self.posterior == "temperature":
            return cal.argmax(2)
        eta = [self.eta_rung(cal, m) for m in range(M1)]
        if self.decision == "argmax":
            return np.stack([e.argmax(1) for e in eta])
        return np.stack([self.rules[m].predict(eta[m]) for m in range(M1)])

    def fit_base(self, P, y):
        M1 = len(self.looks)
        self.temps = np.array([ad.fit_temperature(P[m], y) for m in range(M1)])
        cal = self.calibrate(P)
        if self.posterior == "history":
            self.post = [LogisticRegression(C=0.1, max_iter=500).fit(history_features(cal, m), y) for m in range(M1)]
        if self.decision == "f1":
            self.rules = [fit_f1_rule(self.eta_rung(cal, m), y, self.behaviors, self.background) for m in range(M1)]
        return cal

    @staticmethod
    def _gather(pred, rung):
        return pred[rung, np.arange(pred.shape[1])]


class Fixed(Base):
    def fit(self, P, y):
        self.fit_base(P, y)
        return self

    def grid(self):
        return list(range(len(self.looks)))

    def prepare(self, P):
        return self.decisions(self.calibrate(P))

    def choose(self, prep, m):
        return np.full(prep.shape[1], m)

    def emit(self, prep, rung):
        return self._gather(prep, rung)

    def run(self, P, param):
        prep = self.prepare(P)
        rung = self.choose(prep, param)
        return self.emit(prep, rung), rung


class Threshold(Base):
    """Stop at the first rung whose confidence (raw or temperature-scaled) reaches tau."""

    def __init__(self, *a, raw=False, **k):
        super().__init__(*a, **k)
        self.raw = raw

    def fit(self, P, y):
        self.fit_base(P, y)
        return self

    def grid(self):
        return list(TAUS)

    def prepare(self, P):
        cal = self.calibrate(P)
        conf = (P if self.raw else cal).max(2)
        return conf, self.decisions(cal)

    def choose(self, prep, tau):
        return ad.run_threshold(prep[0].copy(), tau)

    def emit(self, prep, rung):
        return self._gather(prep[1], rung)

    run = Fixed.run


class Patience(Threshold):
    """Stop once the predicted class has been the same for `param` consecutive rung steps."""

    def grid(self):
        return list(range(0, len(self.looks)))

    def prepare(self, P):
        pred = self.decisions(self.calibrate(P))
        run = np.zeros(pred.shape, int)
        for m in range(1, len(pred)):
            run[m] = np.where(pred[m] == pred[m - 1], run[m - 1] + 1, 0)
        return run, pred

    def choose(self, prep, k):
        ok = prep[0] >= k
        ok[-1] = True
        return ok.argmax(0)


class Tabular(Base):
    """The estimated finite-state model of etholive.adaptive, with an accuracy, balanced or F1 reward."""

    def __init__(self, *a, utility="accuracy", n_bins=8, **k):
        super().__init__(*a, **k)
        self.utility, self.n_bins = utility, n_bins

    def fit(self, P, y):
        cal = self.fit_base(P, y)
        weights = "balanced" if self.utility == "balanced" else "uniform"
        self.model = ad.fit_stopping(P, y, self.looks, fps=self.fps, n_bins=self.n_bins, weights=weights)
        if self.utility == "f1":
            pred = self.decisions(cal)
            top, bins, _ = self.model.states(P)
            M1, C, B = len(self.looks), P.shape[2], self.n_bins
            reward = np.zeros((M1, C, B))
            for m in range(M1):
                gain = self.rules[m].utility(pred[m], y)
                total, count = np.zeros((C, B)), np.zeros((C, B))
                np.add.at(total, (top[m], bins[m]), gain)
                np.add.at(count, (top[m], bins[m]), 1)
                reward[m] = (total + gain.mean()) / (count + 1)
            self.model.reward = reward
        return self

    def grid(self):
        return list(LAMS)

    def prepare(self, P):
        top, bins, cal = self.model.states(P)
        return top, bins, self.decisions(cal)

    def choose(self, prep, lam):
        top, bins, _ = prep
        stop = self.model.values(lam)
        M = len(self.looks) - 1
        rung = np.full(top.shape[1], M)
        open_ = np.ones(top.shape[1], bool)
        for m in range(M + 1):
            here = open_ & stop[m][top[m], bins[m]]
            rung[here] = m
            open_ &= ~here
        return rung

    def emit(self, prep, rung):
        return self._gather(prep[2], rung)

    run = Fixed.run


class Regression(Base):
    """History-dependent stopping: regress the gain of every later rung on features of the history so far."""

    def __init__(self, *a, utility="f1", regressor="boosting", seed=0, **k):
        super().__init__(*a, **k)
        self.utility, self.regressor, self.seed = utility, regressor, seed

    def _utility(self, pred, y):
        """Realised utility of the emitted class at every rung: (M+1, N)."""
        if self.utility == "f1":
            return np.stack([self.rules[m].utility(pred[m], y) for m in range(len(self.looks))])
        correct = (pred == y[None]).astype(float)
        if self.utility == "balanced":
            correct *= self.weights[y][None]
        return correct

    def fit(self, P, y):
        cal = self.fit_base(P, y)
        pred = self.decisions(cal)
        freq = np.bincount(y, minlength=P.shape[2]) / len(y)
        w = np.where(freq > 0, 1 / np.maximum(freq, EPS), 0.0)
        self.weights = w / np.sum(freq * w)
        U = self._utility(pred, y)
        M = len(self.looks) - 1
        self.gain = {}
        for m in range(M):
            X = history_features(cal, m)
            for j in range(m + 1, M + 1):
                self.gain[m, j] = _regressor(self.regressor, self.seed).fit(X, U[j] - U[m])
        return self

    def grid(self):
        return list(LAMS)

    def prepare(self, P):
        cal = self.calibrate(P)
        M = len(self.looks) - 1
        gains = {}
        for m in range(M):
            X = history_features(cal, m)
            gains[m] = np.stack([self.gain[m, j].predict(X) for j in range(m + 1, M + 1)])
        return gains, self.decisions(cal)

    def choose(self, prep, lam):
        gains, pred = prep
        M = len(self.looks) - 1
        rung = np.full(pred.shape[1], M)
        open_ = np.ones(pred.shape[1], bool)
        for m in range(M):
            cost = lam * (self.looks[m + 1:] - self.looks[m]) / self.fps
            stop = (gains[m] - cost[:, None]).max(0) <= 0
            here = open_ & stop
            rung[here] = m
            open_ &= ~here
        return rung

    def emit(self, prep, rung):
        return self._gather(prep[1], rung)

    run = Fixed.run


def make(name, looks, behaviors, background, fps=30.0, seed=0):
    """The named methods of the study."""
    a = (looks, behaviors, background, fps)
    table = {
        # references
        "fixed_delay": lambda: Fixed(*a),
        "fixed_delay_f1rule": lambda: Fixed(*a, decision="f1"),
        "fixed_delay_history_f1rule": lambda: Fixed(*a, decision="f1", posterior="history"),
        "fixed_delay_history": lambda: Fixed(*a, posterior="history"),
        # simple adaptive baselines
        "raw_confidence_threshold": lambda: Threshold(*a, raw=True),
        "calibrated_confidence_threshold": lambda: Threshold(*a),
        "patience": lambda: Patience(*a),
        "calibrated_threshold_f1rule": lambda: Threshold(*a, decision="f1"),
        # tabular optimal stopping (earlier manuscript) and its F1 variant
        "balanced_reward_stopping": lambda: Tabular(*a, utility="balanced"),
        "uniform_reward_stopping": lambda: Tabular(*a, utility="accuracy"),
        "tabular_f1_stopping": lambda: Tabular(*a, utility="f1", decision="f1"),
        # history-dependent regression stopping
        "history_accuracy_stopping": lambda: Regression(*a, utility="accuracy", seed=seed),
        "history_accuracy_stopping_ridge": lambda: Regression(*a, utility="accuracy", regressor="ridge", seed=seed),
        "history_f1_stopping": lambda: Regression(*a, utility="f1", decision="f1", seed=seed),
        "history_f1_stopping_ridge": lambda: Regression(*a, utility="f1", decision="f1", regressor="ridge", seed=seed),
        "history_f1_stopping_historypost": lambda: Regression(*a, utility="f1", decision="f1", posterior="history", seed=seed),
    }
    return table[name]()


METHODS = ("fixed_delay", "fixed_delay_f1rule", "fixed_delay_history_f1rule", "fixed_delay_history", "raw_confidence_threshold",
           "calibrated_confidence_threshold", "patience", "calibrated_threshold_f1rule", "balanced_reward_stopping",
           "uniform_reward_stopping", "tabular_f1_stopping", "history_accuracy_stopping", "history_accuracy_stopping_ridge", "history_f1_stopping",
           "history_f1_stopping_ridge", "history_f1_stopping_historypost")


def select_for_budget(policy, prep_fit, budget_frames):
    """The knob value with the most waiting whose fitting-set mean delay is <= the budget (ties: first in grid order).
    If none fits, the knob with the least fitting-set delay."""
    delays = np.array([policy.looks[policy.choose(prep_fit, g)].mean() for g in policy.grid()])
    ok = np.flatnonzero(delays <= budget_frames + 1e-9)
    i = ok[np.argmax(delays[ok])] if len(ok) else int(np.argmin(delays))
    return policy.grid()[i], float(delays[i])
