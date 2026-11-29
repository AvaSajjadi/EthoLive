"""Adaptive delay: decide, per frame, how long to wait before emitting a behavior label.

Setting. A ladder of classifiers with delays d_0 < d_1 < ... < d_M (frames). For a target frame t, rung m emits
p_m(t) (a probability vector over C classes) at time t + d_m, using observations up to t + d_m only. A stopping policy
looks at the rungs in order and, at each rung, either emits that rung's label or waits for the next one; at the last rung
it must emit. The decision at rung m uses only p_0(t), ..., p_m(t), so it is available at time t + d_m.

Method (empirical optimal stopping).
  1. Calibration: one temperature per rung, fitted by negative log likelihood on calibration data.
  2. State: s_m = (m, predicted class, confidence bin), with confidence = largest calibrated probability and bins given by
     quantiles of the calibration confidences at that rung.
  3. Reward of stopping in state s: r(s) = E[w_y 1{yhat = y} | s], estimated on calibration data, with class weights w
     (uniform, or "balanced": w_c proportional to 1 / frequency, normalised so sum_c pi_c w_c = 1).
  4. Transition kernel P(s_{m+1} | s_m) estimated on calibration data (add-alpha smoothing).
  5. Cost of waiting from rung m to m+1: lam * (d_{m+1} - d_m) / fps (seconds times lam).
  6. Backward induction: V_M(s) = r(s);  Q_m(s) = sum_s' P(s'|s) V_{m+1}(s') - lam * Delta_m;  V_m(s) = max(r(s), Q_m(s)).
     The policy stops at the first rung m with r(s_m) >= Q_m(s_m).

For the estimated finite model this is the optimal Markov stopping rule (standard backward induction). Stopping regions
grow with lam (see tests/test_adaptive.py::test_stopping_regions_grow_with_the_cost_of_waiting), so on any fixed sequence
of states the chosen delay is non-increasing in lam. Nothing here guarantees that a trained network's F1 rises with delay.

Baselines in the same module: fixed delay, and a confidence threshold rule (stop at the first rung whose confidence,
raw or calibrated, reaches tau).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-12


# --- calibration -----------------------------------------------------------------------------------------------------

def _nll(logp, y):
    return -float(np.mean(logp[np.arange(len(y)), y]))


def apply_temperature(p, temp):
    """Rescale probability rows by a temperature (equivalent to dividing logits by temp)."""
    logp = np.log(np.clip(p, EPS, 1.0)) / temp
    logp -= logp.max(axis=1, keepdims=True)
    q = np.exp(logp)
    return q / q.sum(axis=1, keepdims=True)


def fit_temperature(p, y, grid=None):
    """Temperature minimising NLL on (p, y); a 1-D grid search (robust, no gradients needed)."""
    grid = np.exp(np.linspace(np.log(0.25), np.log(8.0), 161)) if grid is None else grid
    best, best_t = np.inf, 1.0
    for t in grid:
        q = apply_temperature(p, t)
        v = _nll(np.log(np.clip(q, EPS, 1.0)), y)
        if v < best:
            best, best_t = v, float(t)
    return best_t


def calibration_metrics(p, y, n_bins=15):
    """ECE (top-label, equal-width bins), Brier score (multi-class), NLL."""
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    onehot = np.eye(p.shape[1])[y]
    return {"ece": float(ece), "brier": float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
            "nll": _nll(np.log(np.clip(p, EPS, 1.0)), y), "accuracy": float(correct.mean())}


# --- metrics ---------------------------------------------------------------------------------------------------------

def macro_f1(pred, y, behaviors):
    """Mean F1 over the behavior classes (pooled over frames), as in etholive.evaluate."""
    f = []
    for c in behaviors:
        tp = np.sum((pred == c) & (y == c))
        d = np.sum(pred == c) + np.sum(y == c)
        f.append(2 * tp / d if d else np.nan)
    return float(np.nanmean(f)), f


def delay_summary(delay_frames, fps):
    s = np.asarray(delay_frames, float) / fps
    return {"mean_s": float(s.mean()), "median_s": float(np.median(s)), "p90_s": float(np.quantile(s, 0.9)),
            "max_s": float(s.max())}


# --- policies --------------------------------------------------------------------------------------------------------

def run_threshold(conf, tau):
    """Index of the first rung whose confidence >= tau (last rung if none). conf: (M+1, N)."""
    ok = conf >= tau
    ok[-1] = True
    return ok.argmax(axis=0)


@dataclass
class StoppingModel:
    looks: np.ndarray                        # delays in frames, increasing
    fps: float
    temps: np.ndarray                        # one temperature per rung
    edges: list                              # per rung: inner bin edges of the confidence
    reward: np.ndarray                       # (M+1, C, B)
    trans: list                              # per rung m < M: (C*B, C*B) row-stochastic
    n_classes: int
    n_bins: int
    weights: np.ndarray = field(default=None)

    def states(self, probs):
        """probs: (M+1, N, C) raw rung outputs -> (pred (M+1, N), bin (M+1, N), calibrated probs)."""
        cal = np.stack([apply_temperature(probs[m], self.temps[m]) for m in range(len(self.looks))])
        pred = cal.argmax(axis=2)
        conf = cal.max(axis=2)
        b = np.stack([np.searchsorted(self.edges[m], conf[m], side="right") for m in range(len(self.looks))])
        return pred, b, cal

    def values(self, lam):
        """Backward induction. Returns stop[m] (C, B) booleans: stop if reward >= continuation."""
        M = len(self.looks) - 1
        V = self.reward[M].copy()
        stop = [None] * (M + 1)
        stop[M] = np.ones_like(V, dtype=bool)
        for m in range(M - 1, -1, -1):
            cost = lam * (self.looks[m + 1] - self.looks[m]) / self.fps
            cont = (self.trans[m] @ V.reshape(-1)).reshape(V.shape) - cost
            r = self.reward[m]
            stop[m] = r >= cont
            V = np.where(stop[m], r, cont)
        return stop

    def decide(self, probs, lam):
        """Rung index chosen for each frame (first rung whose state is in the stopping region)."""
        pred, b, _ = self.states(probs)
        stop = self.values(lam)
        M = len(self.looks) - 1
        choice = np.full(pred.shape[1], M)
        undecided = np.ones(pred.shape[1], bool)
        for m in range(M + 1):
            here = undecided & stop[m][pred[m], b[m]]
            choice[here] = m
            undecided &= ~here
        return choice


def fit_stopping(probs, y, looks, fps=30.0, n_bins=8, alpha=1.0, weights="balanced"):
    """Fit temperatures, bins, rewards and transitions on calibration data.

    probs: (M+1, N, C) rung outputs aligned to target frames (no NaN rows); y: (N,) true class indices.
    """
    probs = np.asarray(probs, float)
    Mp1, N, C = probs.shape
    temps = np.array([fit_temperature(probs[m], y) for m in range(Mp1)])
    cal = np.stack([apply_temperature(probs[m], temps[m]) for m in range(Mp1)])
    pred, conf = cal.argmax(axis=2), cal.max(axis=2)
    if weights == "balanced":
        freq = np.bincount(y, minlength=C) / len(y)
        w = np.where(freq > 0, 1.0 / np.maximum(freq, EPS), 0.0)
        w = w / np.sum(freq * w)
    else:
        w = np.ones(C)
    edges = [np.unique(np.quantile(conf[m], np.linspace(0, 1, n_bins + 1)[1:-1])) for m in range(Mp1)]
    b = np.stack([np.searchsorted(edges[m], conf[m], side="right") for m in range(Mp1)])
    B = n_bins
    gain = w[y] * (pred == y[None, :])                                   # (M+1, N)
    reward = np.zeros((Mp1, C, B))
    count = np.zeros((Mp1, C, B))
    for m in range(Mp1):
        np.add.at(reward[m], (pred[m], b[m]), gain[m])
        np.add.at(count[m], (pred[m], b[m]), 1)
    prior = gain.mean(axis=1)[:, None, None]                             # shrink empty states to the rung mean
    reward = (reward + prior) / (count + 1)
    trans = []
    for m in range(Mp1 - 1):
        s0 = pred[m] * B + b[m]
        s1 = pred[m + 1] * B + b[m + 1]
        T = np.full((C * B, C * B), alpha / (C * B))
        np.add.at(T, (s0, s1), 1.0)
        trans.append(T / T.sum(axis=1, keepdims=True))
    return StoppingModel(np.asarray(looks), fps, temps, edges, reward, trans, C, B, w)
