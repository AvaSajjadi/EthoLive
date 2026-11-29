"""Post hoc baselines (planned AFTER Task 2 was scored; exploratory): two published early-classification triggers,
REIMPLEMENTED here for frame labelling. They are not the authors' code and not exact reproductions.

CALIMERA-style (Bilski and Jastrzebska 2023). Inputs per delay: calibrated probabilities, top probability, margin.
  Cost of stopping at m: 1 - top probability (expected 0/1 loss) + lam d_m / 30. Backward from the last delay, a
  regressor learns cost[m+1] - cost[m]; where its prediction is negative, cost[m] takes the value cost[m+1]. At test
  time stop at the first m whose predicted difference is positive.
  Departure: the original uses exact RBF kernel ridge, which is not feasible for about 10^5 frames; here the RBF
  kernel is approximated with 300 Nystroem features followed by ridge (penalty 1).

ECONOMY-gamma-style (Achenchabe et al. 2021). At each delay frames are grouped into 8 quantile groups of the top
  probability; group transitions and per-group confusion tables are estimated. At delay m the expected 0/1 loss plus
  delay cost of every later delay is computed through the group Markov chain; stop when "now" is the cheapest.

Same temperatures, delays, budgets, development protocol and bootstrap as the other policies.

    python scripts/posthoc_early_classification.py OUTDIR
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from etholive import policies as po                                       # noqa: E402
from locked_eval import BOOT_SEED, N_BOOT, counts_by_video, paired       # noqa: E402
from policy_experiment import FPS, halves, load, row                     # noqa: E402

REV = ROOT / "study/Experiments/Independent_Validation"
LAMS = np.concatenate([[0.0], np.geomspace(1e-3, 3.0, 36)])
BUDGETS = (1, 3, 6)


class Calimera(po.Base):
    def fit(self, P, y):
        cal = self.fit_base(P, y)
        self.X = [self.features(cal[m]) for m in range(len(self.looks))]
        rng = np.random.default_rng(0)
        self.maps, self.Z = [], []
        for m in range(len(self.looks) - 1):
            gamma = 1.0 / self.X[m].shape[1]
            mapping = Nystroem(kernel="rbf", gamma=gamma, n_components=300, random_state=int(rng.integers(1 << 31)))
            self.maps.append(mapping.fit(self.X[m]))
            self.Z.append(mapping.transform(self.X[m]).astype(np.float32))
        self.cal_fit, self.cache = cal, {}
        return self

    @staticmethod
    def features(p):
        top = np.sort(p, axis=1)
        return np.concatenate([p, top[:, -1:] - top[:, -2:-1], top[:, -1:]], axis=1).astype(np.float32)

    def halters(self, lam):
        if lam not in self.cache:
            M = len(self.looks) - 1
            cost = np.stack([1 - self.cal_fit[m].max(1) + lam * self.looks[m] / FPS for m in range(M + 1)])
            models = [None] * M
            for m in range(M - 1, -1, -1):
                models[m] = Ridge(alpha=1.0).fit(self.Z[m], cost[m + 1] - cost[m])
                wait = models[m].predict(self.Z[m]) < 0
                cost[m, wait] = cost[m + 1, wait]
            self.cache[lam] = models
        return self.cache[lam]

    def grid(self):
        return list(LAMS)

    def prepare(self, P):
        cal = self.calibrate(P)
        Z = [self.maps[m].transform(self.features(cal[m])).astype(np.float32) for m in range(len(self.looks) - 1)]
        return Z, cal.argmax(2)

    def choose(self, prep, lam):
        Z, pred = prep
        models = self.halters(lam)
        rung = np.full(pred.shape[1], len(self.looks) - 1)
        open_ = np.ones(pred.shape[1], bool)
        for m, model in enumerate(models):
            here = open_ & (model.predict(Z[m]) > 0)
            rung[here] = m
            open_ &= ~here
        return rung

    def emit(self, prep, rung):
        return self._gather(prep[1], rung)


class EconomyGamma(po.Base):
    K = 8

    def fit(self, P, y):
        cal = self.fit_base(P, y)
        M1, C = len(self.looks), P.shape[2]
        top, pred = cal.max(2), cal.argmax(2)
        self.edges = [np.quantile(top[m], np.linspace(0, 1, self.K + 1)[1:-1]) for m in range(M1)]
        g = np.stack([np.searchsorted(self.edges[m], top[m], side="right") for m in range(M1)])
        self.loss = np.zeros((M1, self.K))
        for m in range(M1):
            wrong = (pred[m] != y).astype(float)
            n = np.bincount(g[m], minlength=self.K)
            self.loss[m] = (np.bincount(g[m], weights=wrong, minlength=self.K) + wrong.mean()) / (n + 1)
        self.trans = []
        for m in range(M1 - 1):
            T = np.full((self.K, self.K), 1.0 / self.K)
            np.add.at(T, (g[m], g[m + 1]), 1.0)
            self.trans.append(T / T.sum(1, keepdims=True))
        return self

    def grid(self):
        return list(LAMS)

    def prepare(self, P):
        cal = self.calibrate(P)
        g = np.stack([np.searchsorted(self.edges[m], cal[m].max(1), side="right") for m in range(len(self.looks))])
        return g, cal.argmax(2)

    def stop_table(self, lam):
        """(delays, groups): True where stopping now is no worse than the expected cost at every later delay."""
        M1 = len(self.looks)
        stop = np.ones((M1, self.K), bool)
        for m in range(M1 - 1):
            member = np.eye(self.K)
            future = []
            for j in range(m + 1, M1):
                member = member @ self.trans[j - 1]
                future.append(member @ self.loss[j] + lam * self.looks[j] / FPS)
            stop[m] = self.loss[m] + lam * self.looks[m] / FPS <= np.min(future, axis=0)
        return stop

    def choose(self, prep, lam):
        g, _ = prep
        stop = self.stop_table(lam)
        rung = np.full(g.shape[1], len(self.looks) - 1)
        open_ = np.ones(g.shape[1], bool)
        for m in range(len(self.looks)):
            here = open_ & stop[m][g[m]]
            rung[here] = m
            open_ &= ~here
        return rung

    def emit(self, prep, rung):
        return self._gather(prep[1], rung)


METHODS = {"calimera_style": Calimera, "economy_gamma_style": EconomyGamma}


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    d = load(ROOT / "outputs/adaptive/mouse.npz")
    args = (d["looks"], d["behaviors"], d["background"])
    half = halves(d, "sessions")
    rows, tests = [], []
    sets = {}
    for name in ("task2", "task1_test"):
        z = np.load(REV / name / "predictions.npz", allow_pickle=True)
        raw = np.load(ROOT / f"outputs/eval/{name}.npz", allow_pickle=True)
        position = pd.MultiIndex.from_arrays([raw["session"].astype(str), raw["frame"]]).get_indexer(
            pd.MultiIndex.from_arrays([z["session"].astype(str), z["frame"]]))
        assert (position >= 0).all()
        sets[name] = (z, raw["probs"][:, position].astype(float))
    for method, cls in METHODS.items():
        t0 = time.time()
        pred_dev = {b: np.zeros(len(d["y"]), int) for b in BUDGETS}
        rung_dev = {b: np.zeros(len(d["y"]), int) for b in BUDGETS}
        for f in (0, 1):
            fit, ev = half == f, half != f
            policy = cls(*args).fit(d["P"][:, fit], d["y"][fit])
            prep_fit, prep_ev = policy.prepare(d["P"][:, fit]), policy.prepare(d["P"][:, ev])
            for b in BUDGETS:
                knob, _ = po.select_for_budget(policy, prep_fit, b)
                r = policy.choose(prep_ev, knob)
                pred_dev[b][ev], rung_dev[b][ev] = policy.emit(prep_ev, r), r
        for b in BUDGETS:
            rows.append({"set": "development", "method": method, "budget_frames": b, **row(d, pred_dev[b], rung_dev[b])})
        print(f"{method} development done ({time.time() - t0:.0f} s)", flush=True)
        policy = cls(*args).fit(d["P"], d["y"])
        prep = policy.prepare(d["P"])
        knobs = {b: po.select_for_budget(policy, prep, b)[0] for b in BUDGETS}
        for name, (z, P) in sets.items():
            data = {**d, "y": z["y"]}
            prep = policy.prepare(P)
            videos, video = np.unique(z["session"].astype(str), return_inverse=True)
            draws = np.random.default_rng(BOOT_SEED).integers(0, len(videos), size=(N_BOOT, len(videos)))
            for b in BUDGETS:
                r = policy.choose(prep, knobs[b])
                pred = policy.emit(prep, r)
                rows.append({"set": name, "method": method, "budget_frames": b, "knob": float(knobs[b]), **row(data, pred, r)})
                if b == 3:
                    mine = counts_by_video(z["history_accuracy_stopping|3|pred"], z["y"], video, len(videos), d["behaviors"])
                    theirs = counts_by_video(pred, z["y"], video, len(videos), d["behaviors"])
                    tests.append({"set": name, "comparison": f"history_accuracy_stopping - {method}",
                                  **paired(mine, theirs, draws)})
                    np.savez_compressed(out / f"{method}_{name}_budget3.npz", pred=pred.astype(np.int8), rung=r.astype(np.int8))
            print(f"{method} {name} done ({time.time() - t0:.0f} s)", flush=True)
            pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
        pd.DataFrame(tests).to_csv(out / "comparisons.csv", index=False)
    print(pd.DataFrame(rows)[["set", "method", "budget_frames", "macro_f1", "mean_s", "p90_s"]].round(4).to_string(index=False))
    print(pd.DataFrame(tests).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
