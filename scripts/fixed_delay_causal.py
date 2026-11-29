"""Fixed-delay study rebuilt on strictly causal preprocessing. Uses saved results only; no network is trained.

Mouse rows come from outputs/paper/lookahead (causal mouse features are bit-identical on those sessions);
fly rows come from the retrained causal ladders in outputs/causal/lookahead. All values are on the sessions
that also selected training epochs. The correlation test was specified before the first (non-causal) sweep;
this is a rerun after the preprocessing correction, so it is not a new confirmatory test.

    python scripts/fixed_delay_causal.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import lookahead_sweep as lw                                   # noqa: E402

OUT = ROOT / "results/paper/fixed_delay_causal"
NAMES = {"mouse": ("attack", "investigation", "mount"), "fights": ("lunge", "wing_threat", "tussle", "hold"),
         "courtship": ("wing_extension", "circle", "copul_attempt", "copulation")}


def table(results, durations):
    rows = []
    for data, behaviors in NAMES.items():
        part = results[results["data"] == data]
        mean = part.groupby("look").mean(numeric_only=True)
        for b in behaviors:
            row = {"data": data, "behavior": b, "folds": part["fold"].nunique(), "median_bout_s": durations[b]}
            row.update({f"K{k}": mean.loc[k, f"{b}_f1"] for k in lw.LOOKS})
            row.update({f"gain_K{k}": row[f"K{k}"] - row["K0"] for k in lw.LOOKS[1:]})
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    mouse = pd.read_csv(ROOT / "outputs/paper/lookahead/results.csv").query("data == 'mouse'")
    fly = pd.read_csv(ROOT / "outputs/causal/lookahead/results.csv").query("data != 'mouse'")
    results = pd.concat([mouse, fly], ignore_index=True)
    t = table(results, lw.durations())
    stats = {}
    for k in lw.LOOKS[1:]:
        for label, rows in (("all", t), ("fly_only", t[t["data"] != "mouse"])):
            rho, p = lw.spearman_exact(rows["median_bout_s"], rows[f"gain_K{k}"])
            stats[f"{label}_K{k}"] = {"n": len(rows), "rho": rho, "p": p}
    OUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "results_per_run.csv", index=False)
    t.to_csv(OUT / "summary.csv", index=False)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(t.round(3).to_string(index=False))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
