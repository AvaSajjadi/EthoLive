"""Exploratory check of the onset-latency result on the SAME transition bouts for both policies (locked decisions;
nothing refitted). Also counts a missed bout as infinitely late.

    python scripts/har_common_bouts.py OUT.json
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import har_study as har                                                   # noqa: E402
from har_study import BoostedFixed                                        # noqa: E402,F401  (pickle looks it up here)

fitted, _ = pickle.loads((har.OUT / "policies.pkl").read_bytes())
manifest = json.loads((har.REV / "lock_manifest.json").read_text())
d = har.dataset("test", har.TEST_SUBJECTS)
lat = {}
for name in ("fixed_delay", "calibrated_confidence_threshold", "history_accuracy_stopping"):
    policy = fitted[name]
    prep = policy.prepare(d["P"])
    knob = manifest["knobs"][name]
    rung = policy.choose(prep, int(knob) if name == "fixed_delay" else knob)
    lat[name] = har.onsets(policy.emit(prep, rung), rung, d).latency.to_numpy()
out = {}
for name in ("calibrated_confidence_threshold", "history_accuracy_stopping"):
    a, b = lat[name], lat["fixed_delay"]
    both = ~np.isnan(a) & ~np.isnan(b)
    diff = a[both] - b[both]
    out[name] = {"bouts": int(len(a)), "found_by_both": int(both.sum()),
                 "median_latency_policy": float(np.median(a[both])), "median_latency_fixed": float(np.median(b[both])),
                 "median_paired_difference": float(np.median(diff)), "share_later": float((diff > 1e-9).mean()),
                 "share_earlier": float((diff < -1e-9).mean()),
                 "median_with_misses_as_late_policy": float(np.median(np.where(np.isnan(a), np.inf, a))),
                 "median_with_misses_as_late_fixed": float(np.median(np.where(np.isnan(b), np.inf, b))),
                 "share_detected_within_0.2s_policy": float(np.mean(np.nan_to_num(a, nan=np.inf) <= 0.2 + 1e-9)),
                 "share_detected_within_0.2s_fixed": float(np.mean(np.nan_to_num(b, nan=np.inf) <= 0.2 + 1e-9))}
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
