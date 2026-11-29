"""Why do fly features differ between the two preprocessing configurations? No labels read.

For each recording: (1) does the original configuration reproduce the stored table the ladders were trained on?
(2) can every differing frame be traced to a filled keypoint, i.e. does it lie after (frame - 3) of a filled one?

    python scripts/causal_fly_cause.py OUT.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from etholive import scopescore_fly as sf          # noqa: E402
import train_fly_v2 as v2                          # noqa: E402


def matrix(t, cols):
    return t.sort_values("frame")[cols].apply(pd.to_numeric, errors="coerce").to_numpy("float32")


rows = []
for name in ("agg3", "agg5", "wild9", "wild11", "hyper4"):          # evaluation recordings of the fly ladders
    poses = pd.read_parquet(ROOT / f"data/processed_fly/eyes2/{name}.parquet")
    stored = pd.read_parquet(ROOT / f"data/processed_fly/eyes2/{name}_features.parquet")
    cols = [c for c in stored.columns if c not in ("session", "frame", "time_s", "tracking_ok")]
    original = sf.session_features(poses, v2.PARAMS)
    causal = sf.session_features(poses, sf.FlyParams(**{**v2.PARAMS.to_dict(), "preprocessing": "causal"}))
    s, a, b = matrix(stored, cols), matrix(original, cols), matrix(causal, cols)
    differs = lambda p, q: ~((p == q) | (np.isnan(p) & np.isnan(q)))
    changed = differs(a, b).any(1)
    flags = sf.flag_quality(sf.fix_head_abdomen(poses), v2.PARAMS)
    filled = np.sort(flags.loc[flags["imputed"], "frame"].unique())
    frames = np.sort(stored["frame"].to_numpy())
    lag = []
    for f in frames[changed]:
        i = np.searchsorted(filled, f + 3, side="right") - 1
        lag.append(f - filled[i] if i >= 0 else np.inf)
    lag = np.array(lag)
    rows.append({"recording": name, "frames": len(frames), "original_mode_vs_stored_frames_differ": int(differs(s, a).any(1).sum()),
                 "filled_frames": len(filled), "frames_changed_by_causal": int(changed.sum()),
                 "changed_before_any_nearby_fill": int(np.isinf(lag).sum()),
                 "frames_changed_ahead_of_fill": int((lag < 0).sum()),
                 "median_frames_after_fill": float(np.median(lag)) if len(lag) else 0.0,
                 "p99_frames_after_fill": float(np.quantile(lag, 0.99)) if len(lag) else 0.0})
    pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
    print(rows[-1], flush=True)
