"""Rebuild mouse and fly features with causal preprocessing and compare them with the tables the ladders were trained on.

    python scripts/causal_features_check.py OUTDIR
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from etholive import flyvsfly as fv, scopescore_fly as sf, scopescore_mouse as sc   # noqa: E402
from etholive.calms21 import _read_json, _sessions, load_calms21                    # noqa: E402
import train_fly_v2 as v2                                                           # noqa: E402

OUT = Path(sys.argv[1])


def compare(new, old, where):
    old = old.sort_values(["session", "frame"]).reset_index(drop=True)
    new = new.sort_values(["session", "frame"]).reset_index(drop=True)
    assert (old[["session", "frame"]].astype(str).values == new[["session", "frame"]].astype(str).values).all()
    cols = [c for c in old.columns if c not in ("session", "frame", "time_s", "tracking_ok")]
    a = old[cols].apply(pd.to_numeric, errors="coerce").astype("float32").to_numpy()
    b = new[cols].apply(pd.to_numeric, errors="coerce").astype("float32").to_numpy()
    diff = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    return {**where, "frames": len(a), "features": len(cols), "cells_differ": int(diff.sum()),
            "frames_differ": int(diff.any(1).sum()),
            "max_abs_diff": float(np.nanmax(np.abs(a - b)[diff])) if diff.any() else 0.0}


rows = []
stored = pd.read_parquet(ROOT / "data/processed_scope/geometry_swap_smooth.parquet")
recs = _sessions(_read_json(ROOT / "data/raw/calms21/calms21_task1_train.json"))
params = sc.ScopeParams(keypoint_smoothing=True, preprocessing="causal")
for sid in sorted(set(stored["session"])):
    poses, _ = load_calms21({"g": {sid: recs[sid]}})
    rows.append(compare(sc.session_features(poses, params), stored[stored["session"] == sid], {"data": "mouse", "recording": sid}))
    gc.collect()
pd.DataFrame(rows).to_csv(OUT / "causal_feature_equality.csv", index=False)
print("mouse done", flush=True)

fly = []
for pq in sorted((ROOT / "data/processed_fly/eyes2").glob("*[0-9].parquet")):
    poses = pd.read_parquet(pq)
    old = pd.read_parquet(pq.with_name(pq.stem + "_features.parquet"))
    bmb = pq.stem.startswith("bmb")
    setup = fv.calibrate_live(poses, (640, 480)) if bmb else None
    p = sf.FlyParams(**{**v2.PARAMS.to_dict(), "preprocessing": "causal"})
    new = sf.session_features(poses, p, setup=setup)
    o = sf.flag_quality(poses, v2.PARAMS)
    r = compare(new, old, {"data": "fly", "recording": pq.stem})
    r["imputed_rows_original"] = int(o["imputed"].sum())
    r["pose_rows"] = len(poses)
    r["whole_recording_calibration"] = bmb
    rows.append(r)
    print(pq.stem, r["frames_differ"], r["imputed_rows_original"], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "causal_feature_equality.csv", index=False)
t = pd.DataFrame(rows)
print(t.groupby("data")[["frames", "frames_differ", "cells_differ", "imputed_rows_original"]].sum().to_string())
