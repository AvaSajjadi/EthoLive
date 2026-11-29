"""How often do the original and the strictly causal preprocessing differ? Keypoints and scores only; no labels used.

    python scripts/causal_audit.py OUT.csv
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from etholive import scopescore_mouse as sc                                       # noqa: E402
from etholive.calms21 import _read_json, _sessions, flag_quality, load_calms21     # noqa: E402

man = json.loads((ROOT / "splits/split_manifest.json").read_text())
files = [("task1_train", "data/raw/calms21/calms21_task1_train.json"),
         ("task1_test", "data/raw/calms21/calms21_task1_test.json"),
         ("task2_train", "data/raw/calms21_task2/calms21_task2_train.json"),
         ("task2_test", "data/raw/calms21_task2/calms21_task2_test.json")]
rows = []
for name, path in files:
    recs = _sessions(_read_json(ROOT / path))
    for sid in sorted(recs):
        poses, _ = load_calms21({"g": {sid: recs[sid]}})
        poses = sc.fix_nose_tail_swaps(poses)
        a, b = flag_quality(poses, "original"), flag_quality(poses, "causal")
        use = lambda f: (f["valid"] | f["imputed"]).to_numpy(bool)
        part = name
        if name == "task1_train":
            part = "task1_validation" if sid in man["validation"] else "task1_train"
        rows.append({"set": part, "session": sid, "rows": len(poses),
                     "raw_missing": int(poses[["x", "y"]].isna().any(axis=1).sum()),
                     "low_conf": int(a["low_conf"].sum()), "imputed_original": int(a["imputed"].sum()),
                     "frozen_original": int(a["frozen"].sum()), "frozen_causal": int(b["frozen"].sum()),
                     "usable_differs": int((use(a) != use(b)).sum()),
                     "imputed_differs": int((a["imputed"].to_numpy(bool) != b["imputed"].to_numpy(bool)).sum()),
                     "xy_differs": int((~np.isclose(a[["x", "y"]], b[["x", "y"]], equal_nan=True)).any(axis=1).sum())})
    del recs
    gc.collect()
    pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
    print("done", name, flush=True)
t = pd.DataFrame(rows)
print(t.groupby("set").sum(numeric_only=True).T.to_string())
