"""Computational latency of the adaptive system, measured in a frame-by-frame streaming loop.

Frames of a recorded video are processed in order; nothing later than the current frame is available. Per new frame:
decode, pose network, causal features over a trailing 180-frame buffer, then the delay networks and the stopping
decisions. "lazy" evaluates a delay setting only when a still-undecided target needs it. No behaviour label is read.

    python scripts/bench_adaptive.py --out DIR [--frames 600] [--warmup 100]

Writes runtime_benchmarks.csv, stream_check.json and environment.json. This measures processing time on one laptop
with a video file; camera acquisition is not measured.
"""

from __future__ import annotations

import argparse
import json
import pickle
import platform
import resource
import subprocess
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import lookahead_sweep as lw                                                     # noqa: E402
from etholive import model as etholive, policies as po                           # noqa: E402
from etholive import scope_model as sm, scopescore_mouse as sc                   # noqa: E402

LOOKS = (0, 3, 6, 10, 15, 31)
WINDOW, BUFFER, FRAME_MS = 63, 180, 1000 / 30
PARAMS = sc.ScopeParams(keypoint_smoothing=True, preprocessing="causal")
METHODS = ("history_accuracy_stopping", "calibrated_confidence_threshold")


def ms(f):
    t0 = time.perf_counter()
    out = f()
    return out, 1000 * (time.perf_counter() - t0)


def summary(component, values, **extra):
    v = np.asarray(values, float)
    return {"component": component, **extra, "n": len(v), "mean_ms": v.mean(), "median_ms": np.median(v),
            "sd_ms": v.std(ddof=1) if len(v) > 1 else 0.0, "p90_ms": np.quantile(v, 0.9),
            "p95_ms": np.quantile(v, 0.95), "p99_ms": np.quantile(v, 0.99), "max_ms": v.max()}


class Decider:
    """One target at one rung: calibrate and decide, using outputs 0..m only."""

    def __init__(self, policy, name, knob):
        self.policy, self.name, self.knob = policy, name, knob

    def step(self, history, m):
        p = self.policy
        cal = np.stack([po.ad.apply_temperature(history[i][None], p.temps[i]) for i in range(m + 1)])
        label = int(cal[m, 0].argmax())
        if m == len(LOOKS) - 1:
            return True, label
        if self.name == "calibrated_confidence_threshold":
            return bool(cal[m, 0].max() >= self.knob), label
        x = po.history_features(cal, m)
        later = np.array(LOOKS[m + 1:])
        gains = np.array([p.gain[m, j].predict(x)[0] for j in range(m + 1, len(LOOKS))])
        return bool((gains - self.knob * (later - LOOKS[m]) / 30.0).max() <= 0), label


def queue_latency(service_ms):
    """Frames arrive every 33.3 ms and are processed in order on one worker: waiting + service per frame."""
    done, out = 0.0, []
    for i, s in enumerate(service_ms):
        arrive = i * FRAME_MS
        done = max(arrive, done) + s
        out.append(done - arrive)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--video", default="data/raw/calms21_video/mouse064_task1_annotator1.mp4")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import cv2

    pose_device = "mps" if torch.backends.mps.is_available() else "cpu"
    eyes = etholive.load_eyes(ROOT / "models/etholive/mouse.pt", device=pose_device)
    teams = [lw.train_arm(ROOT / "outputs/paper/lookahead/mouse", k, None, None, None, None, width=64,
                          dilations=(1, 2, 4, 8, 16)) for k in LOOKS]
    fitted = pickle.loads((ROOT / "outputs/eval/fitted_policies.pkl").read_bytes())
    knobs = json.loads((ROOT / "study/Experiments/"
                        "Independent_Validation/lock_manifest.json").read_text())["knobs"]
    deciders = {n: Decider(fitted[n], n, knobs[f"{n}|3"]["knob"]) for n in METHODS}
    timing = defaultdict(list)

    # 1-3. decode, pose, features, over a real video
    cap = cv2.VideoCapture(str(ROOT / a.video))
    buffer, rows_by_frame, feature_rows, frame = deque(maxlen=BUFFER), [], [], 0
    total = a.frames + a.warmup
    while frame < total:
        (ok, image), t_decode = ms(cap.read)
        if not ok:
            break
        points, t_pose = ms(lambda: eyes.find_mice(image))
        if pose_device == "mps":
            torch.mps.synchronize()
        if points is None:
            points = pd.DataFrame([(m, k, np.nan, np.nan, 0.0) for m in PARAMS_MICE for k in PARAMS_KEYS],
                                  columns=["mouse", "keypoint", "x", "y", "score"])
        rows = points.assign(session="stream", frame=frame, time_s=frame / 30.0)
        buffer.append(rows)
        rows_by_frame.append(rows)
        feats, t_features = ms(lambda: sc.session_features(pd.concat(buffer, ignore_index=True), PARAMS))
        feature_rows.append(feats.iloc[-1:])
        if frame >= a.warmup:
            timing["video_decode"].append(t_decode)
            timing["pose_network"].append(t_pose)
            timing["causal_features_180_frame_buffer"].append(t_features)
        frame += 1
    streamed = pd.concat(feature_rows, ignore_index=True)

    # does the trailing buffer reproduce whole-recording features?
    whole = sc.session_features(pd.concat(rows_by_frame, ignore_index=True), PARAMS)
    arrays = []
    for team, norm, info in teams:
        xs = sm.session_arrays(streamed, None, ["stream"], info["feature_columns"], norm, classes=info["classes"])["stream"][0]
        xw = sm.session_arrays(whole, None, ["stream"], info["feature_columns"], norm, classes=info["classes"])["stream"][0]
        arrays.append((xs, xw))
    with torch.no_grad():
        offline = np.stack([torch.softmax(t[0](torch.from_numpy(arrays[i][0])[None])[0], -1).numpy()
                            for i, t in enumerate(teams)])
        offline_whole = np.stack([torch.softmax(t[0](torch.from_numpy(arrays[i][1])[None])[0], -1).numpy()
                                  for i, t in enumerate(teams)])
    check = {"frames": len(streamed), "warmup_frames": a.warmup,
             "buffer_vs_whole_max_abs_probability_difference": float(np.abs(offline - offline_whole)[:, a.warmup:].max()),
             "buffer_vs_whole_label_agreement": float((offline.argmax(2) == offline_whole.argmax(2))[:, a.warmup:].mean())}

    # 4-9. the network and policy loop, in temporal order
    def ensemble(m, now):
        x = torch.from_numpy(arrays[m][0][max(0, now - WINDOW + 1): now + 1])[None]
        with torch.no_grad():
            return torch.softmax(teams[m][0](x)[0, -1], -1).numpy()

    n = len(streamed)
    for threads in (1,):
        torch.set_num_threads(threads)
        for now in range(a.warmup, n):
            x = torch.from_numpy(arrays[0][0][max(0, now - WINDOW + 1): now + 1])[None]
            with torch.no_grad():
                timing["one_network"].append(ms(lambda: teams[0][0].nets[0](x))[1])
            timing["one_ensemble_of_3"].append(ms(lambda: ensemble(0, now))[1])
            timing["all_6_settings_18_networks"].append(ms(lambda: [ensemble(m, now) for m in range(6)])[1])
        loops = {"fixed_delay_3_frames": None, **deciders}
        for name, decider in loops.items():
            pending, decisions, evals = {}, {}, []
            for now in range(n):
                t0 = time.perf_counter()
                policy_ms, used = 0.0, 0
                if decider is None:
                    p = ensemble(1, now)
                    used = 1
                    if now >= 3:
                        decisions[now - 3] = (int(p.argmax()), 1)
                else:
                    pending[now] = []
                    for m, d in enumerate(LOOKS):
                        target = now - d
                        if target not in pending or len(pending[target]) != m:
                            continue                        # already decided: this setting is not needed for it
                        pending[target].append(ensemble(m, now))
                        used += 1
                        (stop, label), t = ms(lambda: decider.step(pending[target], m))
                        policy_ms += t
                        if stop:
                            decisions[target] = (label, m)
                            del pending[target]
                spent = 1000 * (time.perf_counter() - t0)
                if now >= a.warmup:
                    timing[f"loop:{name}:networks_and_policy"].append(spent)
                    timing[f"loop:{name}:policy_only"].append(policy_ms)
                    evals.append(used)
            check[f"{name}:mean_settings_evaluated_per_frame"] = float(np.mean(evals))
            if decider is not None:
                P = offline.copy()
                aligned = np.full_like(P, np.nan)
                for m, d in enumerate(LOOKS):
                    aligned[m, : n - d] = P[m, d:]
                usable = np.arange(a.warmup, n - 31)
                prep = decider.policy.prepare(aligned[:, usable].astype(float))
                rung = decider.policy.choose(prep, decider.knob)
                pred = decider.policy.emit(prep, rung)
                got = np.array([decisions[t] for t in usable])
                check[f"{name}:stream_matches_offline_label"] = float((got[:, 0] == pred).mean())
                check[f"{name}:stream_matches_offline_setting"] = float((got[:, 1] == rung).mean())
                check[f"{name}:mean_observation_delay_s"] = float(np.mean(np.array(LOOKS)[got[:, 1]]) / 30)

    results = [summary(k, v) for k, v in timing.items()]
    # per-frame total (decode excluded: a camera replaces it) and in-order queueing at 30 frames per second
    base = np.array(timing["pose_network"]) + np.array(timing["causal_features_180_frame_buffer"])
    for name in ("fixed_delay_3_frames", *METHODS):
        service = base + np.array(timing[f"loop:{name}:networks_and_policy"])
        results.append(summary(f"total_processing:{name}", service,
                               frames_per_second=1000 / service.mean(), share_over_33ms=float((service > FRAME_MS).mean())))
        waiting = queue_latency(service)
        results.append(summary(f"processing_plus_queue_at_30fps:{name}", waiting, final_frame_ms=float(waiting[-1])))
    pd.DataFrame(results).to_csv(out / "runtime_benchmarks.csv", index=False)
    (out / "stream_check.json").write_text(json.dumps(check, indent=2) + "\n")
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    memory = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
    env = {"os": platform.platform(), "processor": chip, "memory_gb": memory / 2 ** 30, "python": platform.python_version(),
           "torch": torch.__version__, "pose_device": pose_device, "network_and_policy_device": "cpu",
           "torch_threads_for_networks": 1, "precision": "float32", "batch_size": 1, "window_frames": WINDOW,
           "feature_buffer_frames": BUFFER, "warmup_frames": a.warmup, "measured_frames": n - a.warmup,
           "parameters_one_network": int(sum(p.numel() for p in teams[0][0].nets[0].parameters())),
           "networks_total": 18, "peak_resident_memory_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30,
           "video": a.video, "not_measured": ["camera acquisition", "output hardware", "GPU utilisation"]}
    (out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    print(pd.DataFrame(results)[["component", "mean_ms", "median_ms", "p95_ms", "p99_ms"]].round(2).to_string(index=False))
    print(json.dumps(check, indent=2))


from etholive.calms21 import KEYPOINTS as PARAMS_KEYS, MICE as PARAMS_MICE       # noqa: E402

if __name__ == "__main__":
    main()
