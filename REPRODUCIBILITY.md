# Reproducibility
Run all commands from the repository root with Python 3.12 after `pip install -e ".[dev,figures]"`.

## What has been checked
| Level | State |
|---|---|
| Full reproduction from raw data | **Not done.** No end-to-end retraining has been reproduced |
| Verification of saved outputs | Headline statistics recomputed by separate code (needs saved per-sample outputs, not included) |
| Regeneration from saved results in this repository | Newest tables and numbers: `python scripts/make_tmlr_assets.py` |
| Tests | `pytest -q`; tests that need data or trained networks are skipped |

## Pipeline (needs the data sets; trained networks and per-sample outputs are not distributed)
| Step | Command |
|---|---|
| Data layout | place the providers' files under `data/raw/` (see each loader: `etholive/calms21.py`, `etholive/flyvsfly.py`, `scripts/har_study.py`) |
| CalMS21 features | `python scripts/build_scope_features.py` (read its header first) |
| Fly features | `python scripts/build_fly_features.py` and the headers of `scripts/train_fly_*.py` |
| Causal preprocessing checks | `python scripts/causal_audit.py`, `causal_features_check.py`, `causal_fly_cause.py` |
| Fixed-delay networks | `python scripts/lookahead_sweep.py --data mouse`; flies: `python scripts/causal_ladders.py train --data fights --fold 3` (also folds 2, 5; courtship A, B), then `extract` |
| Development comparison of policies | `python scripts/policy_experiment.py` |
| Mouse evaluation outputs, then locked scoring | `python scripts/eval_extract.py --set task2`; `python scripts/locked_eval.py lock`; `... score --set task2` |
| Activity study | `python scripts/har_study.py train`, then `lock`, then `score` |
| Fixed-delay summary, simulation | `python scripts/fixed_delay_causal.py`; `python scripts/synthetic_lag.py` |
| Random-delay control, independent check | `python scripts/posthoc_random_mixture.py`; `python scripts/verify_independent.py OUTDIR` |
| Other analyses | `posthoc_boosted_fixed.py`, `posthoc_early_classification.py`, `secondary_analyses.py`, `robustness_adaptive.py`, `bench_adaptive.py` |
| Tables and figures | `python scripts/make_paper_assets.py` (needs the original output folders); `python scripts/make_tmlr_assets.py` |

The locked scoring commands refuse to run when their recorded results exist. The lock digests were computed on the files in
the author's research workspace; path strings were changed for this release, and one source file gained an option after the
mouse lock, so digests will not match these copies. The manuscript source is not distributed here. Development scripts, notes and results for earlier models,
and results made before the leakage correction, are not part of this release; they remain in the repository history
where they were published before, or in the author's private records.

**Hardware.** Timings in the paper: Apple M5 laptop, 24 GB, PyTorch 2.14.1. Training times were not systematically recorded.
**Weights.** Not distributed. The mouse frame branch also needs an initialization model that is not included.
