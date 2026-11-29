# EthoLive: learning under temporal information constraints

A classifier that labels a stream can often improve a label by waiting for later samples, but waiting delays the answer.
This repository holds the code for a study of how long to wait, whether a policy can choose the delay for each sample, and
what the usual summary of such a policy (a score and a mean delay) can hide.

**Paper (research preprint):** [When to Wait: What an Average Delay Hides in Streaming Classification](paper/EthoLive_Preprint.pdf)

## Main findings

| Setting | Finding | Status |
|---|---|---|
| Activity data (UCI HAPT, 9 test subjects) | A history-dependent stopping policy had higher macro F1 than a fixed 0.1 s delay (0.791 against 0.764) at a lower mean delay (0.091 against 0.100 s). It waited 0.327 s on rare postural transitions against 0.068 s elsewhere. The median time to the first correct label of a transition was 0.48 s against 0.16 s. | Tests fixed in advance in a local record, not an external preregistration |
| Same, against a confidence threshold | +0.009 macro F1. Not robust: positive in 6 of 9 subjects, per-subject sign-flip p = 0.12 | Fragile |
| Mouse behavior (CalMS21 Task 2, 77 videos) | Macro F1 0.791, against 0.784 (confidence threshold) and 0.774 (fixed delay) | Locked test; labels had been read before for another model |
| Mouse event timing | Later detection of mounting. Little evidence of a typical delay for attack on the same events | Exploratory |
| 11 mouse and fly behaviors | The gain from a 0.2 s wait was larger for shorter bouts (Spearman -0.82). No clear trend at the longest delay | Development data |
| Fruit flies | The adaptive policy did not consistently beat a fixed delay | Development data |

We do not propose a new stopping algorithm. The mouse implementation did not keep up with 30 frames per second; all delays
in the paper are observation delays.

## Methods
Networks that differ only in how many later samples they see (delays of 0 to about 1 s). Policies: fixed delay, confidence
thresholds, finite-state optimal stopping with uniform and balanced rewards, regression on the prediction history, and
simplified adaptations of CALIMERA and ECONOMY. Preprocessing reads no future frames; this is tested by changing future inputs.

## Layout
- `etholive/` package: features, preprocessing (`quality.py`), networks, stopping policies (`policies.py`, `adaptive.py`)
- `scripts/` experiments; each file states its purpose and command. `tests/` automated tests
- `study/Experiments/` protocols, lock records and numerical results; `study/paper_assets/` tables and figures of the paper
- `results/paper/`, `outputs/` saved results that the table scripts read; `docs/` the CalMS21 data layout

## Install and test
    python3.12 -m venv .venv && source .venv/bin/activate
    pip install -e ".[dev,figures]"
    pytest -q
Tests that need data sets or trained networks are skipped. Rebuild the newest tables from saved results with
`python scripts/make_tmlr_assets.py`. Full instructions and limits: [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Data
Not included. [CalMS21](https://data.caltech.edu/records/s0vdx-0k302), [Fly vs. Fly](https://data.caltech.edu/records/zrznw-w7386),
[UCI HAPT](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions).
Stated terms disagree for CalMS21 and for HAPT (see the paper's appendix). Use them under their providers' terms.

## Limitations
Nine activity test subjects; mouse test labels examined before; fly and fixed-delay results are development results; the
published-method baselines are adaptations; no end-to-end retraining has been reproduced; no live closed-loop experiment.

## Citation, authorship and licence
See [CITATION.cff](CITATION.cff) and [CONTRIBUTIONS.md](CONTRIBUTIONS.md). No licence has been granted yet, so default
copyright applies. [LiveTracker](https://github.com/AvaSajjadi/LiveTracker) is a separate team software project.
