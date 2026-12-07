# PSCE: forecasting how much data an offline RL learner needs

PSCE (pre-training sample complexity estimator) predicts, before training, how many logged transitions an offline RL algorithm needs to reach near-optimal performance on a given problem. It uses only a small first log, called the pilot.

This repository contains the code, the data generation, the records of three final tests and the commands to rerun them.

## Setting

- Problems: tabular, stochastic MDPs with at most 256 state-action pairs, each logged by a behavior policy.
- Learners: tabular behavior cloning (BC), conservative fitted Q-iteration (CFQI) and implicit Q-learning (IQL).
- Input: the pilot (10·|S||A| transitions), the learner, |S|, |A|, the start distribution and γ = 0.95. PSCE does not see the transition model, the rewards outside the pilot or the behavior policy.
- Output: a probability for each budget x1, x2, x5, x10, x20, x50 and for ">x50" (no budget is enough). Budget xb means b·|S||A| transitions.
- Label: the first budget from which at least 8 of 10 training runs reach a normalized return of 0.95, and keep reaching it at every larger budget.
- Scores: integrated Brier score (IBS) and log loss (LL), averaged per MDP and then over MDPs.

## Method

| Block | Input | Output | Code |
|---|---|---|---|
| 1. Generic statistics | pilot | 18 statistics of the log | `pilot_features` in `scripts/analysis/run_oeh_eighth_cohort_20261014.py` |
| 2. Sampled-MDP training | pilot, learner | the learner's label in 64 MDPs sampled from a posterior fitted to the pilot | `code/oeh/posterior.py`, `code/oeh/predictive.py` |
| 3. Lookahead budget | posterior mean model | transitions needed to rank actions correctly, and risk profiles | `code/oeh/horizon.py` |
| 4. Pilot learning curve | pilot prefixes x2, x5, x10, learner | cross-fitted learning curve of the learner | `pilot_features` (as Block 1) |
| 5. Forecasting heads | 108 inputs from Blocks 1-4 | full, finite-only and robust heads | `scripts/analysis/oeh_final_forecast.py` |
| 6. Novelty gate | heads, distance of the pilot to the training pilots | final forecast | `scripts/analysis/oeh_v2_forecast.py` |

The Baseline uses the same heads on the 18 statistics of Block 1 only. The heads are trained on 720 MDPs. The entry point is `scripts/analysis/oeh_pipeline.py`, and the frozen settings are in `artifacts/week8/oeh_v2_development_2026-10-14/oeh_v2_spec.json`. In the code the method is called OEH (`v2` in Test 1); [GUIDE.md](GUIDE.md#names-in-the-code) lists all names.

## Installation

Python 3.12. From the repository root:

```shell
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-difficulty.txt -r requirements-test.txt
python -m scripts.restore_frozen_runtime
```

The last command restores the frozen data generator under `tmp/` and unpacks the stored checkpoints. Keep the pinned versions (numpy 2.5.1, pandas 2.3.3, scipy 1.18.0, scikit-learn 1.9.1, xgboost 3.3.0); other versions of XGBoost or scikit-learn give different forecasts.

## Usage

The commands below run every step on one MDP of Test 1. Run them in order with the same output folder. Each step compares its result with the stored record of Test 1. [GUIDE.md](GUIDE.md) describes the inputs and outputs in detail.

### Step 1. Generate the data

```shell
python -m scripts.examples.walkthrough data --out demo
```

Input: one MDP of Test 1 and its five behavior policies. Output: `demo/bundle/`, with one pilot and ten training streams per behavior policy. Time: 9 s.

### Step 2. Run the blocks

| Block | Command | Input | Output | Time |
|---|---|---|---|---|
| 1 | `python -m scripts.examples.walkthrough block1 --out demo` | pilot | `demo/pilot_features.csv` | 9 s |
| 2 | `python -m scripts.examples.walkthrough block2 --out demo` | pilot, learner | `demo/oeh_b_groups/` | 19 s |
| 3 | `python -m scripts.examples.walkthrough block3 --out demo` | pilot | `demo/horizon.csv` | 15 s |
| 4 | `python -m scripts.examples.walkthrough block4 --out demo` | pilot prefixes, learner | `demo/pilot_features.csv` | 3 s |
| 5 | `python -m scripts.examples.walkthrough heads --out demo` | 108 inputs per case | `demo/heads.csv` | 91 s |
| 6 | `python -m scripts.examples.walkthrough gate --out demo` | heads, distance | `demo/forecast.csv` | 6 s |

### Step 3. Evaluate

| Step | Command | Input | Output | Time |
|---|---|---|---|---|
| Labels | `python -m scripts.examples.walkthrough label --out demo` | training streams | `demo/labels.csv` | 14 s |
| Scores | `python -m scripts.examples.walkthrough score --out demo` | forecasts, labels | `demo/scores.csv` (IBS, LL) | 3 s |

`python -m scripts.examples.walkthrough all --out demo` runs steps 1 to 3 at once, in about 3 minutes.

## Reproducing the results

```shell
python -m pytest tests/test_sealed_integrity.py     # check that the stored records are unchanged
python -m scripts.reproduce --out reproduce_out     # recompute the forecasts and result tables of Tests 1-3
```

The second command takes about 2 minutes with 8 workers and writes the result tables to `reproduce_out/4_tables.md`.

`scripts.reproduce` compares the new forecasts with the stored ones at a tolerance of 1e-9. On another machine the forecasts may differ by about 1e-7. The command then stops at step 2 and lists the differences in `2_forecast_check.json`, and the walkthrough marks them as `DIFFERENT`. Differences of this size do not change the reported results ([GUIDE.md](GUIDE.md#part-3-evaluate-the-results)).

To regenerate the data of a final test, one source at a time:

```shell
python -m pip install -r requirements-data.txt
python -m scripts.reproduce.data internal --out regenerate_out --steps data,prepare,labels
```

This reruns the code of the test: the MDPs and logged data, Blocks 1-6 and the forecasts, then the labels of the first two MDPs. Each step is compared with the stored records at the same tolerance. One source takes 1 to 4 hours, mostly in Block 2. The sources are `internal`, `forest`, `spibb2`, `colosseum2029` (Test 1), `frozenlake`, `gambler` (Test 2), `mdpp` and `labmaze` (Test 3); four of them need external code ([GUIDE.md, Part 1](GUIDE.md#part-1-generate-the-data)).

## Results

The protocol of each test was fixed before its data were generated, and the forecasts were stored before any learner was trained on them.

| Test | New MDPs | Comparison | Result |
|---|---|---|---|
| Test 1 | 168 generator, 72 Colosseum, 108 SPIBB, 48 forest management | robust head, full head, six other methods | passed |
| Test 2 | 36 FrozenLake, 36 gambler's problem | robust head | not passed |
| Test 3 | 96 MDP Playground, 96 labmaze | Baseline + prefix/FQE; Baseline | passed |

Details are in [docs/final/FINAL_TESTS.md](docs/final/FINAL_TESTS.md). Limitations: the advantage over the robust head depends on the source (Test 2), all MDPs are small and tabular, and the ablation, calibration and per-learner analyses were done after the results were known.

## Repository structure

| Path | Content |
|---|---|
| `code/` | posterior, simulation, lookahead budget, learners and exact evaluation |
| `environments/`, `scripts/data/`, `benchmarks/` | MDP generators, behavior policies, data collection, external benchmarks |
| `scripts/analysis/` | pipeline, runners of the three final tests, comparison methods |
| `scripts/examples/`, `scripts/reproduce/` | step-by-step example and reproduction |
| `artifacts/` | stored records of each experiment ([index](artifacts/README.md)) |
| `docs/final/` | method, data and final tests |

Raw transitions are not stored in the repository; the runners regenerate them. Earlier development versions are not included and are available from the authors on request ([summary](docs/final/HISTORY.md)).

Personal names in 11 recorded files were replaced by `[author]`, `[supervisor]`, `[repository]` or `[document]`. [REDACTIONS.json](REDACTIONS.json) lists these changes so that the integrity checks still pass.

## License

Code: MIT ([LICENSE](LICENSE)). Data and records: CC BY 4.0 ([LICENSE-DATA.md](LICENSE-DATA.md)). Third-party components: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
