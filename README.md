# PSCE: forecasting how much data an offline RL learner needs

An offline RL algorithm (the *learner*) is trained on a fixed log of transitions, and whether the log was large enough
is usually known only after training. PSCE (pre-training sample complexity estimator) forecasts this from a small first
log, the *pilot*, before any policy is trained on more data. This repository holds the code, the data-generation code,
the sealed evidence of three final tests and commands that rerun every step.

| | |
|---|---|
| **Problem** | a tabular, stochastic MDP (at most 256 state-action pairs) and the behavior policy that logs it |
| **Learners** | tabular behavior cloning (BC), conservative fitted Q-iteration (CFQI), implicit Q-learning (IQL) |
| **Input** | the pilot (`10 |S||A|` logged transitions), the learner, and `|S|`, `|A|`, the start distribution and the discount factor 0.95. Never the transition model, the unlogged rewards or the behavior policy. |
| **Output** | seven probabilities: the first sufficient budget is `x1, x2, x5, x10, x20, x50` or none of them (`>x50`), where `xb` means `b |S||A|` transitions |
| **Label** | the first budget from which at least 8 of 10 independent training runs reach a normalized return of 0.95 and keep it at every larger budget; `>x50` if none (right-censored) |
| **Scores** | integrated Brier score over the six budgets (IBS) and seven-class log loss (LL), averaged within each MDP, then across MDPs |

## The method

| Block | Input | Output | Code |
|---|---|---|---|
| 1. Generic statistics | pilot | 18 statistics of size, coverage, returns and transition randomness | `pilot_features` in `scripts/analysis/run_oeh_eighth_cohort_20261014.py` |
| 2. Sampled-MDP training | pilot, learner | class probabilities of the learner when it is trained in 64 MDPs drawn from a posterior fitted to the pilot | `code/oeh/posterior.py`, `code/oeh/predictive.py` |
| 3. Lookahead budget | posterior mean model of the pilot | `h_H`: logged transitions needed to rank actions well enough (log scale), and risk profiles | `code/oeh/horizon.py` |
| 4. Pilot learning curve | pilot prefixes `x2, x5, x10`, learner | cross-fitted learning curve of the learner and an action-identification risk | `pilot_features` (as Block 1) |
| 5. Forecasting heads | the 108 inputs of Blocks 1-4 | full head (108 inputs), finite-only head, robust head (46 inputs: Blocks 1, 4) | `scripts/analysis/oeh_final_forecast.py` |
| 6. Novelty gate | the heads, distance `d` of the pilot to the meta-training pilots | final forecast: the robust head gets more weight as `d` grows | `scripts/analysis/oeh_v2_forecast.py` |

The **Baseline** is the same head fitted on the 18 statistics of Block 1 only. The heads are fitted on 720 opened MDPs
(meta-training). The single entry point is `scripts/analysis/oeh_pipeline.py`; the frozen settings are in
`artifacts/week8/oeh_v2_development_2026-10-14/oeh_v2_spec.json`. The code and the records call the method OEH (`v2`
in Test 1); [GUIDE.md](GUIDE.md#names-in-the-code) maps every name.

## Quick start

Python 3.12, from the repository root:

```shell
python -m venv .venv
.venv\Scripts\activate                     # Linux or macOS: source .venv/bin/activate
python -m pip install -r requirements-difficulty.txt -r requirements-test.txt
python -m scripts.restore_frozen_runtime   # rebuilds the frozen data generator under tmp/, unpacks the checkpoints
```

**Result tables.** Checks every seal, refits the heads on the meta-training MDPs, regenerates every sealed forecast of
the three tests from their pilot-only inputs, reruns the registered analyses and rebuilds the result tables; every
number is compared with the committed record (about 2 min with 8 workers):

```shell
python -m scripts.reproduce --out reproduce_out
```

**Data.** Regenerates one source of a final test with the code that produced it: the MDPs and the logged data, Blocks
1-6 and the forecasts, and the labels of two MDPs, each compared with the seals (1 to 4 hours per source):

```shell
python -m pip install -r requirements-data.txt
python -m scripts.reproduce.data internal --out regenerate_out --steps data,prepare,labels
```

The sources are `internal`, `forest`, `spibb2`, `colosseum2029` (Test 1), `frozenlake`, `gambler` (Test 2), `mdpp` and
`labmaze` (Test 3); four of them need external code ([GUIDE.md, Part 1](GUIDE.md#part-1-generate-the-data)).

| Also | Command | Time |
|---|---|---|
| Every step on one MDP of Test 1, printed block by block and compared with the record | `python -m scripts.examples.walkthrough all --out demo` | about 3 min |
| Check that the evidence is unchanged | `python -m pytest tests/test_sealed_integrity.py` | seconds |

[GUIDE.md](GUIDE.md) explains each step: how the data are generated, what each block takes and returns, and how the
results are evaluated. The pins (numpy 2.5.1, pandas 2.3.3, scipy 1.18.0, scikit-learn 1.9.1, xgboost 3.3.0) matter:
other versions of XGBoost or scikit-learn give different heads.

## Results

Each test was registered before its data existed; its forecasts were sealed before any learner was trained on it.

| Test | New MDPs | Registered comparison | Verdict |
|---|---|---|---|
| Test 1 | 168 generator, 72 Colosseum, 108 SPIBB, 48 forest management | (1) robust head, external MDPs; (2) full head; (3) six comparators | passed all three steps |
| Test 2 | 36 FrozenLake, 36 gambler's problem | robust head | **not passed** |
| Test 3 | 96 MDP Playground, 96 labmaze | F1: Baseline + prefix/FQE; F2: Baseline | F1 and F2 passed |

Every contrast and bound is in [docs/final/FINAL_TESTS.md](docs/final/FINAL_TESTS.md), generated from the `result.json`
of each test. Limits: Test 2 shows that the advantage over the robust head depends on the source; all MDPs are small
and tabular; the ablation, calibration and learner-level analyses are post hoc.

## Repository layout

| Path | Content |
|---|---|
| `scripts/analysis/` | the pipeline, the three final-test runners (`run_oeh_v2_sealed_test_20261014.py`, `run_oeh_fifth_panel_20261015.py`, `run_oeh_panel6_20261015.py`) and the comparators |
| `code/` | posterior, simulation, lookahead budget (`code/oeh/`); learners and exact evaluation (`code/empirical_requirement.py`) |
| `environments/`, `scripts/data/` | MDP generators, behavior policies, data collection; external exporters in `benchmarks/` and `scripts/panel6/` |
| `artifacts/` | sealed evidence, one dated folder per experiment ([index](artifacts/README.md)) |
| `scripts/examples/`, `scripts/reproduce/` | the walkthrough and the reproduction |
| `docs/final/` | method, data and final tests in detail |

Raw transitions are not committed (`datasets/` is local); the runners regenerate them. This tree keeps the final
method and its evidence. The development history (earlier candidates, earlier sealed tests including the failed
ones, working notes) is in the authors' development archive (available on request); [docs/final/HISTORY.md](docs/final/HISTORY.md)
summarizes it. Development code that no step, check or test of this tree imports is not included; its records stay
in `config/restored_runtime_manifest.json` (`unpublished_runtime_files`). A few remaining modules belong to earlier
studies: the frozen data-generation runtime or a meta-training cohort needs their exact bytes. The per-pilot
checkpoints (one JSON file per pilot, 7,470 files) are committed as one `.zip` per folder
([scripts/packed_artifacts.py](scripts/packed_artifacts.py)); `python -m scripts.restore_frozen_runtime` unpacks
them to their sealed paths, and the integrity tests check the archive members against the seals.

## Redacted names

Before publication, personal names, the name of the private development repository and the mentions of the authors'
own reports were replaced by `[author]`, `[supervisor]`, `[repository]` and `[document]` in 11 files whose SHA-256
is recorded in a seal, a protocol hash, a manifest or the frozen-runtime manifest. The records are unchanged.
[REDACTIONS.json](REDACTIONS.json) lists each file with its recorded and published SHA-256 and every replaced span;
`scripts/redactions.py` lets the integrity checks accept exactly these published bytes. The original bytes are kept
by the authors.

## Licence

Code: MIT ([LICENSE](LICENSE)). Data and experiment records: CC BY 4.0 ([LICENSE-DATA.md](LICENSE-DATA.md)).
Third-party benchmarks, libraries and models: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
