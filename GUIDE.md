# Guide: data, blocks and evaluation

This guide has three parts: how the data are generated, what each block of PSCE takes and returns, and how the
forecasts are evaluated. Each step names its command, its input, its output and what the output means.

Every command runs from the repository root, in the environment of the [README](README.md#quick-start). The
`walkthrough` commands replay one MDP of Test 1 (`v2t_bottleneck_004`: a bottleneck MDP with 20 states, 4 actions and
5 behavior policies, so 15 cases) with the code that produced Test 1. Each step writes into `--out`, prints its input
and output, and ends with a `check:` line that compares its result with the committed record of Test 1. The times
below were measured on an idle laptop with 5 worker processes; the whole replay takes about 3 minutes.

```
MDP + behavior policy                                       (known only to the evaluator)
   |  Part 1: generate the MDP, log one pilot and ten training streams with separate seeds
   v
pilot (10 |S||A| transitions)                 training streams (up to 200 |S||A| transitions each)
   |  Part 2: Blocks 1-4 -> 108 inputs           |  Part 3: train BC, CFQI, IQL on the first b |S||A| transitions,
   |          Blocks 5-6 -> forecast             |  evaluate exactly, apply the 8-of-10 rule
   v                                             v
forecast (7 probabilities, sealed first)  ---->  label in {x1, x2, x5, x10, x20, x50, >x50}
                          \                     /
                           Part 3: IBS, LL, registered comparisons
```

## Part 1. Generate the data

**What is generated.** For each MDP and behavior policy: one pilot of `10|S||A|` transitions (its first `2|S||A|` and
`5|S||A|` transitions are the prefixes `x2` and `x5`) and ten training streams of up to `200|S||A|` transitions, all
with separate seeds and episodes of at most 100 steps. The first `b|S||A|` transitions of a training stream are the
sample at budget `xb`. The pilot never enters a training sample.

| Source | Used in | Code |
|---|---|---|
| Generator: Garnet, layered, bottleneck MDPs; deterministic chains (meta-training only) | meta-training, development, Test 1 | `environments/benchmark_environments.py` |
| Colosseum (rewards replaced by their means), SPIBB (with its authors' behavior policy), forest management (rewards divided by their maximum) | Test 1 | `benchmarks/colosseum/driver/`, `scripts/analysis/run_spibb_panel_20261014.py` |
| Gymnasium FrozenLake, gambler's problem | Test 2 | `scripts/analysis/run_oeh_fifth_panel_20261015.py` |
| MDP Playground, labmaze | Test 3 | `scripts/panel6/export_kernels.py`, `scripts/analysis/panel6_families.py` |

All MDPs have rewards in [0, 1], discount factor 0.95 and at most 256 state-action pairs; terminal states restart from
the start distribution. A candidate MDP is kept only if its optimal return exceeds the random return by at least 0.2
(no learner result or forecast is used). Behavior policies: five families with three parameter levels each
(`environments/behavior_policies.py`); SPIBB keeps its authors' policy, so an SPIBB MDP gives 3 cases instead of 15.
Details: [docs/final/DATA.md](docs/final/DATA.md).

**Generate one MDP.**

```shell
python -m scripts.examples.walkthrough data --out demo        # 9 s; --mdp picks another of the 168 internal MDPs
```

| | |
|---|---|
| Input | the entry of the MDP in `artifacts/oeh_v2_sealed_test_2026-10-14/protocol.json` (family, seed) and the frozen generator restored under `tmp/` |
| Output | `demo/bundle/manifest.json` (the MDP and every logged stream with its seed, size and SHA-256), `data_only_index.json`, and one `buffer-*.npz` per stream |
| Buffer columns | `state`, `action`, `reward`, `next_state`, `done`, `terminal`, `truncated`, `trajectory_id`, `timestep`; open with `numpy.load` |
| Check | the 50 training buffers are byte-identical to those whose SHA-256 is recorded in `internal/outcomes.csv.gz` of Test 1 |

**Generate a whole source of a final test.** Each final-test runner has four phases: `freeze` (write and hash the
protocol), `prepare` (generate the data, compute the pilot-only inputs and the forecasts, seal them), `evaluate` (train
the learners, write the labels) and `analyze` (registered analysis). A runner refuses to write into a namespace that
exists, so it never overwrites a final test. `scripts.reproduce.data` imports the runner unchanged, points its output
folders at `--out` and compares each result with the seals:

```shell
python -m pip install -r requirements-data.txt      # adds pymdptoolbox (forest MDPs)
python -m scripts.reproduce.data internal --out regenerate_out --steps data,prepare,labels --workers 8
```

| Step | What runs | Compared with |
|---|---|---|
| `data` | the runner's data generation: MDP kernels, pilots, training streams | `dataset_seal.json`: SHA-256 of every kernel; `data_only_index.json` and `manifest.json`, which list the SHA-256 of every buffer |
| `prepare` | the runner's `prepare`: Blocks 1-6 and the registered comparators | `preoutcome_seal.json`: every pilot-only input, the forecasts, the digest of the Block 2 checkpoints |
| `labels` | the runner's learner jobs on the first `--label-mdps` MDPs (default 2; `0` runs all, days of CPU) | the rows of `outcomes.csv.gz` and `labels.csv` of those MDPs |

Sources: `internal`, `forest`, `spibb2`, `colosseum2029` (Test 1), `frozenlake`, `gambler` (Test 2), `mdpp`, `labmaze`
(Test 3). On a 20-thread laptop running all eight sources at once with 3 workers each, `data` took 5 to 35 minutes
per source, `prepare` 1 to 4 hours (most of it Block 2) and `labels` 1 to 3 minutes for two MDPs. Four sources need
external code:

| Source | Needs | Setup |
|---|---|---|
| `forest` | pymdptoolbox 4.0b3 | `pip install -r requirements-data.txt` |
| `spibb2` | the SPIBB code at commit `833f32b` | `git clone https://github.com/RomainLaroche/SPIBB tmp/external_spibb`, then `git -C tmp/external_spibb checkout 833f32b` |
| `colosseum2029` | Colosseum at commit `981b344`, Python 3.9 | in a Python 3.9 environment: `pip install -r requirements-colosseum.txt`, then `pip install --no-deps -e <Colosseum checkout>`; pass `--colosseum-python` and `--colosseum-src` |
| `mdpp`, `labmaze` | mdp-playground 1.0.0, labmaze 1.0.6 | in a second Python 3.12 environment: `pip install -r requirements-mdpp-labmaze.txt`; pass `--panel6-python` |

The requirement files hold the exact packages of the environments that produced the sealed data. Two choices of the
original runs read files that are not published, so they are taken from the record: the Colosseum kernels are
rebuilt from their recorded sampler draws (`colosseum_candidates.json`), and a Test 3 candidate whose kernel equals
one of an earlier panel is skipped as `selection.csv` records. Everything else is recomputed. Files written on Linux
or macOS differ from the sealed ones (written on Windows) only in their line endings; the command reports them as
the same content.

## Part 2. The blocks, one step each

Run the steps in this order after the data step. Blocks 1 to 4 read only the pilot; Blocks 5 and 6 turn their 108
inputs into the forecast.

| Step | Command | Input | Output | Time |
|---|---|---|---|---|
| Block 1 | `python -m scripts.examples.walkthrough block1 --out demo` | the pilot | `demo/pilot_features.csv` | 9 s |
| Block 2 | `python -m scripts.examples.walkthrough block2 --out demo` | the pilot, the learner | `demo/oeh_b_groups/*.json` | 19 s |
| Block 3 | `python -m scripts.examples.walkthrough block3 --out demo` | the pilot | `demo/horizon.csv` | 15 s |
| Block 4 | `python -m scripts.examples.walkthrough block4 --out demo` | the pilot prefixes, the learner | `demo/pilot_features.csv` | 3 s |
| Block 5 | `python -m scripts.examples.walkthrough heads --out demo` | 108 inputs per case, meta-training panel | `demo/query.csv.gz`, `demo/heads.csv` | 91 s |
| Block 6 | `python -m scripts.examples.walkthrough gate --out demo` | the heads, the distance `d` | `demo/forecast.csv` | 6 s |

**Block 1: generic statistics.** Eighteen numbers that describe the pilot without any learner: size and coverage
(log pilot size, log `|S||A|`, share of states and of state-action pairs seen, visitation entropy, smallest positive
count), returns (mean, spread and IQR of trajectory returns, share of trajectories that end), transition randomness
(six next-state entropy and low-count measures) and two trajectory-bootstrap spreads. The step prints each value with
its meaning. Code: `pilot_features` in `scripts/analysis/run_oeh_eighth_cohort_20261014.py`, field list `FEATURES_B2` in
`scripts/analysis/compare_difficulty.py`.

**Block 2: sampled-MDP training.** A posterior is fitted to the pilot: a Dirichlet distribution for each
`P(.|s,a)` around the uniform distribution, a mixture for the behavior policy, and for each reward the shortest form
that fits every observed reward (unobserved rewards are zero). The block draws MDPs from it, keeps 64 whose optimal
return exceeds the random return by 0.2, and in each one repeats the labeling experiment with the actual learner: ten
simulated training streams, six budgets, exact evaluation, the 8-of-10 rule. Output per pilot and learner: the class of
every draw and the class probabilities `(n_c + 1/2) / (64 + 7/2)`. They are inputs of the heads (`oehb_*`: class
distribution, success rate and mean normalized return at each budget), not a forecast. Code: `code/oeh/posterior.py`,
`code/oeh/predictive.py`, `code/oeh/tabular.py`; seeds come from SHA-256 of `namespace|MDP|behavior`, and the
walkthrough uses the namespace of Test 1, so it draws the same MDPs.

**Block 3: lookahead budget.** In the posterior mean model, for each lookahead depth `k = 1..100`, the block finds the
fewest logged transitions `N_k` at which the expected return lost through wrongly ranked actions fits within the margin
above the target. `h_H = min_k log_|A| N_k` over the depths whose greedy policy reaches the target. Output columns:
`data_oeh_h` (`h_H`), `data_oeh_h_depth`, `data_oeh_h_requirement` (`N_k`), `data_oeh_h_status` (`identified`, or a
reason such as `degenerate_range` when the pilot model gives every policy the same value), and risk profiles by budget
(`data_risk_x*`, `data_miss_x*`). The heads use them as `oehh_*`. The block adapts the effective horizon of Laidlaw et
al. to logged data; unlike it, `h_H` counts logged transitions, not lookahead steps. Code: `code/oeh/horizon.py`.

**Block 4: pilot learning curve.** No fitted model: the learner is trained on four fifths of each prefix (`x2`, `x5`,
`x10`) and scored on the held-out fifth; the shortfall and its rate of decrease summarize the learner's own curve
(`lcoeh4_*`, 6 columns). An action-identification risk from the empirical Bernstein inequality adds 4 columns
(`oeh3_*`). Each case also receives the 6 curve columns of each of the three learners (18 columns, added when the
inputs are joined), so Block 4 gives 28 inputs. The step prints each value with its meaning. Code: `code/lcoeh_v4.py`,
`code/oeh_risk_v3.py`, computed inside `pilot_features`.

**Block 5: forecasting heads.** The step joins Blocks 1 to 4 into one row of 108 inputs per case (`query.csv.gz`) and
checks the row against the sealed inputs of Test 1. A head averages three XGBoost models: an accelerated failure time
model on interval-censored budgets, six binary models for "label at most `xb`" made monotone, and a seven-class
model, with non-negative weights fitted by out-of-fold log loss (five folds that keep the cases of an MDP together).
Each head is fitted per learner on the 720 meta-training MDPs (`oeh_pipeline.training_panel`; the heads are refitted,
not stored). The step fits four heads: the full head (108 inputs), the finite-only head (the same inputs, cases with a
finite label), the robust head (46 inputs: Blocks 1 and 4) and the Baseline (18 inputs: Block 1). Code:
`scripts/analysis/oeh_final_forecast.py` through `oeh_pipeline.fit_heads`.

**Block 6: novelty gate.** `d` is the mean distance of the pilot's standardized Block 1 statistics to its ten nearest
meta-training cases. With `lambda(d) = lambda_max * min(1, d/d0)` and `eps(d) = eps_max * min(1, d/d0)`:

```
p_PSCE = (1 - eps(d)) * [ (1 - p6) * ((1 - lambda(d)) * q_finite + lambda(d) * q_robust),  p6 ] + eps(d) * prior_learner
```

`p6` is the full head's probability that no budget is enough; the finite part comes from the finite-only head near the
meta-training data and from the robust head far from it; a little of the learner's class frequencies is mixed in. The
frozen values `lambda_max = 1`, `eps_max = 0.02`, `d0 = 3` are in `oeh_v2_spec.json`. Code:
`scripts/analysis/oeh_v2_forecast.py` through `oeh_pipeline.final_law`.

**Combinations of blocks.** Every forecast below is in the `predictions_preoutcome.csv` of each test, under the method
name shown.

| Forecast | Blocks | Method in Test 1 / Tests 2, 3 | Produced by |
|---|---|---|---|
| Baseline | 1, 5 | `b2_matched` | `heads` step |
| robust head | 1, 4, 5 | `legacy` / `robust` | `heads` step |
| full head | 1-4, 5 | `oeh_final` / `oeh_full_head` | `heads` step |
| PSCE | 1-6 | `v2` / `oeh` | `gate` step |
| PSCE without Block 2, 3 or 4 | ablation | `oeh_without_*` | step 2 of `scripts.reproduce` (`2_forecasts.csv.gz`) |
| other comparators | | `b2_plus_lce`, `b2_plus_cb`, `lce_raw`, `cb_only`, `xgboost_cf_18`, `b2_plus_prefix_fqe` | sealed with the test; code in `scripts/analysis/` |

**Forecast a new pilot.**

```shell
python -m scripts.analysis.oeh_pipeline --dataset <bundle> --out <new folder> [--kernels <dir> --kind colosseum|spibb] [--workers 8]
python -m scripts.analysis.oeh_pipeline --query <pilot inputs .csv or .csv.gz> --out <new folder>
```

The first form computes Blocks 1 to 4 from a dataset bundle (pilot streams only) and then the forecast; the second
starts from an existing input table. Outputs: `query.csv.gz` and `oeh_forecast.csv` (`p_0` to `p_6` for `x1` to
`>x50`, and `distance`). Always give a new folder outside `artifacts/`.

## Part 3. Evaluate the results

**Labels.**

```shell
python -m scripts.examples.walkthrough label --out demo       # 14 s, 1,200 training runs
```

| | |
|---|---|
| Input | the ten training streams of each behavior policy at the budgets `x1` to `x200` (never the pilot) |
| Learners | `behavior_cloning_tabular`, `cfqi_tabular`, `iql_tabular` in `code/empirical_requirement.py`; each policy is evaluated exactly in the known MDP |
| Output | `demo/outcomes.csv.gz` (normalized return and success of every run) and `demo/labels.csv` (successes at each budget and the label `event`, 0 = `x1` ... 6 = `>x50`) |
| Rule | a run succeeds when its normalized return `(J - J_random) / (J* - J_random)` is at least 0.95; the label is the first budget from which at least 8 of 10 runs succeed at that budget and at every larger one |
| Check | every normalized return and every label equals the committed `outcomes.csv.gz` and `labels.csv` of Test 1 |

For a whole test, `python -m scripts.analysis.<runner> evaluate --panel <source>` does the same; it refuses when a
sealed file has changed or when outcomes exist. Block 2 uses a separate batched copy of the learners
(`code/oeh/tabular.py`).

**Scores of each case.**

```shell
python -m scripts.examples.walkthrough score --out demo       # 3 s
```

IBS is the mean over the six budgets `b` of `(P(label <= b) - 1[label <= b])^2`; LL is `-log` of the probability given
to the observed class, floored at 1e-12. Output: `demo/scores.csv`, checked against the committed `scored.csv.gz`. The
step also prints the mean scores of PSCE, the full head, the robust head and the Baseline on this MDP. One MDP decides
nothing; the registered comparisons use every MDP of a test.

**Registered analysis of a test.** The `analyze` phase of each runner averages the scores within each MDP, then across
MDPs, forms each registered contrast (comparator score minus PSCE score, so positive favors PSCE) and computes
simultaneous one-sided 95% lower bounds (max-t, 10,000 resamples of whole MDPs). A family passes only if every lower
bound is above zero. Outputs: `scored.csv.gz`, `summary.csv`, `result.json` at the top of the test folder; the results
are listed in [docs/final/FINAL_TESTS.md](docs/final/FINAL_TESTS.md). `analyze` has no guard and would overwrite the
sealed results: do not run it in place. The reproduction below reruns it on a copy.

**Recompute all results.**

```shell
python -m scripts.reproduce --out reproduce_out [--workers 8] [--steps seals,forecast,registered,tables]
```

| Step | What it does | Output |
|---|---|---|
| 1. seals | checks that the protocols, seals and labels of the three tests are the committed bytes | `1_seals.json` |
| 2. forecast | refits the heads and regenerates the forecasts of PSCE, the full head, the robust head, the Baseline and PSCE without each block; compares them with the sealed forecasts | `2_forecast_check.json`, `2_forecasts.csv.gz` |
| 3. registered | reruns each test's registered analysis on a copy and compares with the committed `result.json`, summaries and scores | `3_registered_check.json` |
| 4. tables | recomputes the result tables (by source, decision regret, ablation, learner level, calibration) and compares every cell with `scripts/reproduce/reference_tables.json` | `4_tables.md`, `4_tables.json` |

The command refuses an output folder inside `artifacts/`, skips a step whose output exists (so it resumes), and warns
when the installed versions differ from the pins.

Runs on 04/12/2026 (Windows 11, Python 3.12.7, the pins, 8 workers) took 113 s on an idle machine and 285 s while
other jobs ran. The regenerated forecasts were within
5.4e-15 of the sealed ones and the registered outputs within 3.7e-14. Of 612 reference numbers, 610 matched; the two
others are lower bounds of post hoc intervals whose original run is not on record, and the reference file documents
them. A run recorded on 28/11/2026 on another machine (Python 3.12.10) stopped in step 2 at a difference of 8.7e-8,
above the tolerance of 1e-9; its registered verdicts were unchanged. The cause of that difference is not known.

**Verify the evidence.**

| Command | What it checks |
|---|---|
| `python -m pytest tests/test_sealed_integrity.py` | every `protocol.json` matches its `protocol.sha256`; every resolvable SHA-256 in a seal or manifest under `artifacts/` matches the file |
| `python -m scripts.testing.run_full_tests` | the whole test suite, with no skipped test allowed |

<a id="names-in-the-code"></a>

## Names in the code

The code and the sealed files keep the identifiers used during development; they are recorded by hash and never renamed.

| Name here | Identifiers in code and files |
|---|---|
| PSCE | `v2` (Test 1), `oeh` (Tests 2 and 3); OEH; `oeh_v2_spec.json`, `v2_law` |
| Baseline | `b2_matched`, B2, `FEATURES_B2` (group G1) |
| Block 2, sampled-MDP training | OEH-B, `oehb_*`, `oeh_b_groups` (groups G2, G3, G6) |
| Block 3, lookahead budget | OEH-H, `horizon`, `oehh_*`, `data_oeh_h` (groups G4, G5) |
| Block 4, pilot learning curve | `oeh3_*`, `lcoeh4_*`, legacy diagnostics (groups G7, G8) |
| full head / finite-only head / robust head | `oeh_final`, `oeh_full_head` / `cond_oeh`, `full_finite` / `legacy`, `robust`, `prior_oeh_matched` |
| Test 1 / Test 2 / Test 3 | `oeh_v2_sealed_test_2026-10-14` / `oeh_fifth_panel_2026-10-15` / `oeh_panel6_2026-10-15` |
| label | `event` |

The meaning of each of the 108 inputs is in `artifacts/week8/m1_matched_ablation_2026-10-13/feature_lineage.csv`.

## What a clone can and cannot do

| Task | From a clone |
|---|---|
| replay one MDP of Test 1, from data to score | yes (`walkthrough`) |
| verify every seal, refit the heads, regenerate every sealed forecast, rerun the registered analyses | yes (`scripts.reproduce`) |
| forecast a new pilot | yes (`oeh_pipeline`) |
| regenerate the data, the pilot-only inputs and the forecasts of any source of the three tests | yes (`scripts.reproduce.data`); four sources need the external code listed in Part 1 |
| regenerate the labels | yes, per MDP (`scripts.reproduce.data --steps labels`); all MDPs of a source take days of CPU, as `outcome_run.json` of each source records |
| run a new experiment | with a new protocol in a new namespace (`freeze`, `prepare`, `evaluate`, `analyze` of a runner) |
