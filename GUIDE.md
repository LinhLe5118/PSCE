# Guide to the PSCE pipeline

This guide follows one problem from its source to a score. It also says, for every step, which program runs it,
what goes in and out, what it writes, and whether a public clone can repeat it. Page numbers refer to the article
of 25 November 2026 (see [README.md](README.md)). Names follow the article; the identifiers used by the code are in
the [names table](README.md#names-in-the-article-and-in-the-code).

Every command runs from the repository root, with `python -m`, in the environment of
[README.md, steps 2 and 3](README.md#getting-started).

## 1. The pipeline at a glance

```
MDP source + behavior policy                         (known only to the evaluator)
   |  prepare: generate the MDP, log one pilot and ten training streams with separate seeds
   v
pilot (10 |S||A| transitions)            training streams (up to 200 |S||A| transitions each)
   |                                         |
   |  Blocks 1-4: pilot-only inputs          |  evaluate: train BC, CFQI, IQL on the first b |S||A| transitions
   |  Blocks 5-6: heads and gate             |  of each stream, evaluate exactly, apply the 8-of-10 rule
   v                                         v
sealed forecast (7 probabilities) ----> label E in {x1, ..., x50, >x50}
                       \                   /
                        analyze: IBS, LL, registered contrasts and bounds
```

The forecast is written and hashed before any learner is trained on the test data (p. 16). The pilot is never one
of the training streams that define the label (p. 6).

## 2. Two ways to use the repository

**a. Check and recompute from the stored evidence.** Needs only this repository and the pinned packages. It refits
the heads, regenerates every forecast from the sealed pilot-only inputs, reruns the registered analyses on a copy
and recomputes the tables. No learner is trained. Use [step 9](#step-9-recompute-the-results-from-the-evidence) and
[step 10](#step-10-verify-the-evidence).

**b. Regenerate from scratch.** Needs the raw transitions or a regeneration of them, the external checkouts listed in
[step 3](#step-3-generate-mdps-pilots-and-training-streams), and several days of computation. All three final tests
are already sealed, so their runners refuse to run again in place (see [section 5](#5-guards-of-the-runners)). A
new experiment needs a new protocol in a new dated namespace. A public clone cannot regenerate the 688,320 learner
runs of the final tests by itself.

## 3. The steps

### Step 1. Restore the frozen data-generation runtime

| | |
|---|---|
| Purpose | Rebuild `tmp/oeh_development_2026-09-30/`, the frozen copy of the generator and data-collection code that the runners import (through `archive_imports` in `scripts/analysis/run_unseen_validation.py`) |
| Entry point | `scripts/restore_frozen_runtime.py` |
| Prerequisites | none beyond the repository |
| Command | `python -m scripts.restore_frozen_runtime --check` (check only), `python -m scripts.restore_frozen_runtime` (create missing files) |
| Input | `config/restored_runtime_manifest.json` (source path and SHA-256 of every file) |
| Output and writes | creates only missing files under `tmp/`; checks checksums first and refuses to overwrite a copy whose content differs |

### Step 2. Freeze a protocol

| | |
|---|---|
| Purpose | Fix sources, sample sizes, comparators, scores, decision rule and bootstrap seed before any data of the test exist (p. 16) |
| Entry point | `scripts/analysis/run_oeh_v2_sealed_test_20261014.py` (Test 1), `run_oeh_fifth_panel_20261015.py` (Test 2), `run_oeh_panel6_20261015.py` (Test 3, which also has a `dryrun` phase) |
| Command | `python -m scripts.analysis.run_oeh_v2_sealed_test_20261014 freeze` |
| Output and writes | `artifacts/<namespace>/protocol.json` and `protocol.sha256` |
| Guard | raises `FileExistsError("namespace exists")` if `artifacts/<namespace>` or `datasets/<namespace>` exists. It therefore always refuses for the three final tests in this repository. |

### Step 3. Generate MDPs, pilots and training streams

| | |
|---|---|
| Purpose | Build or export each MDP, log one pilot and ten training streams per MDP and behavior policy, compute the pilot-only inputs and the forecasts, and seal them |
| Entry point | the `prepare` phase of each runner: `python -m scripts.analysis.<runner> prepare --panel <source> [--workers 10]` |
| Prerequisites | step 1; for Colosseum, a checkout at commit `981b344` and a Python 3.9 interpreter (the Test 1 runner hard-codes their locations on the original machine); for SPIBB, the author code at commit `833f32b` in `tmp/external_spibb`; for Test 3, an environment with mdp-playground 1.0.0, labmaze 1.0.6 and gymnasium (`scripts/panel6/export_kernels.py`, `scripts/analysis/panel6_families.py`, location set by `PANEL6_PYTHON`); for Test 2, gymnasium 1.0.0 |
| Input | the frozen `protocol.json` |
| Output and writes | raw transitions in `datasets/<namespace>/<source>/` (local, not committed); in `artifacts/<namespace>/<source>/`: `dataset_seal.json`, `pilot_features.csv`, `query_preoutcome.csv.gz` (pilot-only inputs), `predictions_preoutcome.csv` (all forecasts), `forecast_tuning_preoutcome.json`, `oeh_b_groups/` (Block 2 checkpoints) and `preoutcome_seal.json` (SHA-256 of all of them, with `learner_outcomes_observed: 0`) |
| Guard | raises `FileExistsError("<source> already sealed")` if `preoutcome_seal.json` exists |

How the data are made (article, Section 5, pp. 12 to 15; [docs/final/DATA.md](docs/final/DATA.md)):

- **Generator MDPs** (meta-training, development, Test 1 internal): Garnet, layered and bottleneck families, plus
  deterministic chains as controls in meta-training only. Code: `environments/benchmark_environments.py`, loaded
  through the frozen runtime of step 1.
- **External MDPs**: Colosseum, SPIBB and forest management (Test 1); FrozenLake and the gambler's problem (Test 2);
  MDP Playground and labmaze (Test 3). They are exported to one tabular format (transition probabilities, rewards,
  start distribution, discount factor 0.95). Terminal states restart from the start distribution, Colosseum rewards
  are replaced by their means and forest rewards are divided by their maximum (pre-outcome amendment 1 of Test 1).
- **Screening**: a candidate MDP is kept only if its optimal return exceeds the random return by at least 0.2. The
  screen uses no learner result and no forecast.
- **Behavior policies**: five families with three parameter levels each, assigned in a fixed rotation
  (`environments/behavior_policies.py`). **Exception: SPIBB** keeps the behavior policy of its authors.
  `scripts/analysis/run_spibb_panel_20261014.py` stores it as `pi_b` and wraps it as one policy family
  (`spibb_baseline`). An SPIBB MDP therefore gives 3 cases instead of 15.
- **Collection**: episodes of at most 100 steps. The pilot has `10 |S||A|` transitions; each training stream has its
  own seed and extends to `x200` for checks that do not change the labels.

### Step 4. Train the learners and assign the labels

| | |
|---|---|
| Purpose | Algorithm 1 of the article (p. 5): train each learner on the first `b |S||A|` transitions of each of ten streams, evaluate each policy exactly in the known MDP, apply the 8-of-10 rule |
| Entry point | the `evaluate` phase: `python -m scripts.analysis.<runner> evaluate --panel <source>` |
| Learner code | `code/empirical_requirement.py`: `behavior_cloning_tabular`, `cfqi_tabular`, `iql_tabular`. The runners reach it through `_mdp_jobs` of `scripts/analysis/run_oeh_eighth_cohort_20261014.py` (import at line 558), or of `run_spibb_panel_20261014.py` for SPIBB (line 220). |
| Input | the raw training streams of step 3 and the kernels |
| Output and writes | `outcomes.csv.gz` (one row per MDP, behavior, learner, budget and seed, with the normalized return and success), `labels.csv` (success counts at `x1` to `x200`, `event` = label, `event_extended` = label on the grid extended to `x200`), `outcome_run.json` (the SHA-256 of the pre-outcome seal and of the labels) |
| Guard | refuses if any sealed file has changed (`RuntimeError("sealed file changed: ...")`) or if `outcomes.csv.gz` exists |

The learners used inside Block 2 are a **separate** batched implementation, `code/oeh/tabular.py` (`cfqi`, `iql`,
`behavior_cloning`, registered under the names `cfqi_tabular`, `iql_tabular` and `behavior_cloning_tabular`). Its docstring says that it
reproduces the label learners and that `tests/test_tabular.py` checks this agreement. That test file is not in this
repository, so the agreement was not checked for this release.

### Step 5. Compute the pilot-only inputs (Blocks 1 to 4)

| | |
|---|---|
| Purpose | Turn a pilot into the 108 features of one case (p. 7) |
| Entry point | `scripts/analysis/oeh_pipeline.py`, function `pilot_inputs` |
| Code | Block 1 and Block 4: `pilot_features` in `scripts/analysis/run_oeh_eighth_cohort_20261014.py`, field list `FEATURES_B2` in `scripts/analysis/compare_difficulty.py`; Block 2: `code/oeh/posterior.py`, `code/oeh/predictive.py`, `code/oeh/tabular.py`; Block 3: `code/oeh/horizon.py` |
| Input | a dataset bundle in the project format (pilot streams only; training streams are never read), plus `--kernels` and `--kind colosseum|spibb` for external MDPs |
| Output | one row per MDP, behavior policy and learner (`query.csv.gz`) |

### Step 6. Fit the heads and apply the gate (Blocks 5 and 6)

| | |
|---|---|
| Purpose | Fit the full, finite-only and robust heads on the meta-training cases and combine them with the novelty gate, Eq. (7) of the article (p. 11) |
| Entry point | `oeh_pipeline.fit_heads` (calls `matched_forecast` in `scripts/analysis/oeh_final_forecast.py`) and `oeh_pipeline.final_law` (calls `v2_law` in `scripts/analysis/oeh_v2_forecast.py`) |
| Input | the meta-training panel (`oeh_pipeline.training_panel`, which calls `meta_panel` in `scripts/analysis/develop_cohort8_candidates_20261014.py` and reads the 720 opened MDPs listed in [artifacts/README.md](artifacts/README.md#meta-training-inputs-read-when-the-heads-are-fitted)), the query table, and the frozen settings `lambda_max = 1`, `eps_max = 0.02`, `d0 = 3` in `artifacts/week8/oeh_v2_development_2026-10-14/oeh_v2_spec.json` |
| Output | `p_0` to `p_6` = P(label = `x1`, `x2`, `x5`, `x10`, `x20`, `x50`, `>x50`) and the distance `d` |

Points to know:

- **Heads are not stored as model files.** They are refitted from the meta-training panel whenever forecasts are
  made. The repository stores the forecasts (`predictions_preoutcome.csv`) and the stacking settings
  (`forecast_tuning_preoutcome.json`). The boosted heads depend on the row order of the panel, which
  `training_panel` keeps as sealed (`sort=False`).
- **Test 1 and Tests 2 and 3 use different code paths to the same functions.** The Test 1 runner calls
  `oeh_final_forecast` and `oeh_v2_forecast.v2_law` directly (lines 338, 400 and 431). The Test 2 and Test 3
  runners go through `scripts/analysis/oeh_pipeline.py`. The Test 3 runner also calls `matched_forecast` and
  `v2_law` directly for its extra comparators (lines 364 and 389). The reproduction (step 9) regenerates all three
  tests through `oeh_pipeline` and checks the result against the sealed forecasts.

### Step 7. Forecast a new pilot

```shell
python -m scripts.analysis.oeh_pipeline --query <pilot inputs .csv or .csv.gz> --out <new folder>
python -m scripts.analysis.oeh_pipeline --dataset <bundle> --out <new folder> [--kernels <dir> --kind colosseum|spibb] [--workers 8]
```

The first form starts from an existing pilot-only table, such as a `query_preoutcome.csv.gz` of a final test. The
second computes Blocks 1 to 4 from a dataset bundle. Both fit the heads (step 6), so they take minutes and need
the pinned packages. Outputs are `query.csv.gz` and `oeh_forecast.csv` in `--out`. The program does not check
where `--out` points: always give a new folder outside `artifacts/`. `scripts/examples/forecast_one_pilot.py`
forecasts one pilot of a dataset bundle; its default dataset is local (`datasets/`) and its default output folder
is a path on the original machine, so pass `--dataset` and `--out` explicitly.

### Step 8. Score and run the registered analysis

| | |
|---|---|
| Purpose | Compute IBS and LL per case (Eq. 3, p. 6), average within MDP then across MDPs, and test the registered contrasts with simultaneous one-sided 95% lower bounds (max-t, 10,000 resamples of whole MDPs; p. 16) |
| Entry point | the `analyze` phase of each runner |
| Output and writes | `scored.csv.gz`, `summary.csv`, `result.json` and further tables at the top of `artifacts/<namespace>/` |
| Guard | **none**. `analyze` writes into the frozen namespace and would overwrite the sealed results. Do not run it in place. Step 9 reruns the same analysis on a copy. |

### Step 9. Recompute the results from the evidence

```shell
python -m scripts.reproduce --out reproduce_out [--workers 8] [--steps seals,forecast,registered,tables]
```

| Step | What it does | Output file |
|---|---|---|
| 1. seals | checks that the protocols, pre-outcome seals and labels of the three tests are the committed bytes | `1_seals.json` |
| 2. forecast | refits the heads and regenerates the forecasts of PSCE, the full head, the robust head, the Baseline and PSCE without each block; compares them with the sealed forecasts (tolerance 1e-9) | `2_forecast_check.json`, `2_forecasts.csv.gz` |
| 3. registered | reruns each test's registered analysis on a copy of its files and compares with the committed `result.json`, summaries and scores | `3_registered_check.json` |
| 4. tables | recomputes the printed numbers and compares them cell by cell with `scripts/reproduce/thesis_tables.json` | `4_tables.md`, `4_tables.json` |

The command refuses an output folder inside `artifacts/`. A step whose output already exists is skipped, so an
interrupted run resumes with the same command. It warns when the installed versions differ from the pins.
`thesis_tables.json` was transcribed from an earlier write-up and uses that document's table numbering, not the
article's.

### Step 10. Verify the evidence

| Command | What it checks | Writes |
|---|---|---|
| `python -m pytest tests/test_sealed_integrity.py -p no:cacheprovider` | every `protocol.json` matches its `protocol.sha256`; every resolvable SHA-256 entry in a seal or manifest under `artifacts/` matches the tracked file (needs `git`) | nothing |
| `python -m scripts.analysis.verify_oeh` | hashes listed in `artifacts/provenance/migration.json`, and that every migrated scientific function has exactly its archived syntax tree | nothing |
| `python release/check_release.py <release tree>` | in a release tree, without `git`: every file against its SHA-256 in `RELEASE_MANIFEST.json`; every `protocol.sha256`; every resolvable seal and manifest entry under `artifacts/` (resolving only files under `artifacts/` and `datasets/`, as the integrity test does); links, dashes, local paths and e-mail addresses in the new and edited documents; every relative link of every released Markdown file, where a missing target must be a declared exception (`link_exceptions` in `release/release_rules.json`); every source of `runtime_files` in `config/restored_runtime_manifest.json` with its SHA-256 | nothing |
| `python release/audit_paper_tables.py` | every value of Tables 2 to 7 of the article and the counts of pp. 3, 14 and 15 against the committed evidence | `release/PAPER_TABLES_AUDIT.md` |
| `python -m scripts.testing.run_full_tests` | the full test suite, with the 82% branch-coverage threshold of [CONTRIBUTING.md](CONTRIBUTING.md) | coverage data; what each test computes was not reviewed for this release, and the suite was not run |

## 4. Worked example: from protocol to score

The article follows one Test 1 case (Fig. 1 and Fig. 4, pp. 6 and 13). The article notes that this example was
chosen after the labels were known and is illustrative, not a test result (p. 14). The steps below use only
committed files, under `artifacts/oeh_v2_sealed_test_2026-10-14/`.

1. **Protocol.** `protocol.json`, SHA-256 `17019f87...` (equal to `protocol.sha256`), frozen 2026-10-14 16:26 UTC.
2. **Case.** MDP `v2t_bottleneck_004`, behavior policy `shifted_dynamics`, source `internal`. In
   `internal/query_preoutcome.csv.gz`, `log_pilot_transitions` = 6.6846 (800 transitions) and
   `log_state_action_count` = 4.3820 (`|S||A|` = 80, that is `|S|` = 20 and `|A|` = 4).
3. **Sealed forecast.** In `internal/predictions_preoutcome.csv`, PSCE is the method `v2` (the full head is
   `oeh_final`, the Baseline `b2_matched`). PSCE gave 0.633 to CFQI's observed label `>x50` and 0.363 to IQL's
   observed label `x2`. For BC it put 0.660 on `>x50`, while the observed label `x5` received 0.113. This is the
   failure for BC that the article describes (p. 20).
4. **Seal.** `internal/preoutcome_seal.json` (sealed 2026-10-14 18:49 UTC, `learner_outcomes_observed: 0`) records
   the SHA-256 of `predictions_preoutcome.csv` (`fbc5e7d1...`) and `query_preoutcome.csv.gz` (`57984716...`), and
   the protocol hash above.
5. **Outcomes and label.** `internal/outcome_run.json` (201,600 jobs, completed 19:08 UTC) records the SHA-256 of the
   pre-outcome seal (`d4279d28...`) and of `internal/labels.csv` (`d0b96d88...`). In `labels.csv`, CFQI has
   7, 8, 8, 10, 7, 7 successful runs of 10 at `x1` to `x50`, so its label is `>x50` (`event` = 6); BC has `event` = 2
   (`x5`) and IQL `event` = 1 (`x2`).
6. **Score.** `scored.csv.gz` has, for `v2` on this case, IBS 0.3636 and LL 2.1809 (BC), 0.0379 and 0.4565 (CFQI),
   0.0699 and 1.0120 (IQL). Recomputing Eq. (3) from the sealed probabilities and the labels gives the same values.

Each hash above was recomputed from the committed files for this release. The score in step 6 was recomputed with a
few lines of pandas and no pipeline code.

## 5. Guards of the runners

| Runner | Phase | Refuses when |
|---|---|---|
| all three final-test runners | `freeze` | `artifacts/<namespace>` or `datasets/<namespace>` exists |
| all three | `prepare` | `<source>/preoutcome_seal.json` exists |
| all three | `evaluate` | a sealed file changed, or `<source>/outcomes.csv.gz` exists; Test 3 also when the protocol changed after the seal |
| all three | `analyze` | **never**: it overwrites the results of the namespace |
| `run_spibb_panel_20261014.py` (development panel) | `freeze`, `prepare` | the namespace exists; the panel is already sealed |
| `scripts.reproduce` | all | the output folder is inside `artifacts/` |

## 6. Historical method names in the artifacts

The `method` column of `predictions_preoutcome.csv` and `scored.csv.gz` uses development identifiers:

| Test 1 | Tests 2 and 3 | Meaning |
|---|---|---|
| `v2` | `oeh` | PSCE |
| `oeh_final` | `oeh_full_head` | full head |
| `legacy` | `robust` | robust head |
| `b2_matched` | `b2_matched` | Baseline |
| `b2_plus_lce`, `b2_plus_cb`, `lce_raw`, `cb_only`, `xgboost_cf_18` | same names | Baseline + LCE, Baseline + CB, LCE, CB, XGBoost-CF/18 |
| `oeh_without_*`, `v2_no_direct_oehb` | | forecasts without one block (ablation inputs) |

Some sealed tables also use older labels: `artifacts/oeh_v2_sealed_test_2026-10-14/table_v2.tex` prints the full
head under the row name "OEH". Sealed files are not edited to change such labels.

## 7. Where the numbers of the article come from

| Article | File | Check made for this release |
|---|---|---|
| Table 2 (p. 8), features per block; 46 features of the robust head (p. 11) | `artifacts/week8/m1_matched_ablation_2026-10-13/feature_lineage.csv` | all values agree |
| Table 3 (p. 17), registered contrasts and lower bounds | `result.json` of each test folder; rendered in [docs/final/FINAL_TESTS.md](docs/final/FINAL_TESTS.md) | all values agree with `result.json` |
| Table 4 (p. 18), Test 1 by source | `artifacts/oeh_v2_sealed_test_2026-10-14/summary.csv`; TabPFN row from `artifacts/week8/baseline_tabpfn_t3_2026-10-15/scores_by_panel.csv` | all values agree, the full-head row (method `oeh_final`) included |
| Table 5 (p. 18), Test 2 | `artifacts/oeh_fifth_panel_2026-10-15/summary.csv` | all values agree (full head: `oeh_full_head`) |
| Table 6 (p. 18), Test 3 | `artifacts/oeh_panel6_2026-10-15/summary.csv`; TabPFN rows from `tabpfn_descriptive.csv` | all values agree |
| Table 7 (p. 20), decisions with the pilot counted (post hoc) | the scored files of the three tests, with the decision rules of pp. 19 and 20; also `scripts/reproduce/tables.py` | recomputed from `scored.csv.gz`: all values agree |
| Figs. 6 to 9, ablation, calibration and learner-level numbers (post hoc) | `scripts/reproduce/tables.py`; first produced by `scripts/analysis/posthoc_20261028/` and `posthoc_20261101/` | not checked number by number |
| 660 MDPs, 8,604 cases | case counts in [docs/final/FINAL_TESTS.md](docs/final/FINAL_TESTS.md) (4,644 + 1,080 + 2,880) | checked |
| 688,320 learner runs | rows of the eight `outcomes.csv.gz` files of the final tests | counted: 688,320 |
| 2,088 tabular MDPs in the benchmark (p. 3) | the `labels.csv` of 21 labelled sets: 720 meta-training, 708 development and 660 final-test MDPs | the sum agrees; the generator sets share no (family, seed) and, where recorded, no kernel fingerprint; not checked beyond identifiers: E1, the first validation set of 60, and the Colosseum and SPIBB sets among themselves |

The checks of this table were made by `python release/audit_paper_tables.py`, which reads the committed files with
pandas, fits nothing, and writes [release/PAPER_TABLES_AUDIT.md](release/PAPER_TABLES_AUDIT.md) with every printed
value, the value found and its file. The reproduction of step 9 was not run for this release.

## 8. What a public clone can and cannot do

| Task | Possible from a clone? |
|---|---|
| verify every seal and hash | yes (step 10) |
| refit the heads and regenerate every sealed forecast | yes, with the pinned packages (step 9) |
| rerun the registered analyses and the tables | yes, on a copy (step 9) |
| forecast a new pilot | yes (step 7) |
| regenerate generator MDPs and their pilots | needs the frozen runtime of step 1 and a new namespace |
| regenerate the external MDPs | needs the external checkouts and environments listed in step 3 |
| retrain the learners and remeasure the labels | needs the raw training streams (not committed; available from the corresponding author on request, according to the article) or their regeneration, and several days of computation |
