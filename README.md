# PSCE: estimating sample complexity in offline RL before policy training

This repository accompanies the article

> **Quantifying Data Efficiency in Offline RL: Estimating Sample Complexity Prior to Policy Training**
> Thi Hai Linh Le, Trong Hung Do, Quoc Viet Nguyen, Quoc Viet Tran, Duy Hung Phan.
> FPT University, Hoa Lac Campus, Hanoi, Vietnam.

It holds the code of the method, the code that generated the data and measured the labels, the sealed evidence of
the three final tests and a command that recomputes the reported results from that evidence. Everything here
follows the manuscript of 25 November 2026 (28 pages). That PDF is not stored in this repository; `paper/` holds an
earlier draft with another title (see [Manuscripts](#manuscripts)).

## What PSCE answers

An offline RL algorithm (the *learner*) is trained on a fixed log of transitions, and whether the log was large
enough is usually known only after training. The article measures the data efficiency of a learner on a problem by
its **empirical sample complexity**: the fewest logged transitions from which it reliably reaches near-optimal
performance. **PSCE** (pre-training sample complexity estimator) forecasts that quantity from a small first log,
the *pilot*, before any policy is trained on more data.

| | |
|---|---|
| **Problem** | a tabular, stochastic MDP with at most 256 state-action pairs, together with the behavior policy that logs it |
| **Learners** | tabular behavior cloning (BC), conservative fitted Q-iteration (CFQI) and implicit Q-learning (IQL), written for this project |
| **Input** | the pilot (`10 |S||A|` logged transitions), the learner, and the public facts `|S|`, `|A|`, the start distribution and the discount factor (0.95). PSCE never sees the transition model, the rewards of unlogged transitions or the behavior policy. |
| **Output** | seven probabilities: that the first sufficient budget is `x1, x2, x5, x10, x20` or `x50` (`xb` means `b |S||A|` transitions), or that none of them is (`>x50`) |
| **Label** | the first budget from which at least 8 of 10 independent training runs reach a normalized return of 0.95 and keep doing so at every larger budget (article, Eq. 2, p. 5). `>x50` means that no budget of the measured grid was enough; it is a right-censored outcome, not a claim that the learner can never succeed. |
| **Scores** | integrated Brier score over the six budgets (IBS) and seven-class log loss (LL), averaged within each MDP and then across MDPs (p. 6) |

The method has six blocks (article, Section 4 and Table 2, pp. 7 to 12): (1) generic statistics of the pilot,
(2) sampled-MDP training, (3) effective horizon, (4) pilot learning curve, (5) forecasting heads and (6) a novelty
gate. The **Baseline** is the same forecasting head fitted on the 18 generic statistics of Block 1 only; it was
assembled by the authors from earlier work, because no published method estimates this quantity (p. 7).

## Results in brief

All numbers below are in the article and in the committed files named in the last column. "Registered" means fixed
in a protocol committed before the data of the test existed; everything else is descriptive or post hoc.

| Test | MDPs | Registered comparison | Verdict | Article | Evidence |
|---|---|---|---|---|---|
| Test 1 | 168 generator, 72 Colosseum, 108 SPIBB, 48 forest management | three steps: robust head (external part); full head (within 2% inside the generator, better outside); six comparators | passed | Tables 3, 4 (pp. 17, 18) | [`artifacts/oeh_v2_sealed_test_2026-10-14/result.json`](artifacts/oeh_v2_sealed_test_2026-10-14/result.json) |
| Test 2 | 36 FrozenLake, 36 gambler's problem | robust head, pooled | **not passed** (IBS -0.0017, LB -0.0067; LL +0.0117, LB -0.0196) | Tables 3, 5 | [`artifacts/oeh_fifth_panel_2026-10-15/result.json`](artifacts/oeh_fifth_panel_2026-10-15/result.json) |
| Test 3 | 96 MDP Playground, 96 labmaze | F1: Baseline + prefix/FQE; F2: Baseline (scores from the pilot budget up); F3: regret estimate without a pass rule | F1 and F2 passed | Tables 3, 6 | [`artifacts/oeh_panel6_2026-10-15/result.json`](artifacts/oeh_panel6_2026-10-15/result.json) |

On the external part of Test 1, the IBS of PSCE was 37.7% lower than that of the Baseline (.0662 against .1063).
The article also reports results that limit these claims, and they are kept here:

- Test 2 did not pass. The robust head is better on the gambler's problem, mainly for BC. On FrozenLake every label is
  censored, so that source checks only whether failure is recognized (pp. 16, 21).
- On Test 3 the gate made PSCE worse than the full head alone: 6.6% in IBS from the pilot budget up and 5.5% in
  LLext (post hoc, p. 19; Table 6 gives .0915 against .0858).
- The margin over the robust head depends on the source. Forest management supplies most of the Test 1 margin (p. 16).
- TabPFN v2 on the generic statistics matches PSCE inside the generator but not outside it (post hoc, p. 17).
- The ablation, decision, learner-level and calibration analyses are post hoc and exploratory (pp. 18 to 21). All
  MDPs are small and tabular. Computing the PSCE inputs took 2.2 to 2.7 times as long as training and scoring every
  learner at every budget on Tests 1 and 2 (p. 21).

[GUIDE.md](GUIDE.md#7-where-the-numbers-of-the-article-come-from) lists the file behind each number.

<a id="names-in-the-code-and-in-the-writing"></a>

## Names in the article and in the code

The code and the sealed artifacts keep the identifiers used during development. They are never renamed, because
their bytes are recorded by hash in the seals.

| In the article (25 Nov 2026) | Earlier names in the documentation | Identifiers in the code and artifacts |
|---|---|---|
| PSCE, the final method | OEH (Offline Effective Horizon), OEH v2 | `v2` (Test 1), `oeh` (Tests 2 and 3); `oeh_v2_spec.json`; `scripts/analysis/oeh_pipeline.py` |
| Baseline | B2 | `b2_matched`, `FEATURES_B2` |
| Block 1, generic statistics | B2 statistics | field list `FEATURES_B2`; group G1 |
| Block 2, sampled-MDP training | learner simulation | OEH-B, `oeh_b_groups`, `direct_oehb`; `code/oeh/posterior.py`, `code/oeh/predictive.py` |
| Block 3, effective horizon (the estimate `h_H`) | v1.1: effective horizon (earlier still: planning risk); README and release notes of v1.2: lookahead budget | OEH-H, `horizon`, `oehh`; `code/oeh/horizon.py` |
| Block 4, pilot learning curve | pilot diagnostics, legacy diagnostics, D | fields `oeh3_*`, `lcoeh4_*`; groups G7, G8 |
| Block 5, full head / finite-only head / robust head | OEH-F; robust head = B2 + legacy | full: `oeh_final` (Test 1), `oeh_full_head` (Tests 2, 3); robust: `legacy` (Test 1), `robust` (Tests 2, 3), field set `prior_oeh_matched` |
| Block 6, novelty gate and distance `d` | shift gate, shift distance | `v2_law`; `lambda_max`, `eps_max`, `d0` in `oeh_v2_spec.json` |
| Test 1 / Test 2 / Test 3 | four-panel sealed test / fifth panel / panel 6 | `oeh_v2_sealed_test_2026-10-14` / `oeh_fifth_panel_2026-10-15` / `oeh_panel6_2026-10-15` |
| empirical sample complexity (the label) | data requirement | `event` |

**Block 3.** The article calls the block *effective horizon* and separates two quantities (pp. 4, 9, 10). The
effective horizon `H = min_k (k + log_|A| m_k)` of Laidlaw et al. counts lookahead depth plus the logarithm of the
random rollouts that GORP needs; it requires the true MDP and fresh rollouts. The block computes an adapted quantity
for logged data, `h_H = min_k log_|A| N_k` over the depths `k` whose greedy policy reaches the target, where `N_k`
is the smallest number of logged transitions at which the expected loss from wrongly ranked actions fits within the
margin (Algorithm 2). `h_H` has no separate depth term, because the logged budget already counts every transition.
The v1.2 documentation called the same block "lookahead budget"; the code calls it OEH-H.

<a id="repository-map"></a><a id="final-method-the-six-blocks-of-oeh"></a>

## Repository layout

The directories keep their original paths, because the runners and the seals refer to them.

| Part | Paths |
|---|---|
| **Method (PSCE)** | `scripts/analysis/oeh_pipeline.py` (entry point); `code/oeh/` (Blocks 2 and 3); `scripts/analysis/run_oeh_eighth_cohort_20261014.py` (`pilot_features`, Blocks 1 and 4); `scripts/analysis/oeh_final_forecast.py` (heads); `scripts/analysis/oeh_v2_forecast.py` (gate); frozen settings `artifacts/week8/oeh_v2_development_2026-10-14/oeh_v2_spec.json` |
| **Data and data generation** | `environments/` (generator MDP families, behavior policies); `scripts/data/`; the frozen copy in `tmp/oeh_development_2026-09-30/`; source exporters `benchmarks/colosseum/driver/`, `scripts/panel6/`, `scripts/analysis/run_spibb_panel_20261014.py`, `scripts/analysis/panel6_families.py` |
| **Meta-training of the heads** | the 720 opened MDPs listed in [artifacts/README.md](artifacts/README.md#meta-training-inputs-read-when-the-heads-are-fitted), read by `oeh_pipeline.training_panel` |
| **Learner training that creates the labels** | `code/empirical_requirement.py` (BC, CFQI, IQL with exact evaluation), called by the `evaluate` phase of each test runner |
| **Final test runners** | `scripts/analysis/run_oeh_v2_sealed_test_20261014.py`, `run_oeh_fifth_panel_20261015.py`, `run_oeh_panel6_20261015.py` |
| **Verification** | `scripts/reproduce/` (recomputes the results); `tests/test_sealed_integrity.py`; `scripts/analysis/verify_oeh.py`; `release/check_release.py` (git-free hash and link check of a release tree); `release/audit_paper_tables.py` (the article's tables against the evidence) |
| **Evaluation and analysis** | the `analyze` phase of each runner; comparators in `scripts/analysis/` (for example `baseline_prefix_fqe.py`, `baseline_tabpfn_t3.py`, `extrapolation_endpoint.py`); post hoc scripts `scripts/analysis/posthoc_20261028/`, `posthoc_20261101/` |
| **Frozen evidence** | `artifacts/` (one dated folder per experiment; final tests listed in [artifacts/README.md](artifacts/README.md)) |
| **Development history** | the remaining folders of `artifacts/`, `docs/`, `benchmarks/bridge/`, the earlier routing runtime (`evaluation/`, `pilot/`, `config/`, `protocol_config.json`) |

`docs/final/` describes the final method, the data and the final tests. Most other files under `docs/` are dated
development records. Many are recorded by hash in protocols, so they are kept unchanged even when they use older
names or are written in Vietnamese.

<a id="reproduce-the-results"></a><a id="tests"></a>

## Getting started

These steps check and recompute the results from the committed evidence. They do not rerun any learner.

1. **Get the code.**
   ```shell
   git clone https://github.com/LinhLe5118/PSCE.git
   cd PSCE
   ```
   The repository has about 12,600 files. No file is stored with Git LFS.
2. **Create a Python 3.12 environment.**
   ```shell
   python -m venv .venv
   .venv\Scripts\activate          # Windows; on Linux or macOS: source .venv/bin/activate
   ```
3. **Install the pinned packages.** `requirements-difficulty.txt` pins numpy 2.5.1, pandas 2.3.3, scipy 1.18.0,
   scikit-learn 1.9.1 and xgboost 3.3.0. Other versions of XGBoost or scikit-learn give different heads.
   `requirements-test.txt` adds pytest, coverage, matplotlib and gymnasium 1.0.0.
   ```shell
   python -m pip install -r requirements-difficulty.txt -r requirements-test.txt
   ```
4. **Check that the evidence is unchanged.** This only reads and hashes files.
   ```shell
   python -m pytest tests/test_sealed_integrity.py -p no:cacheprovider
   python -m scripts.analysis.verify_oeh
   ```
5. **Recompute the results.** This refits the three heads on the meta-training data, regenerates the forecasts of
   the three tests from their sealed pilot-only inputs, compares them with the sealed forecasts, reruns each
   registered analysis on a copy, and recomputes the reported tables. It refuses an output folder inside
   `artifacts/`. The authors report about five minutes with eight worker processes.
   ```shell
   python -m scripts.reproduce --out reproduce_out
   ```
   Open `reproduce_out/4_tables.md` first. Step 4 compares against a list of printed numbers kept in
   `scripts/reproduce/thesis_tables.json`, which follows an earlier write-up with its own table numbering and lacks
   the full-head rows of Tables 4 to 6. Every value of Tables 2 to 7 of the article was compared directly with the
   committed evidence in [release/PAPER_TABLES_AUDIT.md](release/PAPER_TABLES_AUDIT.md) (see
   [GUIDE.md](GUIDE.md#7-where-the-numbers-of-the-article-come-from)).
6. **Read [GUIDE.md](GUIDE.md)** for every step of the pipeline, its inputs and outputs, and the commands that
   regenerate data from scratch.

## What is included and what is not

| Included | Not included |
|---|---|
| protocols, amendments, pre-outcome seals, pilot-only inputs, every sealed forecast, learner outcomes (normalized return of every run), labels and scores of all final tests and of the earlier sealed tests | raw transitions (`datasets/` is local). The article says they are available from the corresponding author on request. |
| meta-training inputs and labels of the 720 opened MDPs | five development dataset indexes (about 355 MB), attached to the GitHub release v1.0 |
| the exported transition kernels of the external MDPs | the external checkouts needed only to regenerate external data: Colosseum at commit `981b344` in a Python 3.9 environment, the SPIBB author code at commit `833f32b` in `tmp/external_spibb`, environments with mdp-playground 1.0.0 and labmaze 1.0.6, and TabPFN 9.2.0 with its weights (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)) |
| TabPFN v2 forecasts used as a comparator | TabPFN model weights |

Rerunning the learners took several days and needs the raw transitions or a regeneration of them. A public clone
therefore can reproduce the forecasts, the registered analyses and the tables, but not the 688,320 learner runs
behind the labels. The reproduction was not run when this release was prepared; the printed values of Tables 2 to 7
were compared with the committed evidence instead ([release/PAPER_TABLES_AUDIT.md](release/PAPER_TABLES_AUDIT.md)).

## Manuscripts

- The article of record for this release is the manuscript of 25 November 2026, titled as above. It is not stored here.
  It cites release v1.1 of this repository; this tree is release v1.2 plus documentation and packaging changes, with
  the code, data and evidence of v1.0.
- `paper/main.tex`, `paper/main.pdf` and `paper/supplement.*` are an **earlier draft** (17 November 2026), titled
  *Difficulty-Aware Offline Reinforcement Learning: Pilot-Only Forecasting of Learner-Specific Data Requirements in
  Stochastic Tabular MDPs*, which calls the method OEH. They are kept unchanged as a record and are not the article.

## Licence, authors and attribution

- Code: MIT ([LICENSE](LICENSE)). Data and experiment records: CC BY 4.0 ([LICENSE-DATA.md](LICENSE-DATA.md)).
- Authors and contributions: [AUTHORS.md](AUTHORS.md).
- Third-party benchmarks, libraries and comparators, with their roles and licences:
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Some licences could not be verified; that file names them.
- Evidence rules: sealed files are never modified, every experiment writes to a new dated folder, results on opened
  data are labeled post hoc or exploratory, and negative results are kept ([CONTRIBUTING.md](CONTRIBUTING.md)).

When using the code or data, please cite the article above.
