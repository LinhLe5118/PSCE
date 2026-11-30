# Third-party notices and acknowledgments

This file lists the third-party software, benchmarks and models that the PSCE experiments used, what role each
played, and what is or is not distributed here. The licences of this repository itself are in [LICENSE](LICENSE)
(code, MIT) and [LICENSE-DATA.md](LICENSE-DATA.md) (data and records, CC BY 4.0).

"Verified" below means checked for this release on 2026-11-30, by reading the licence file of the upstream
repository's default branch or the metadata of the installed package. A licence read on the default branch may
differ from the licence at the pinned commit; that difference was not checked.

## 1. Benchmarks and environments whose MDPs were exported

The project wrote its own exporters. The upstream code is **not** copied into this repository; the repository holds
the exported transition kernels, pilot-only inputs, learner outcomes and labels, released under CC BY 4.0 as records
of the experiments. Each MDP was adapted as described in the article (p. 13): terminal states restart from the
start distribution, Colosseum rewards are replaced by their means and forest rewards are divided by their maximum.

| Source | Role | Version used | Licence | How it is used |
|---|---|---|---|---|
| Colosseum (Conserva and Rauber, NeurIPS 2022) | development; Test 1 external | commit `981b344` (recorded in the Test 1 protocol) | MIT (verified on the default branch) | external checkout, run in a separate Python 3.9 environment by `benchmarks/colosseum/driver/colosseum_export_fast.py`; not distributed |
| SPIBB random-MDP benchmark (Laroche et al., ICML 2019) | development; Test 1 external, with the authors' behavior policies | commit `833f32b` (recorded in `scripts/analysis/run_spibb_panel_20261014.py`) | MIT (verified on the default branch) | external checkout in `tmp/external_spibb`, used unchanged; not distributed |
| pymdptoolbox, `mdptoolbox.example.forest` (Chades et al., 2014) | Test 1 external | version not recorded in the protocol | BSD-3-Clause (verified on the default branch of `sawcordwell/pymdptoolbox`) | called to build the forest-management MDPs; not distributed |
| Gymnasium FrozenLake (Towers et al.) | Test 2; Fig. 5c of the article | 1.0.0 (pinned in `requirements-test.txt`) | MIT (verified on the default branch) | pip dependency; random slippery maps exported to kernels |
| Gambler's problem (Sutton and Barto, 2018) | Test 2 | n/a | n/a | implemented by the project from the published description |
| MDP Playground (Rajan et al., JAIR 2023) | Test 3 | `mdp-playground==1.0.0` (recorded in the Test 3 protocol) | Apache-2.0 (as recorded in the Test 3 protocol; not verified again) | separate environment, `scripts/panel6/export_kernels.py`; not distributed |
| labmaze (DeepMind) | Test 3; Fig. 5d of the article | `labmaze==1.0.6` (recorded in the Test 3 protocol) | Apache-2.0 (as recorded in the Test 3 protocol; not verified again) | separate environment, layouts generated and rebuilt by `scripts/panel6/export_kernels.py`; not distributed |
| Garnet, layered and bottleneck MDP families | meta-training, development, Test 1 internal | n/a | n/a | the project's own generator, following the descriptions of Archibald et al. (1995) and McGovern and Barto (2001) |

## 1b. Sources used only during development

These sources served development studies that the article does not report as final tests. Their raw data and
upstream code are not committed; the repository holds the authors' protocols, manifests, adapters and results.

| Source | Role | What is in the repository | Licence |
|---|---|---|---|
| BRIDGE benchmark of Laidlaw et al. | development transfer runs (`benchmarks/bridge/`) | the authors' adapters, protocols, manifests and scores; `benchmarks/bridge/data/` holds no files, and the downloaded MDP archives are not committed | not verified |
| TabularFM4Survival (BRIDGE survival comparator) | development comparator | nothing; separate checkout at commit `b27d69c`, see `benchmarks/bridge/THIRD_PARTY.md` | not verified |
| Minari `D4RL/minigrid/fourrooms-random-v0` (Farama Foundation) | development component test, NO-GO (`artifacts/published_fourrooms_calibration_2026-10-04`) | protocol, episode split and result; the HDF5 file is not committed (its SHA-256 is pinned in the protocol) | not verified |
| VI-LCB (Li et al., 2024) | concentrability-based comparator (CB) | `code/vi_lcb.py`, a port written by the authors from the paper, not a copy of author code (stated in its docstring) | authors' code, MIT |
| External offline RL baselines of the earlier routing study (`evaluation/e1_external.py`, `scripts/external/`) | development only | the authors' adapters; the external implementations are loaded from local checkouts that are not committed | not verified |

A search for vendored licence headers (`Copyright (c)`, `Licensed under`, `SPDX-License`) found none outside the
licence files of this repository and the TabPFN licence copy.

## 2. Comparators and the components they come from

Comparators are methods that PSCE was compared against. They are not part of PSCE.

| Comparator | Origin | What is distributed |
|---|---|---|
| Baseline (18 generic statistics and the same head) | assembled by the authors in the spirit of dataset-quality measures (Schweighofer et al., 2022; Swazinna et al., 2021) and performance predictors (Mateos-Melero et al., 2024); it is not a published method | the project's code and forecasts |
| Learning-curve extrapolation (LCE) | the authors' implementation of the idea of Domhan et al. (2015) | the project's code and forecasts |
| Concentrability-based forecaster (CB) | the authors' implementation based on Li et al. (2024) | the project's code and forecasts |
| Baseline + prefix/FQE | the authors' implementation; fitted Q evaluation after Le et al. (2019) | the project's code and forecasts |
| XGBoost-CF/18 and /108 | survival classifier of the cumulative failure probability, after Kim et al. (2026) | the project's code and forecasts |
| TabPFN v2 (Hollmann et al., Nature 2025) | `tabpfn` 9.2.0 with the weights file `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`, run in a separate environment by `scripts/t3/tabpfn_forecast.py` | forecasts and scores only, in `artifacts/week8/baseline_tabpfn_t3_2026-10-15/` and `artifacts/oeh_panel6_2026-10-15/`; **no weights and no TabPFN source** |

The TabPFN weights are licensed under the Prior Labs License 1.1. A copy kept with the forecasts is
[`artifacts/week8/baseline_tabpfn_t3_2026-10-15/LICENSE_TabPFN_weights.txt`](artifacts/week8/baseline_tabpfn_t3_2026-10-15/LICENSE_TabPFN_weights.txt).
Its paragraph 10 asks distributions of the weights, the source or derivative works to display "Built with
PriorLabs-TabPFN". This repository distributes neither the weights nor the source, and no model here is trained on
TabPFN outputs. Whether the clause applies to the comparator forecasts alone was not assessed. As a precaution,
those forecasts are marked here as **Built with PriorLabs-TabPFN**.

The development-only BRIDGE comparator imports the TabularFM4Survival code of its authors from a separate checkout
that is not committed (see [benchmarks/bridge/THIRD_PARTY.md](benchmarks/bridge/THIRD_PARTY.md)). It is not used by
the final tests.

## 3. Python dependencies

These packages are installed with pip from the requirement files. None of their code is copied into this repository.

| Package | Pinned version | Licence | Status |
|---|---|---|---|
| numpy | 2.5.1 | BSD-3-Clause (with bundled MIT, 0BSD and Zlib parts) | verified from installed metadata |
| pandas | 2.3.3 | BSD-3-Clause | verified from installed metadata of another version (3.0.3) |
| scipy | 1.18.0 | BSD-3-Clause | verified from installed metadata |
| scikit-learn | 1.9.1 | BSD-3-Clause | not installed locally; upstream licence, not verified |
| xgboost | 3.3.0 | Apache-2.0 | not installed locally; upstream licence, not verified |
| gymnasium | 1.0.0 | MIT | verified on the upstream default branch |
| matplotlib | 3.11.2 | matplotlib licence (PSF-based) | verified from installed metadata |
| pytest | 9.1.1 | MIT | verified from installed metadata |
| coverage | 7.10.6 | Apache-2.0 | verified from installed metadata |
| cupy-cuda12x (optional GPU environment) | 14.2.0 | MIT | upstream licence, not verified; not used by the final tests |
| python-docx (optional Word exporter) | 1.2.0 | MIT | upstream licence, not verified; not used by the final tests |

## 4. Methods that PSCE builds on

The blocks of PSCE adapt published ideas; their code was written by the authors. The article's Table 2 (p. 8) lists
them: dataset-quality and coverage measures (Schweighofer et al., 2022; Swazinna et al., 2021) for Block 1;
posterior-predictive simulation (Gelman et al., 2013) for Block 2; the effective horizon and the GORP planner
(Laidlaw et al., 2023, 2024) for Block 3; learning-curve extrapolation (Domhan et al., 2015) for Block 4; XGBoost
(Chen and Guestrin, 2016) with its accelerated-failure-time objective (Barnwal et al., 2022) for Block 5; and a
distance-based outlier score (Angiulli and Pizzuti, 2002) for Block 6. Full references are in the article.

## 5. Acknowledgments

The article states that the authors received no funding for this study. No further acknowledgments are given in the
article, and none are added here.
