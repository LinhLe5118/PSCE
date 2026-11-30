# Third-party notices and acknowledgments

This file lists the third-party software, benchmarks, data and models that the PSCE experiments used, what role each
played, and what is or is not distributed here. The licences of this repository itself are in [LICENSE](LICENSE)
(code, MIT) and [LICENSE-DATA.md](LICENSE-DATA.md) (data and records, CC BY 4.0).

How licences were checked (2026-11-30):

- **verified at the version used**: the licence file was read at the tag or commit that the repository records
  (pins in the requirement files, commits in protocols or scripts);
- **verified at another revision**: read on the default branch or on a package page of the same version, because the
  pinned revision could not be read;
- **not verified**: no licence was found; what is missing is stated.

No third-party code is copied into this repository unless a row says so. A search for vendored licence headers
(`Copyright (c)`, `Licensed under`, `SPDX-License`) found none outside the licence files; that search does not prove
that every file was written by the authors.

## 1. Benchmarks and environments used in the final tests

The project wrote its own exporters. The repository holds the exported transition kernels, pilot-only inputs, learner
outcomes and labels, released under CC BY 4.0 as records of the experiments. Each MDP was adapted as described in the
article (p. 13): terminal states restart from the start distribution, Colosseum rewards are replaced by their means and
forest rewards are divided by their maximum.

| Source | Role | Version (evidence) | Licence (source) | Distributed here | Attribution |
|---|---|---|---|---|---|
| Colosseum (Conserva and Rauber, NeurIPS 2022) | development; Test 1 external | commit `981b344` (Test 1 protocol) | MIT, verified at the version used (`github.com/MichelangeloConserva/Colosseum/blob/981b344/LICENSE`) | exported kernels and results only | cite the article [46]; MIT notice applies to the code, which is not distributed |
| SPIBB random-MDP benchmark (Laroche et al., ICML 2019) | development; Test 1 external, with the authors' behavior policies | commit `833f32b` (`scripts/analysis/run_spibb_panel_20261014.py`) | MIT, verified at the version used (`github.com/RomainLaroche/SPIBB/blob/833f32b/LICENSE`) | exported kernels, behavior policies and results only | cite [47] |
| pymdptoolbox, `mdptoolbox.example.forest` (Chades et al., 2014) | Test 1 external | not recorded in the protocol; the last PyPI release is 4.0-b3 | BSD-3-Clause ("New BSD"), verified at another revision (default branch of `github.com/sawcordwell/pymdptoolbox` and the PyPI page) | generated kernels and results only | cite [48] |
| Gymnasium FrozenLake (Towers et al.) | Test 2; Fig. 5c of the article | 1.0.0 (`requirements-test.txt`) | MIT, verified at the version used (`github.com/Farama-Foundation/Gymnasium/blob/v1.0.0/LICENSE`) | exported kernels and results only | cite [49] |
| MDP Playground (Rajan et al., JAIR 2023) | Test 3 | `mdp-playground==1.0.0` (Test 3 protocol) | Apache-2.0, verified at the version used (`github.com/automl/mdp-playground/blob/v1.0.0/LICENSE`) | exported kernels and results only | cite [51]; Apache-2.0 notice applies to the code, which is not distributed |
| labmaze (DeepMind) | Test 3; Fig. 5d of the article | `labmaze==1.0.6` (Test 3 protocol) | Apache-2.0, verified at another revision (PyPI page of version 1.0.6 and the default-branch licence file; no `v1.0.6` tag was found) | generated layouts, kernels and results only | cite [52] |
| Gambler's problem (Sutton and Barto, 2018) | Test 2 | n/a | n/a | the authors' implementation of the published problem | cite [50] |
| Garnet, layered and bottleneck families | meta-training, development, Test 1 internal | n/a | n/a | the authors' generator, after Archibald et al. (1995) and McGovern and Barto (2001) | cite [44], [45] |

## 2. Sources used only during development

These sources served development studies that the article does not report as final tests. Their raw data and
upstream code are not committed.

| Source | Role | Version (evidence) | Licence (source) | Distributed here |
|---|---|---|---|---|
| BRIDGE dataset (Laidlaw et al.) | development transfer runs, `benchmarks/bridge/` | the local copy was named `bridge_v1_1_1` (`benchmarks/bridge/expanded_panel_2026-10-08/download_manifest.json`); Zenodo record 10966777 is version 1.1.0 | dataset: CC BY 4.0, verified for Zenodo record 10966777 (version 1.1.0); that this is the same release as the local copy was not verified | the authors' adapters, protocols, manifests and scores; `benchmarks/bridge/data/` holds no files |
| BRIDGE code (`github.com/cassidylaidlaw/effective-horizon`) | reference implementation of the effective horizon | not recorded | **not verified**: the repository has no licence file (checked through the GitHub API on 2026-11-30) | nothing |
| TabularFM4Survival (Kim et al., 2026) | development survival comparator for BRIDGE | commit `b27d69c` (`benchmarks/bridge/THIRD_PARTY.md`) | MIT, verified at the version used | nothing; separate checkout |
| Minari `D4RL/minigrid/fourrooms-random-v0` (Farama Foundation) | development component test, NO-GO (`artifacts/published_fourrooms_calibration_2026-10-04`) | dataset card of Minari 0.4.3; the SHA-256 of the local HDF5 file is pinned in the protocol | **not verified**: neither the dataset card nor the Hugging Face repository `farama-minari/D4RL` (checked through its API on 2026-11-30) states a licence | protocol, episode split and result; the HDF5 file is not committed |
| Discrete BCQ (Fujimoto et al.), author code | development only: earlier routing study (`evaluation/e1_external.py`) | commit `4876f7e` (`docs/research/EXTERNAL_BASELINE_AUDIT_2026-09-19.md`) | MIT, verified at the version used (`github.com/sfujim/BCQ/blob/4876f7e/LICENSE`) | the authors' adapter only; the author code is loaded from a local checkout that is not committed |
| d3rlpy discrete CQL (Seno and Imai) | development only: earlier routing study | commit `38c34b6` (same record) | MIT, verified at the version used (`github.com/takuseno/d3rlpy/blob/38c34b6/LICENSE`) | the authors' adapter only; d3rlpy is not committed |
| VI-LCB author repository (Li et al.) | development only: reference for the paper-spec port in `code/vi_lcb.py` | commit `37858d3` (same record) | **not verified**: the repository has no licence file at that commit (checked through the GitHub API on 2026-11-30) | nothing from that repository; `code/vi_lcb.py` states that it was written from the paper |

## 3. Comparators

Comparators are methods that PSCE was compared against. They are not part of PSCE.

| Comparator | Origin | Distributed here |
|---|---|---|
| Baseline (18 generic statistics and the same head) | assembled by the authors in the spirit of dataset-quality measures (Schweighofer et al., 2022; Swazinna et al., 2021) and performance predictors (Mateos-Melero et al., 2024); not a published method | the project's code and forecasts |
| Learning-curve extrapolation (LCE) | the authors' implementation of the idea of Domhan et al. (2015) | the project's code and forecasts |
| Concentrability-based forecaster (CB) | based on VI-LCB of Li et al. (2024); `code/vi_lcb.py` states that it is a port written from the paper, not a copy of author code | the project's code and forecasts |
| Baseline + prefix/FQE | the authors' implementation; fitted Q evaluation after Le et al. (2019) | the project's code and forecasts |
| XGBoost-CF/18 and /108 | survival classifier of the cumulative failure probability, after Kim et al. (2026) | the project's code and forecasts |
| TabPFN v2 (Hollmann et al., Nature 2025) | `tabpfn` 9.2.0 (code: Apache-2.0, verified at the version used, `github.com/PriorLabs/TabPFN/blob/v9.2.0/LICENSE`) with the weights file `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt` (Prior Labs License 1.1), run in a separate environment by `scripts/t3/tabpfn_forecast.py` | forecasts and scores only, in `artifacts/week8/baseline_tabpfn_t3_2026-10-15/` and `artifacts/oeh_panel6_2026-10-15/`; **no weights and no TabPFN code** |

A copy of the Prior Labs License kept with the forecasts is
[`artifacts/week8/baseline_tabpfn_t3_2026-10-15/LICENSE_TabPFN_weights.txt`](artifacts/week8/baseline_tabpfn_t3_2026-10-15/LICENSE_TabPFN_weights.txt).
Its paragraph 10 asks distributions of the weights, the source or derivative works to display "Built with
PriorLabs-TabPFN". This repository distributes neither the weights nor the code, and no model here is trained on
TabPFN outputs. Whether the clause applies to the comparator forecasts alone was not assessed. As a precaution,
those forecasts are marked here as **Built with PriorLabs-TabPFN**.

## 4. Python dependencies

Installed with pip from the requirement files; none of their code is copied into this repository.

| Package | Pinned version | Licence | Status |
|---|---|---|---|
| numpy | 2.5.1 | BSD-3-Clause | verified at the version used (`numpy/numpy` tag `v2.5.1`, `LICENSE.txt`; wheels also bundle parts under other permissive licences) |
| pandas | 2.3.3 | BSD-3-Clause | verified at the version used (`pandas-dev/pandas` tag `v2.3.3`) |
| scipy | 1.18.0 | BSD-3-Clause | verified at the version used (`scipy/scipy` tag `v1.18.0`) |
| scikit-learn | 1.9.1 | BSD-3-Clause | verified at the version used (`scikit-learn/scikit-learn` tag `1.9.1`, `COPYING`) |
| xgboost | 3.3.0 | Apache-2.0 | verified at the version used (`dmlc/xgboost` tag `v3.3.0`) |
| gymnasium | 1.0.0 | MIT | verified at the version used |
| matplotlib | 3.11.2 | matplotlib licence (PSF-based) | verified from installed package metadata of the pinned version |
| pytest | 9.1.1 | MIT | verified from installed package metadata of the pinned version |
| coverage | 7.10.6 | Apache-2.0 | verified from installed package metadata of the pinned version |
| cupy-cuda12x (optional GPU environment) | 14.2.0 | MIT | verified at the version used (`cupy/cupy` tag `v14.2.0`); not used by the final tests |
| python-docx (optional Word exporter) | 1.2.0 | MIT | verified at the version used (`python-openxml/python-docx` tag `v1.2.0`); not used by the final tests |

## 5. Methods that PSCE builds on

The blocks of PSCE adapt published ideas; the article's Table 2 (p. 8) lists them: dataset-quality and coverage
measures (Schweighofer et al., 2022; Swazinna et al., 2021) for Block 1; posterior-predictive simulation (Gelman et
al., 2013) for Block 2; the effective horizon and the GORP planner (Laidlaw et al., 2023, 2024) for Block 3;
learning-curve extrapolation (Domhan et al., 2015) for Block 4; XGBoost (Chen and Guestrin, 2016) with its
accelerated-failure-time objective (Barnwal et al., 2022) for Block 5; and a distance-based outlier score (Angiulli
and Pizzuti, 2002) for Block 6. Full references are in the article.

## 6. Acknowledgments

The article states that the authors received no funding for this study. No further acknowledgments are given in the
article, and none are added here.
