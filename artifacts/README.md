# Artifacts

Every experiment wrote to its own dated folder, and sealed files are never changed (`tests/test_sealed_integrity.py`
checks every hash recorded in a seal or manifest that resolves to a file of this repository). This repository keeps
the folders of the final method and its evidence; the folders of earlier development steps are in the authors' development archive (available on request) (see [docs/final/HISTORY.md](../docs/final/HISTORY.md)).

## Final tests (read by `python -m scripts.reproduce`)

| Folder | Content |
|---|---|
| [`oeh_v2_sealed_test_2026-10-14`](oeh_v2_sealed_test_2026-10-14/) | **Test 1**: 168 MDPs of the project generator (`internal`), 72 Colosseum (`colosseum2029`), 108 SPIBB (`spibb2`), 48 forest (`forest`); protocol, pre-outcome amendment 1, seals, forecasts, labels, `result.json` of the three registered steps |
| [`oeh_fifth_panel_2026-10-15`](oeh_fifth_panel_2026-10-15/) | **Test 2**: 36 Gymnasium FrozenLake, 36 gambler's problem; one registered contrast, NO-GO |
| [`oeh_panel6_2026-10-15`](oeh_panel6_2026-10-15/) | **Test 3**: 96 MDP Playground (`mdpp`), 96 labmaze; amendment A1; registered families F1, F2 (GO) and the F3 estimate; TabPFN forecasts sealed before the labels |

Each test folder has the same layout: `protocol.json` and `protocol.sha256` (frozen before the data existed), one
folder per source with `query_preoutcome.csv.gz` (pilot-only inputs), `predictions_preoutcome.csv` (all forecasts),
`preoutcome_seal.json` (hashes written before any learner outcome), `outcomes.csv.gz` and `labels.csv` (opened
afterwards), `outcome_run.json` (links the labels to the seal) and `oeh_b_groups.zip` (Block 2 checkpoints, one JSON
file per pilot); at the top, `scored.csv.gz`, `summary.csv` and `result.json` from the registered analysis.

Folders of per-pilot checkpoints are committed as one `<folder>.zip` each (14 archives, 7,470 files, listed in
[`scripts/packed_artifacts.py`](../scripts/packed_artifacts.py)). The members keep their bytes;
`python -m scripts.restore_frozen_runtime` unpacks them to `<folder>/`, and `tests/test_sealed_integrity.py`
checks the members against every seal entry that names them and against the checkpoint digest of each pre-outcome
seal.

## How the final method was fixed

| Folder | Content |
|---|---|
| [`week8/oeh_v2_development_2026-10-14`](week8/oeh_v2_development_2026-10-14/) | Choice of the final method on the development sets, by rules written before any fit, and its frozen specification `oeh_v2_spec.json` (heads used by the gate, its three parameters) |
| [`week8/m1_matched_ablation_2026-10-13`](week8/m1_matched_ablation_2026-10-13/) | Exploratory ablation on an opened cohort that compared the heads on matched inputs; `feature_lineage.csv` gives the meaning and block of each of the 108 inputs |

## Development sets that chose the final method

The gate and the heads were chosen on five development sets by rules written before any fit
(`week8/oeh_v2_development_2026-10-14/heads/selection.json`). Cohort 7 is a meta-training folder (below); for the four
others this tree keeps the labels and the protocol, seal and result records, which the selection check of
`tests/test_oeh_v2.py` reads:

| Folder | Sets |
|---|---|
| `oeh_eighth_cohort_2026-10-14` | 168 generator MDPs (`internal`) and a Colosseum set with sampler seed 2028 (`colosseum`) |
| `week8/colosseum_confirm_2026-10-14` | 72 Colosseum MDPs with sampler seed 2027 |
| `oeh_spibb_panel_2026-10-14` | 108 SPIBB MDPs |

Their other files (pilot inputs, forecasts of the earlier forecaster, kernels) are in the authors' development archive (available on request).

## Design and checks of Test 3

| Folder | Content |
|---|---|
| [`week8/panel6_feasibility_2026-10-15`](week8/panel6_feasibility_2026-10-15/) | Candidate MDP families drawn before the protocol, without any learner outcome |
| [`week8/panel6_power_2026-10-15`](week8/panel6_power_2026-10-15/) | Sample size of Test 3, computed from opened panels (descriptive) |
| [`week8/panel6_protocol_draft_2026-10-15`](week8/panel6_protocol_draft_2026-10-15/) | The protocol draft reviewed before the freeze |
| [`week8/panel6_dryrun_2026-10-15`](week8/panel6_dryrun_2026-10-15/) | Dry run of the Test 3 pipeline on development draws, before the protocol was frozen |
| [`week8/h4_panel6_rescore_2026-10-16`](week8/h4_panel6_rescore_2026-10-16/) | Independent rescoring of Test 3 on a second machine |

## Comparators

| Folder | Content |
|---|---|
| [`week8/baseline_prefix_fqe_2026-10-15`](week8/baseline_prefix_fqe_2026-10-15/) | The Baseline + prefix/FQE comparator scored on the opened Test 1 panels (post hoc), before it was registered for Test 3 |
| [`week8/baseline_tabpfn_t3_2026-10-15`](week8/baseline_tabpfn_t3_2026-10-15/) | TabPFN v2 forecasts for Tests 1 and 2, scored after the outcomes were known (descriptive) |

## Meta-training inputs (read when the heads are fitted)

The heads are fitted on 720 MDPs (10,800 cases, 7,560 of them stochastic) assembled by
`scripts.analysis.oeh_pipeline.training_panel` from these folders:

`oeh_final_development_2026-10-01` (Block 2 and Block 3 inputs of the opened cohorts),
`oeh_final_unseen_120_2026-10-02`, `oeh_confirmatory_unseen_120_2026-10-04`, `oeh_difficulty_unseen_120_2026-10-01`,
`oeh_pooled_successor_unseen_120_2026-10-01`, `oeh_cross_capacity_unseen_120_2026-10-01`,
`oeh_difficulty_confirmation_2026-10-01`, `oeh_b2_eh_oracle_second_development_2026-10-01`,
`independent_difficulty_2026-09-30`, `independent_validation_2026-09-30`, `difficulty_e1_posthoc_2026-09-30`,
`e1_oracle_qvi_posthoc_2026-09-30`, `week6/oehv4e_confirmatory_v1_1`.

These cohorts were opened during development; their labels train the heads and are never used to score the final
tests. Each folder keeps the files the heads read and its protocol, seal and manifest records; files of these folders
that the heads do not read are in the authors' development archive (available on request).

`provenance/runtime_inputs/requirements.txt` is a source of the frozen data-generation runtime
(`config/restored_runtime_manifest.json`).
