# How the final method was reached

This page gives the route to the final method in order. This tree keeps the final method and its evidence; the
evidence of every earlier step (sealed tests that failed, candidates that were not adopted) and the working notes
(mostly in Vietnamese) are in the authors' development archive (available on request). Paths in the last column refer to that archive unless they name the final tests.

| When (2026) | Step | Outcome | Evidence |
|---|---|---|---|
| August - September | A single offline effective horizon per pilot, computed from the pilot | Saturated on the first development data: every pilot looked sufficient, so problems could not be separated. The derivation behind it was partly withdrawn in an audit | `artifacts/week6/`, `artifacts/provenance/` |
| Late September | Learner routing on the E1 dataset (OEH-v5 router) | Replaced; kept as the earlier study | `artifacts/week7/`, `code/oeh/router.py` |
| 17 September | Pivot: forecast the measured, learner-specific data requirement instead of one number per MDP; keep the offline horizon as one input (the later Block 3) | Question defined in the T1 protocol | `docs/protocol/` |
| 1 - 4 October | Five sealed tests of forecaster versions on 120 new MDPs each (cohorts 3-7) | Cohorts 3-6 NO-GO; cohort 7 GO. The opened cohorts later became meta-training data | `artifacts/oeh_difficulty_unseen_120_2026-10-01`, `oeh_pooled_successor_unseen_120_2026-10-01`, `oeh_cross_capacity_unseen_120_2026-10-01`, `oeh_final_unseen_120_2026-10-02`, `oeh_confirmatory_unseen_120_2026-10-04` |
| 4 - 13 October | Transfer to published environments: FourRooms (published data, transition component only) and BRIDGE (14 + 5 + 5 MDPs) | FourRooms NO-GO; BRIDGE mixed by learner | `artifacts/published_fourrooms_calibration_2026-10-04`, `artifacts/week8/bridge_*` |
| 13 - 14 October | Eighth cohort and external panels with the earlier forecaster: 168 generator MDPs, 72 Colosseum, 108 SPIBB | Generator steps 1-2 GO; Colosseum step 1 GO, step 2 NO-GO; SPIBB step 1 NO-GO | `artifacts/oeh_eighth_cohort_2026-10-14`, `artifacts/week8/colosseum_confirm_2026-10-14`, `artifacts/oeh_spibb_panel_2026-10-14` (labels and records in this tree) |
| 14 October | Development on the opened panels, with rules written before any fit: the gated combination of three heads selected; a simpler head, a new reward prior and a cohort with new behavior policies not adopted; the specification frozen | Final method (PSCE; OEH v2 in the code) | `artifacts/week8/oeh_v2_development_2026-10-14/` (in this tree) |
| 14 October | **Test 1** (four new sources) | GO in all three steps | [FINAL_TESTS](FINAL_TESTS.md) |
| 15 October | **Test 2** (two new sources) | NO-GO against the robust head; the advantage over that baseline depends on the source | [FINAL_TESTS](FINAL_TESTS.md) |
| 15 - 16 October | **Test 3** (two new sources), new questions only; rescored independently on a second machine | F1 GO, F2 GO; rescoring matched | [FINAL_TESTS](FINAL_TESTS.md) |
| 15 October | Post hoc checks on opened panels (extrapolation endpoint, prefix + FQE and TabPFN baselines, nested leave-one-panel-out, threshold sensitivity) | Descriptive only | `artifacts/week8/` |
| 28 October - 1 November | Post hoc ablation, net-cost, learner-level and calibration analyses | Descriptive only; recomputed by `python -m scripts.reproduce` | `scripts/reproduce/tables.py` (in this tree) |

The records use development names: OEH-B is Block 2 (sampled-MDP training), OEH-H Block 3 (lookahead budget), the
"legacy" diagnostics or D Block 4 (pilot learning curve), B2 the Baseline, `oeh_final` the full head, B2 + legacy the
robust head, and OEH v2 the final method. The full mapping is in the [GUIDE](../../GUIDE.md#names-in-the-code).
