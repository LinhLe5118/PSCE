# Cross-reference of the article, the repository, the code and the evidence

Article: manuscript of 25 November 2026, 28 pages (the PDF of record). Repository base: release v1.2 (commit
`7f4c402`). Checked on 2026-11-30 by reading the files named below; no part of the research pipeline was run.
"Treatment" says what this release does about each point.

## Items checked

| Item | Article (page) | Repository (path) | Code and evidence | Treatment |
|---|---|---|---|---|
| Name of the method | PSCE, pre-training sample complexity estimator (p. 1) | v1.2 README: PSCE in the header, OEH in the body; `CONTRIBUTING.md` asked for OEH in public text; `docs/final/` used OEH | `v2` (Test 1), `oeh` (Tests 2, 3); `oeh_v2_spec.json`; `scripts/analysis/oeh_pipeline.py` | public documents use PSCE; `CONTRIBUTING.md` updated; identifiers unchanged; names table in `README.md` |
| Baseline | the same head on 18 generic statistics, assembled by the authors from earlier work (p. 7) | older records: B2 | `b2_matched`, `FEATURES_B2` | called Baseline; described as the authors' construction, not a published method |
| Block 1, generic statistics | 18 statistics, G1 (pp. 8, 4.2) | `docs/final/METHOD.md` | `pilot_features` in `run_oeh_eighth_cohort_20261014.py`; `FEATURES_B2` | consistent |
| Block 2, sampled-MDP training | 64 posterior MDPs, Algorithm 1 repeated (pp. 8, 9) | `docs/final/METHOD.md` | `code/oeh/posterior.py`, `predictive.py`, `tabular.py`; `oeh_b_groups/` | consistent; the separate learner implementation of Block 2 is stated in `GUIDE.md` |
| Block 3 | "effective horizon"; `H` of Laidlaw et al. (Eq. 4) versus the adapted `h_H` (Eq. 5, Algorithm 2) (pp. 4, 9, 10) | v1.1: effective horizon; v1.2 README, `docs/final` and release notes: lookahead budget | OEH-H, `horizon`, `oehh`; `code/oeh/horizon.py` | called effective horizon; `H` and `h_H` distinguished; v1.2 name recorded in the names table; release notes of v1.2 not edited |
| Block 4, pilot learning curve | G7, G8, 28 features; Blocks 1 and 4 give the 46 features of the robust head (pp. 8, 10, 11) | `docs/final/METHOD.md` | G7: 4 `oeh3_*` and 6 `lcoeh4_*` of the case's learner (`OEH_MECHANISM`, part of `FEATURES` in `develop_oeh_blend.py`); G8: 6 `lcoeh4_*` for each of the three learners (`CONTEXT` in `develop_cross_learner_context.py`); robust head `prior_oeh_matched` = 18 + 10 + 18 = 46; lineage in `artifacts/week8/m1_matched_ablation_2026-10-13/feature_lineage.csv` | consistent: 4 + 6 + 18 = 28, checked by reading the field lists and the lineage; `METHOD.md` corrected (it described 4 plus 6 per learner) |
| Block 5, three heads | full head `p`, finite-only head `qO`, robust head `qR`; three XGBoost models stacked (p. 11) | `docs/final/METHOD.md` | `matched_forecast` in `oeh_final_forecast.py`; full head `oeh_final` / `oeh_full_head`; robust head `legacy` / `robust` | consistent; identifiers in the names table |
| Block 6, novelty gate | Eq. (7); `lambda_max = 1`, `eps_max = 0.02`, `d0 = 3` (pp. 11, 12) | `docs/final/METHOD.md` | `v2_law` in `oeh_v2_forecast.py`; `oeh_v2_spec.json` | consistent |
| Label | Eq. (2): first budget with at least 8 of 10 runs at NR >= 0.95 and at every larger budget; `>x50` right-censored (p. 5) | `docs/final/METHOD.md` | `labels.csv` column `event`; `extended_event` in the Test 1 runner | consistent; `>x50` described as "not reached on the measured grid" |
| Scores | IBS, LL, IBS from the pilot budget up, LLext (p. 6) | `docs/final/FINAL_TESTS.md` | `scored.csv.gz`, `summary.csv`, `result.json` | consistent |
| Test 1 | three steps, all passed (pp. 16, 17; Tables 3, 4) | `docs/final/FINAL_TESTS.md` | `artifacts/oeh_v2_sealed_test_2026-10-14/result.json`, `summary.csv` | numbers checked: Tables 3 and 4 agree with the committed files (`PAPER_TABLES_AUDIT.md`) |
| Test 2 | not passed against the robust head (pp. 16, 18; Table 5) | `docs/final/FINAL_TESTS.md` (NO-GO) | `artifacts/oeh_fifth_panel_2026-10-15/result.json`, `summary.csv` | Tables 3 and 5 agree with the committed files; failure stated in `README.md` and `GUIDE.md` |
| Test 3 | F1, F2 passed; F3 regret estimate without a pass rule; gate worse than the full head (pp. 16, 19; Table 6) | `docs/final/FINAL_TESTS.md` | `artifacts/oeh_panel6_2026-10-15/result.json`, `summary.csv` | Tables 3 and 6 agree with the committed files; gate loss on Test 3 stated in `README.md` |
| Comparators | Baseline, robust head, full head; LCE, CB, Baseline + CB, Baseline + LCE, Baseline + prefix/FQE, XGBoost-CF/18 and /108, TabPFN v2, nearest-neighbor analog (pp. 15, 16) | `docs/final/FINAL_TESTS.md` | method names in `predictions_preoutcome.csv` (`GUIDE.md`, section 6) | listed in `THIRD_PARTY_NOTICES.md` as comparators, separate from PSCE |
| Registered, descriptive, post hoc | defined on p. 16; Sections 6.3 to 6.6 post hoc (p. 18) | `docs/final/FINAL_TESTS.md` | `result.json` (registered); `scripts/analysis/posthoc_*` | the labels are kept in `README.md` and `GUIDE.md` |
| 688,320 learner runs | p. 3 | none | rows of the eight `outcomes.csv.gz` files of the final tests | counted: 688,320 |
| 2,088 MDPs | p. 3 | none | distinct `mdp_id` of 21 labelled sets: 720 meta-training, 708 development (cohorts 7 and 8, two Colosseum sets, one SPIBB set, 168 MDPs with alternative behavior policies), 660 final tests | the sum agrees. Cohorts 4 and 7 reuse 120 readable identifiers, but their kernel fingerprints are disjoint (0 shared). Every pair of the nine generator sets whose protocols record a seed per MDP shares no (family, seed), and the five cohorts with kernel audits share no fingerprint. Not checked beyond identifiers: E1, the first validation set of 60, and whether the Colosseum sets, or the SPIBB sets, share an instance |
| Other quantitative tables | Table 2 (p. 8), Tables 3 to 7 (pp. 17 to 20), counts of pp. 11, 14 and 15 | none | `feature_lineage.csv`, `result.json`, `summary.csv`, TabPFN score files, `scored.csv.gz`, `labels.csv` | 260 printed values compared by `release/audit_paper_tables.py`, all agree; listed in `PAPER_TABLES_AUDIT.md`. Table 1 is qualitative. Figures 6 to 9 were not checked number by number |
| Worked example | Fig. 1, Fig. 4, p. 14; chosen after the labels were known | none | `v2t_bottleneck_004`, `shifted_dynamics`, Test 1 internal | traced in `GUIDE.md`, section 4; hashes and scores recomputed |
| Data availability | release v1.1, CC BY 4.0; raw transitions on request (p. 22) | `LICENSE-DATA.md`; releases v1.0 to v1.2 | `datasets/` local | `README.md` states that the tree is v1.2 plus documentation, with the code and data of v1.0 |
| Code availability | one command regenerates the sealed forecasts (p. 22) | `scripts/reproduce` | step 2 compares regenerated with sealed forecasts | described in `GUIDE.md`, step 9; not run |
| Author contributions | p. 23 | `AUTHORS.md` agrees; the v1.2 README "Team" section gave different roles | none | `AUTHORS.md` unchanged; the "Team" section is not carried into the new README |
| Manuscript | title as above (p. 1) | `paper/` is a draft of 17 November 2026 with another title, using OEH | none | the draft itself is unchanged; only the links of `paper/README.md` to internal notes left out of the release were replaced by plain text; labeled as an earlier draft in `README.md` and the release manifest |

## Differences that this release does not resolve

| Point | Evidence | Status |
|---|---|---|
| `analyze` phases have no guard | `run_oeh_v2_sealed_test_20261014.py` line 564 writes `scored.csv.gz` in the frozen namespace; the same holds for the Test 2 and Test 3 runners | documented as a warning in `GUIDE.md`; code not changed |
| Block 2 learner agreement test | the docstring of `code/oeh/tabular.py` cites `tests/test_tabular.py`, which is not in the repository | stated in `GUIDE.md`; not checked |
| Machine paths in code | `run_oeh_v2_sealed_test_20261014.py` and others hard-code paths of the original machine for the Colosseum checkout, the Python 3.9 interpreter and the TabPFN environment; `scripts/examples/forecast_one_pilot.py` has such a default output folder | code is frozen and partly hash-pinned; stated in `GUIDE.md` |
| Reference numbers of the reproduction | `scripts/reproduce/thesis_tables.json` follows the numbering of an earlier write-up and lacks the full-head rows of Tables 4 to 6 | every value of Tables 2 to 7 compared directly with the evidence instead (`PAPER_TABLES_AUDIT.md`); stated in `README.md` and `GUIDE.md` |
| Generated page with the old name | `docs/final/FINAL_TESTS.md` is generated by `scripts/reproduce/final_tests_doc.py` and writes OEH | left unchanged; a note was added to `docs/final/README.md` |
| Dry-run manifest of Test 3 | `artifacts/week8/panel6_dryrun_2026-10-15/manifest.json` records an earlier SHA-256 of `scripts/analysis/run_oeh_panel6_20261015.py` (`2419610a...`) than the committed file (`89851189...`). The file is unchanged since v1.0. `tests/test_sealed_integrity.py` does not compare it, because it resolves only files under `artifacts/` and `datasets/`. | pre-existing; recorded here; nothing changed |
| Pre-existing dashes | `docs/final/*.md` already contained U+2013 and U+2014 before this release | left as they were; the new documents contain none |

## Links and internal files in the release tree

- Every relative link of every released Markdown file is checked by `release/check_release.py`. The links of the
  new and edited documents must all resolve. A link of another document whose target is not in the tree must be
  declared in `link_exceptions` of `release/release_rules.json`, with its kind and reason. There are 49 declared
  pairs of document and target, which occur 50 times in the tree: 11 pairs (12 occurrences) point to internal notes
  left out of the release (`excluded_by_release`), and 38 pairs (38 occurrences) were already broken in the source
  commit (`absent_in_source`): files never committed, local data, external checkouts or folders outside the
  repository. Three of the documents concerned are recorded by hash in a freeze record or an artifact manifest
  (`docs/protocol/README.md`, `docs/week8/T2_PREFIX_FQE_SPEC_2026-10-15.md`,
  `docs/week8/T4_SIMPLIFIED_CANDIDATES_SPEC_2026-10-15.md`); the others are dated records kept as written.
- Links were repaired where the right target is known: index pages no longer link to excluded notes, and four
  links of two dated records to `paper/sections/03_data.tex` and `04_routing.tex` now point to
  `paper/sections/superseded_2026-10-13/`, where `paper/README.md` records that those files were moved.
- Internal notes that no check needs (handovers, writing standards, administrative notes, local run books) are left
  out by the rules of `release/release_rules.json`. They stay in the Git history.
- A file that matches an exclusion rule is kept when a check reads its SHA-256 or when it is a source of the frozen
  runtime; the manifest lists those files under `kept_although_matched_by_an_exclusion_rule`.
- `config/restored_runtime_manifest.json` holds two lists. `scripts/restore_frozen_runtime.py` (called by
  `tests/test_restored_runtime.py` and `scripts/analysis/run_unseen_validation.py`) reads only `schema_version`,
  `source_commit` and `runtime_files`; all 204 sources of `runtime_files` are in the release tree with their recorded
  SHA-256, which `release/check_release.py` verifies. The other list, `restored_files` (308 entries), is an inventory
  of the restoration of 2026-10-04 that no script or test reads. Eight internal notes whose hash appears only in that
  inventory are left out (`excluded_although_hash_recorded` in the manifest); none of them is a `runtime_files` source.
