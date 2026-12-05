# Documentation

- [final/](final/README.md): the method, the data and the three final tests, in detail.
- [protocol/](protocol/README.md): frozen protocol files of the earlier development studies. The frozen data-generation
  runtime is rebuilt from them (`python -m scripts.restore_frozen_runtime`).
- Records that code reads or that a manifest names by hash, kept with their original bytes and language:
  - `week8/T2_PREFIX_FQE_SPEC_2026-10-15.md`, `week8/T3_TABPFN_SPEC_2026-10-15.md`,
    `week8/T4_SIMPLIFIED_CANDIDATES_SPEC_2026-10-15.md`: specifications of three comparators, written before they were
    run;
  - `reassessment/`: the withdrawal ledger of earlier candidates, read by `evaluation/withdrawal.py`;
  - `week2/`: the evaluation protocol and artifact contract that the `evaluation/` package implements;
  - `week6/E1_EXECUTION_IMPLEMENTATION_REVIEW.json`: the implementation review read by `evaluation/e1_access.py`.

Other development notes that some code comments mention (for example `docs/DERIVATIONS.md`, `docs/design/`) are kept
in the Git history of this repository at tag `v1.2`. Generated evidence and run outputs are in
[`../artifacts/`](../artifacts/README.md).
