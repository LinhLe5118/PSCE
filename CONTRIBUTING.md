# Contributing

Keep each change focused and describe the resulting behavior and the checks you ran. Changes need passing CI and one
review before they are merged.

## Code and checks

- Core modules belong in `code/oeh/`; command-line entry points in `scripts/`, run from the repository root with
  `python -m`. Do not add Python scripts at the root.
- A new command needs a test that starts it in a fresh process, plus functional checks.
- A forecast may use only pilot data and public facts. Never pass the true dynamics or held-out labels into it. Keep
  all behavior policies and bootstrap copies of an MDP together in any split.
- Run `python -m scripts.testing.run_full_tests` before proposing a change. The suite must have no skipped tests and
  must meet the 82% branch-coverage threshold.

## Evidence rules

- Sealed files are never modified. `tests/test_sealed_integrity.py` checks every hash recorded in a seal or manifest.
  Files whose bytes are recorded by hash (protocols, seals, archived sources under `artifacts/provenance/`, the
  sources of the frozen runtime) keep their original text, including development identifiers and working notes.
- Every experiment writes to a new dated folder under `artifacts/` with a `manifest.json` (SHA-256 of inputs, outputs
  and scripts).
- A change to the method is a new candidate. It must be registered in a protocol frozen before the data of its test
  exist. Results on data that were already opened are labeled post hoc or exploratory. Negative results are kept.
- The method is called PSCE in the documentation and OEH in the code and records. Historical identifiers in sealed
  files stay unchanged ([GUIDE.md](GUIDE.md#names-in-the-code)).
