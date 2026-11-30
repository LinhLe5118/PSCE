# Building and checking the release tree

The Git repository is the archive: its history, the earlier draft in `paper/` and the development records stay as
they are, except that a few index pages (`docs/README.md`, `docs/week8/README.md`, `paper/README.md`,
`benchmarks/colosseum/README.md`) no longer link to internal notes left out of the release. The release tree is a copy of one commit for readers of the article. It keeps every tracked file at its
original path, so imports, runner paths and evidence hashes keep working, and it leaves out only the internal files
matched by the rules in [release_rules.json](release_rules.json).

## Build

From the repository root, on a clean working tree, into a folder that does not exist yet:

```shell
python release/build_release.py --out release/build/<new folder> --article-pdf <path to the manuscript of 25 November 2026>
```

- The builder refuses a dirty working tree and an existing output folder. It checks every file against its Git blob
  and copies the committed bytes.
- An excluded file is kept anyway when its SHA-256 is recorded in a file of the tree that a check reads (a seal,
  manifest, protocol, freeze record or the provenance map). Such files are listed under
  `kept_although_matched_by_an_exclusion_rule` in the manifest.
- `config/restored_runtime_manifest.json` has two lists. `runtime_files` (204 sources with their SHA-256) is read by
  `scripts/restore_frozen_runtime.py` to rebuild the frozen runtime; every source in it is kept. `restored_files`
  (308 entries) is an inventory of the restoration of 2026-10-04 that no script or test reads. A hash recorded only
  in that inventory does not keep an excluded file; such files are listed under `excluded_although_hash_recorded`.
- The PDF of record is not copied. Only its SHA-256 and size are recorded, when `--article-pdf` is given.
- `release/build/` and `release/local/` are ignored by Git.

The tree gets a `RELEASE_MANIFEST.json` with the source commit, the base tag (v1.2), the files changed since the
base and why, every excluded file with its reason, and the SHA-256 and size of every file.

## Check

```shell
python release/check_release.py release/build/<folder>
python release/audit_paper_tables.py
```

The checker needs neither Git nor any research dependency. It verifies the manifest hashes, every
`protocol.sha256`, every resolvable entry of the seals and manifests under `artifacts/` (the rule of
`tests/test_sealed_integrity.py`), the dashes, local paths and e-mail addresses of the new and edited documents, and
every relative link of every released Markdown file. A link whose target is not in the tree must be declared in
`link_exceptions` of the rules, with its kind: `excluded_by_release` (an internal note left out of the release) or
`absent_in_source` (already missing in the source commit). Any other missing target fails the check. Last, it
checks that every source of `runtime_files` in `config/restored_runtime_manifest.json` is in the tree with its
recorded SHA-256. The checker does not search the text of the files for internal material; the remaining internal
material is described under "Limits of the cleanup" below.

[PAPER_TABLES_AUDIT.md](PAPER_TABLES_AUDIT.md), written by `audit_paper_tables.py`, compares every value of the
quantitative tables of the article with the committed evidence. That script reads the stored files with pandas and
fits nothing.

Neither program runs any part of the research pipeline. The cross-reference of the article with the repository is in
[SOURCE_CROSSWALK.md](SOURCE_CROSSWALK.md).

## Limits of the cleanup

The internal files that were left out are listed, with reasons, under `excluded` in `RELEASE_MANIFEST.json`. Some
files that remain still contain internal material, such as names of the original machines' folders, references to
the private development repository or notes written for the thesis. Two distributed files name the AI tool used
in an early implementation review: `docs/week6/E1_EXECUTION_IMPLEMENTATION_REVIEW.json`, which the release gate of
`scripts/training/run_week6_e1.py` reads, and `scripts/training/run_week6_e1.py` itself, a source of the frozen runtime
whose SHA-256 is recorded in the access logs of the evidence. Such files stay unchanged for one of three reasons:

- a seal, manifest, protocol or freeze record holds their SHA-256, or a script reads them, so editing them would break
  the verification of the evidence;
- they are code of the frozen runtime or of the runners, which this release does not change;
- they are dated records of the development route that the evidence rules keep, including negative results.
