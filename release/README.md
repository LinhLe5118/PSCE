# Building and checking the release tree

The Git repository is the archive: its history, the earlier draft in `paper/` and every development record stay as
they are. The release tree is a copy of the current commit for readers of the article. It keeps every tracked file
at its original path, so imports, runner paths and evidence hashes keep working. It leaves out only the internal
files matched by the rules in [release_rules.json](release_rules.json).

## Build

From the repository root, on a clean working tree:

```shell
python release/build_release.py --out release/build/psce --article-pdf <path to the manuscript of 25 November 2026>
```

- The builder refuses a dirty working tree and an existing output folder. It checks every file against its Git blob
  and copies the committed bytes.
- An excluded file is kept anyway when its SHA-256 is recorded in any file of the tree, so no hash pin of the
  evidence is broken. Such files are listed under `kept_although_matched_by_an_exclusion_rule` in the manifest.
- The PDF of record is not copied. Only its SHA-256 and size are recorded, when `--article-pdf` is given.
- `release/build/` is ignored by Git.

The tree gets a `RELEASE_MANIFEST.json` with the source commit, the base tag (v1.2), the files changed since the
base and why, every excluded file with its reason, and the SHA-256 and size of every file.

## Check

```shell
python release/check_release.py release/build/psce
```

The checker needs neither Git nor any research dependency. It verifies the manifest hashes, every
`protocol.sha256`, every resolvable entry of the seals and manifests under `artifacts/` (the rule of
`tests/test_sealed_integrity.py`), and the links, dashes, local paths and e-mail addresses of the new and edited
documents. It also reports how many kept records still mention internal material.

Neither program runs any part of the research pipeline.

The cross-reference of the article with the repository is in [SOURCE_CROSSWALK.md](SOURCE_CROSSWALK.md). The
kept files that still mention internal material, and why each is kept, are listed in
[KEPT_INTERNAL_CONTENT.md](KEPT_INTERNAL_CONTENT.md).
