"""Build a clean release tree of the PSCE repository and its manifest.

    python release/build_release.py [--out release/build/psce] [--article-pdf <path to the PDF of record>]

The tree keeps every tracked file of the current commit at its original path, except the files matched by the
exclusion rules of ``release/release_rules.json``. An excluded file is kept anyway when its SHA-256 is recorded in
any file of the tree (a seal, manifest, protocol or record), so every hash pin of the evidence still resolves, and
when it is a source of the frozen runtime (``runtime_files`` of ``config/restored_runtime_manifest.json``, read by
``scripts/restore_frozen_runtime.py``). The historical inventory ``restored_files`` of that manifest, which no
script or test reads, does not keep a file.
The builder reads only committed bytes: it refuses a dirty working tree and checks every file against its Git blob.
It never runs any part of the research pipeline, and it writes only inside ``--out``, which must not exist yet.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "release" / "release_rules.json"
HEX = re.compile(rb"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
BINARY = (".gz", ".zip", ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".npz", ".npy", ".pkl", ".parquet", ".docx", ".xlsx",
          ".pptx", ".ckpt", ".tar")
SCAN_LIMIT = 50_000_000


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def matches(path: str, pattern: str) -> bool:
    if pattern.endswith("/**"):
        return path.startswith(pattern[:-2])
    return fnmatch.fnmatchcase(path, pattern)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "release" / "build" / "psce")
    parser.add_argument("--article-pdf", type=Path, help="the PDF of record; only its SHA-256 is recorded")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"STOP: {out} exists; choose a new folder")
    if (ROOT / "artifacts") in out.parents:
        raise SystemExit("STOP: the release tree must not be written inside artifacts/")
    dirty = [line for line in git("status", "--porcelain", "--untracked-files=all").splitlines()
             if not line[3:].startswith("release/build/")]
    if dirty:
        raise SystemExit("STOP: the working tree is not clean:\n" + "\n".join(dirty[:20]))

    rules = json.loads(RULES.read_text(encoding="utf-8"))
    head = git("rev-parse", "HEAD").strip()
    base = git("rev-parse", rules["base_tag"] + "^{commit}").strip()
    staged = {}
    for entry in git("ls-files", "-s", "-z").split("\0"):
        if entry:
            meta, path = entry.split("\t", 1)
            staged[path] = meta.split()[1]

    data, sha = {}, {}
    for path, oid in sorted(staged.items()):
        content = (ROOT / path).read_bytes()
        if blob_id(content) != oid:
            raise SystemExit(f"STOP: {path} differs from its committed blob")
        data[path] = content
        sha[path] = hashlib.sha256(content).hexdigest()

    def rule_of(path: str):
        return next((r for r in rules["exclude"] if matches(path, r["pattern"])), None)

    tokens: dict[str, set[str]] = {}
    for path, content in data.items():
        if len(content) <= SCAN_LIMIT and not path.lower().endswith(BINARY):
            for token in set(HEX.findall(content)):
                tokens.setdefault(token.decode(), set()).add(path)

    inventory = rules["inventory_not_read_by_any_script"]
    records = {inventory["file"]}  # its hashes do not pin a file; its runtime_files sources are kept just below
    runtime = {r["source"] for r in json.loads(data[inventory["file"]])["runtime_files"]}
    included = {p for p in data if rule_of(p) is None}
    kept: dict[str, list[str]] = {}
    for path in sorted(runtime - included):
        included.add(path)
        kept[path] = [inventory["file"] + " (runtime_files)"]
    changed = True
    while changed:  # an excluded file whose hash is recorded in an included file stays, and may pin further files
        changed = False
        for path in sorted(set(data) - included):
            pinned_by = sorted((tokens.get(sha[path], set()) & included) - records)
            if pinned_by:
                included.add(path)
                kept[path] = pinned_by[:5]
                changed = True

    excluded = sorted(set(data) - included)
    recorded_only = {p: sorted(tokens.get(sha[p], set()) & records) for p in excluded if tokens.get(sha[p], set()) & records}
    out.mkdir(parents=True)
    for path in sorted(included):
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data[path])

    article = dict(rules["canonical_article"])
    if args.article_pdf:
        article["sha256"] = hashlib.sha256(args.article_pdf.read_bytes()).hexdigest()
        article["bytes"] = args.article_pdf.stat().st_size
    edits = git("diff", "--name-only", f"{base}..{head}").splitlines()
    manifest = {
        "schema": "psce-release-manifest-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_repository": "https://github.com/LinhLe5118/PSCE",
        "source_commit": head,
        "base": {"tag": rules["base_tag"], "commit": base,
                 "note": "the code, data and sealed evidence are those of release v1.0; v1.1 and v1.2 changed documentation and "
                         "the naming strings of scripts/reproduce/final_tests_doc.py"},
        "canonical_article": article,
        "earlier_manuscript": rules["earlier_manuscript"],
        "release_edits": {p: rules["release_edits"].get(p, "UNDECLARED") for p in edits},
        "excluded": [{"path": p, "reason": rule_of(p)["reason"]} for p in excluded],
        "excluded_although_hash_recorded": [
            {"path": p, "sha256_recorded_only_in": by,
             "why_not_kept": "recorded only in the restored_files inventory, which no script or test reads; "
                             "not a source in runtime_files"}
            for p, by in sorted(recorded_only.items())],
        "inventory_not_read_by_any_script": inventory,
        "kept_although_matched_by_an_exclusion_rule": [
            {"path": p, "rule": rule_of(p)["pattern"], "sha256_recorded_in": by} for p, by in sorted(kept.items())],
        "counts": {"tracked": len(data), "included": len(included), "excluded": len(excluded), "kept_by_hash_pin": len(kept)},
        "files": {p: {"sha256": sha[p], "bytes": len(data[p])} for p in sorted(included)},
    }
    (out / "RELEASE_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    undeclared = [p for p, why in manifest["release_edits"].items() if why == "UNDECLARED"]
    print(json.dumps({"out": str(out), **manifest["counts"], "release_edits": len(edits), "undeclared_edits": undeclared}))
    if undeclared:
        sys.exit(1)


if __name__ == "__main__":
    main()
