"""Check a PSCE release tree without Git and without running any part of the research pipeline.

    python release/check_release.py <release tree>

Checks, in order:
1. every file listed in RELEASE_MANIFEST.json has its recorded SHA-256, and the tree holds no unlisted file;
2. every artifacts/**/protocol.json matches its protocol.sha256;
3. every resolvable SHA-256 entry of a seal or manifest under artifacts/ matches the file it names (the rule of
   tests/test_sealed_integrity.py: only files under artifacts/ and datasets/ are resolved, taken from the tree
   instead of `git ls-files`);
4. the new and edited documents named in release/release_rules.json: relative links and anchors resolve inside the
   tree, new documents contain no U+2013 or U+2014 dash, and none contains a local machine path or an e-mail address;
5. every released Markdown file: each relative link or image whose target is not in the tree must be declared in
   `link_exceptions` of release/release_rules.json with the right kind, either `excluded_by_release` (the target is
   an internal note that the manifest lists as excluded) or `absent_in_source` (the target was already missing in
   the source commit); any other missing target is an error, and so is a declared exception that no longer occurs;
6. every source listed in `runtime_files` of config/restored_runtime_manifest.json, which
   scripts/restore_frozen_runtime.py reads to rebuild the frozen runtime, is in the tree with its recorded SHA-256.
Exit status 1 if any check fails. `--emit-undeclared` as a second argument prints the failing links.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

HEX = re.compile(r"^[0-9a-f]{64}$")
LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)\)")
ALL_LINKS = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")  # links and images
LOCAL_PATH = re.compile(r"[A-Za-z]:[\\/](Users|Tools)|/home/[a-z]|/Users/[A-Za-z]")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z.]{2,}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def entries(obj, keys=()):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, str) and HEX.match(value):
                yield keys + (key,), value
            else:
                yield from entries(value, keys + (key,))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from entries(value, keys + (str(i),))


def resolve(root: Path, seal: Path, name: str, files: set[str]) -> str | None:
    for base in (seal.parent, root):
        for candidate in (name, name.removesuffix("_sha256")):
            if "." not in candidate and "/" not in candidate and "\\" not in candidate:
                continue
            path = base / candidate.replace("\\", "/")
            if path.is_file():
                try:
                    rel = path.resolve().relative_to(root).as_posix()
                except ValueError:
                    return None
                if rel in files:
                    return rel
    return None


def slug(heading: str) -> str:
    text = re.sub(r"[`*_]", "", heading.strip().lower())
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def anchors(path: Path) -> set[str]:
    return {slug(m.group(1)) for m in re.finditer(r"^#{1,6}\s+(.+?)\s*$", path.read_text(encoding="utf-8"), re.M)}


def main() -> None:
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    root = Path(sys.argv[1]).resolve()
    manifest = json.loads((root / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
    failures: list[str] = []

    listed = manifest["files"]
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {"RELEASE_MANIFEST.json"}
    failures += [f"1. missing file: {p}" for p in sorted(set(listed) - present)]
    failures += [f"1. unlisted file: {p}" for p in sorted(present - set(listed))]
    for path in sorted(set(listed) & present):
        if sha256(root / path) != listed[path]["sha256"]:
            failures.append(f"1. hash differs: {path}")
    print(f"1. manifest: {len(listed)} files listed, {len(present)} present")

    protocols = sorted(p for p in present if p.startswith("artifacts/") and p.endswith("/protocol.sha256"))
    for rel in protocols:
        recorded = (root / rel).read_text(encoding="ascii").strip()
        if sha256(root / rel.rsplit("/", 1)[0] / "protocol.json") != recorded:
            failures.append(f"2. protocol hash differs: {rel}")
    print(f"2. protocols: {len(protocols)} checked")

    seals = sorted(p for p in present if p.startswith("artifacts/") and p.endswith(".json")
                   and ("seal" in p.rsplit("/", 1)[1] or "manifest" in p.rsplit("/", 1)[1]) and "/oeh_b_groups/" not in p)
    evidence = {p for p in present if p.startswith(("artifacts/", "datasets/"))}  # the test resolves only these
    verified, cache = 0, {}
    for rel in seals:
        seal = root / rel
        for keys, digest in entries(json.loads(seal.read_text(encoding="utf-8"))):
            target = resolve(root, seal, keys[-1], evidence)
            if target is None:
                continue
            cache.setdefault(target, sha256(root / target))
            verified += 1
            if cache[target] != digest:
                failures.append(f"3. sealed file differs: {rel} [{'/'.join(keys)}] -> {target}")
    if verified < 600:
        failures.append(f"3. only {verified} seal entries resolved")
    print(f"3. seals and manifests: {len(seals)} files, {verified} entries verified")

    rules = json.loads((root / "release/release_rules.json").read_text(encoding="utf-8"))
    docs = rules["new_documents"] + rules["edited_documents"]
    links = 0
    for doc in docs:
        path = root / doc
        text = path.read_text(encoding="utf-8")
        if doc in rules["new_documents"]:
            for ch, name in ((chr(0x2013), "U+2013"), (chr(0x2014), "U+2014")):
                if ch in text:
                    failures.append(f"4. {doc} contains {name}")
        if LOCAL_PATH.search(text):
            failures.append(f"4. {doc} contains a local machine path: {LOCAL_PATH.search(text).group(0)}")
        for found in EMAIL.findall(text):
            failures.append(f"4. {doc} contains an e-mail address")
        for target in LINK.findall(text):
            if re.match(r"[a-z]+:", target):
                continue
            links += 1
            file_part, _, anchor = target.partition("#")
            dest = (path.parent / file_part).resolve() if file_part else path
            if not dest.exists():
                failures.append(f"4. {doc}: broken link {target}")
            elif anchor and dest.suffix == ".md" and anchor not in anchors(dest):
                failures.append(f"4. {doc}: missing anchor {target}")
    print(f"4. documents: {len(docs)} checked, {links} relative links")

    # 5. Every released Markdown file: a link whose target is not in the tree is either an error caused by the
    # packaging, or a historical exception declared in release/release_rules.json with its kind, which is checked.
    excluded = {e["path"] for e in manifest["excluded"]}
    tracked = set(listed) | excluded
    declared = {(e["document"], e["target"]): e["kind"] for e in rules.get("link_exceptions", [])}
    seen, counts, undeclared = set(), {"files": 0, "links": 0, "broken": 0}, []
    exceptions = {"excluded_by_release": 0, "absent_in_source": 0}
    for doc in sorted(p for p in present if p.endswith(".md")):
        counts["files"] += 1
        path = root / doc
        for target in ALL_LINKS.findall(path.read_text(encoding="utf-8", errors="replace")):
            if re.match(r"[a-z]+:", target) or target.startswith("#"):
                continue
            counts["links"] += 1
            dest = (path.parent / target.split("#")[0]).resolve()
            try:
                rel = dest.relative_to(root).as_posix()
            except ValueError:
                rel = None
            if dest.exists():
                continue
            counts["broken"] += 1
            if rel is not None and (rel in excluded or any(p.startswith(rel.rstrip("/") + "/") for p in excluded)):
                kind = "excluded_by_release"
            elif rel is None or (rel not in tracked and not any(p.startswith(rel.rstrip("/") + "/") for p in tracked)):
                kind = "absent_in_source"
            else:
                kind = "unexpected"
            key = (doc, target)
            seen.add(key)
            if doc in docs or declared.get(key) != kind:
                undeclared.append({"document": doc, "target": target, "kind": kind})
                failures.append(f"5. {doc}: {'packaging error' if kind == 'excluded_by_release' else 'undeclared'} "
                                f"broken link ({kind}) {target}")
            else:
                exceptions[kind] += 1
    for key in sorted(set(declared) - seen):
        failures.append(f"5. declared link exception no longer occurs: {key[0]} -> {key[1]}")
    print(f"5. all Markdown: {counts['files']} files, {counts['links']} relative links, {counts['broken']} not in the tree: "
          f"{exceptions['excluded_by_release']} declared exceptions to internal notes left out of the release, "
          f"{exceptions['absent_in_source']} declared exceptions already broken in the source commit, "
          f"{len(undeclared)} errors")
    if "--emit-undeclared" in sys.argv:
        print(json.dumps(undeclared, indent=1, ensure_ascii=False))

    runtime = json.loads((root / "config/restored_runtime_manifest.json").read_text(encoding="utf-8"))["runtime_files"]
    for record in runtime:
        source = record["source"]
        if source not in present:
            failures.append(f"6. frozen runtime source missing: {source}")
        elif sha256(root / source) != record["sha256"]:
            failures.append(f"6. frozen runtime source differs: {source}")
    print(f"6. frozen runtime: {len(runtime)} runtime_files sources checked")

    for line in failures:
        print("FAIL", line)
    print("RESULT", "FAIL" if failures else "PASS")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
