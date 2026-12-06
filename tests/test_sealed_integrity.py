"""Sealed artifacts are immutable: every protocol hash and every resolvable file hash recorded in a seal or
manifest under artifacts/ must match the tracked file (sealed files never change).

A seal entry is "resolvable" when its key names a tracked file relative to the seal's directory or to the
repository root. A file inside a per-pilot checkpoint archive (scripts/packed_artifacts.py) is compared through the
archive member, not through the unpacked copy. Files stored through Git LFS are excluded, because a checkout without
LFS holds pointers. A file published with redacted names is compared through its original hash
(scripts/redactions.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from scripts.packed_artifacts import PACKED, archive_of, members
from scripts.redactions import recorded_sha256

ROOT = Path(__file__).resolve().parents[1]
HEX = re.compile(r"^[0-9a-f]{64}$")


def _git(*args: str, stdin: str | None = None) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, input=stdin, capture_output=True, text=True, encoding="utf-8",
                          check=True).stdout


def _tracked() -> set[str]:
    return set(_git("ls-files", "artifacts", "datasets").splitlines())


def _packed() -> dict[str, str]:
    """SHA-256 of every archive member, by repository path."""
    return {path: hashlib.sha256(data).hexdigest() for folder in PACKED for path, data in members(folder)}


def _lfs(paths: list[str]) -> set[str]:
    out = _git("check-attr", "--stdin", "filter", stdin="\n".join(paths) + "\n")
    return {line.split(": filter: ")[0] for line in out.splitlines() if line.endswith(": filter: lfs")}


def _entries(obj, path=()):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, str) and HEX.match(value):
                yield path + (key,), value
            else:
                yield from _entries(value, path + (key,))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from _entries(value, path + (str(i),))


def _resolve(seal: Path, name: str, tracked: set[str], packed: dict[str, str] | None = None) -> str | None:
    packed = packed or {}
    for base in (seal.parent, ROOT):
        for candidate in (name, name.removesuffix("_sha256")):
            if "." not in candidate and "/" not in candidate and "\\" not in candidate:
                continue
            path = Path(os.path.normpath(base / candidate.replace("\\", "/")))
            try:
                rel = path.relative_to(ROOT).as_posix()
            except ValueError:
                continue
            if rel in packed or (rel in tracked and path.is_file()):
                return rel
    return None


def _seals(tracked: set[str]) -> list[str]:
    return sorted(t for t in tracked if t.startswith("artifacts/") and t.endswith(".json")
                  and ("seal" in t.rsplit("/", 1)[1] or "manifest" in t.rsplit("/", 1)[1]))


def test_every_frozen_protocol_matches_its_recorded_hash():
    tracked = _tracked()
    checked = 0
    for rel in sorted(t for t in tracked if t.endswith("/protocol.sha256")):
        directory = ROOT / rel.rsplit("/", 1)[0]
        recorded = (ROOT / rel).read_text(encoding="ascii").strip()
        assert recorded_sha256(directory / "protocol.json") == recorded, rel
        checked += 1
    # 3 final tests, the 8 meta-training cohorts with a frozen protocol, and the eighth cohort and SPIBB panel whose
    # labels chose the final method; the other development panels are kept by the authors (15 protocols).
    assert checked >= 13


def test_every_resolvable_seal_and_manifest_entry_matches():
    tracked, packed = _tracked(), _packed()
    references: list[tuple[str, str, str, str]] = []
    for rel in _seals(tracked):
        seal = ROOT / rel
        doc = json.loads(seal.read_text(encoding="utf-8"))
        for keys, digest in _entries(doc):
            target = _resolve(seal, keys[-1], tracked, packed)
            if target is not None:
                references.append((rel, "/".join(keys), target, digest))
    lfs = _lfs(sorted({r[2] for r in references if r[2] not in packed}))
    mismatches, verified, cache = [], 0, {}
    for rel, key, target, digest in references:
        if target in lfs:
            continue
        if target not in cache:
            cache[target] = packed[target] if target in packed else recorded_sha256(ROOT / target)
        verified += 1
        if cache[target] != digest:
            mismatches.append(f"{rel} [{key}] -> {target}")
    assert verified >= 298, verified  # entries that resolve in this tree; the full archive resolves more than 600
    assert not mismatches, "sealed files changed:\n" + "\n".join(mismatches)


def test_checkpoint_archives_give_the_digests_sealed_before_the_outcomes():
    """Each pre-outcome seal of a final test records the number of per-pilot checkpoints and the SHA-256 over their
    SHA-256 values in file-name order; the archive members must give both."""
    tracked = _tracked()
    checked = 0
    for rel in _seals(tracked):
        if not rel.endswith("/preoutcome_seal.json"):
            continue
        folder = rel.rsplit("/", 1)[0] + "/oeh_b_groups"
        seal = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        if "oeh_b_groups_sha256" not in seal or folder not in PACKED:
            continue  # development sets whose checkpoints the authors keep
        digests = [hashlib.sha256(data).hexdigest() for _, data in sorted(members(folder))]
        assert len(digests) == seal["oeh_b_groups"], rel
        assert hashlib.sha256("".join(digests).encode()).hexdigest() == seal["oeh_b_groups_sha256"], rel
        checked += 1
    assert checked == 8  # Test 1: four sources, Test 2: two, Test 3: two


def test_every_archive_is_tracked_and_replaces_its_folder():
    tracked = set(_git("ls-files").splitlines())
    for folder in PACKED:
        assert archive_of(folder).relative_to(ROOT).as_posix() in tracked, folder
        assert not any(t.startswith(folder + "/") for t in tracked), folder
    assert {t for t in tracked if t.endswith(".zip")} == {archive_of(f).relative_to(ROOT).as_posix() for f in PACKED}
