"""The redaction ledger (REDACTIONS.json) agrees with the published files and with the records of this repository."""
from __future__ import annotations

import re
import subprocess

from scripts import redactions as R

TOKENS = {"[author]", "[supervisor]", "[repository]", "[document]"}
HEX = re.compile(r"\b[0-9a-f]{64}\b")


def test_every_listed_file_is_the_registered_redaction():
    entries = R.entries()
    assert entries, "REDACTIONS.json lists no file"
    for path, entry in entries.items():
        data = (R.ROOT / path).read_bytes()
        assert R.sha256_bytes(data) == entry["redacted_sha256"], path
        assert R.recorded_sha256(R.ROOT / path) == entry["original_sha256"], path
        shift, previous = 0, -1
        for span in entry["spans"]:
            assert span["replacement"] in TOKENS, (path, span)
            assert span["offset"] > previous and span["length"] > 0, (path, span)
            previous = span["offset"] + span["length"] - 1
            token = span["replacement"].encode("utf-8")
            start = span["offset"] + shift
            assert data[start:start + len(token)] == token, (path, span)
            shift += len(token) - span["length"]
        assert len(data) == entry["original_size"] + shift, path


def test_every_original_hash_is_held_by_a_record():
    files = subprocess.run(["git", "ls-files", "-z"], cwd=R.ROOT, capture_output=True, text=True, encoding="utf-8",
                           check=True).stdout.split("\0")
    recorded = set()
    for rel in files:
        if rel.endswith((".json", ".sha256", ".txt", ".py", ".md", ".csv")) and rel not in (
                "REDACTIONS.json", "scripts/redactions.py", "tests/test_redactions.py"):
            recorded.update(HEX.findall((R.ROOT / rel).read_text(encoding="utf-8", errors="ignore")))
    for path, entry in R.entries().items():
        assert entry["original_sha256"] in recorded, path
        assert entry["redacted_sha256"] not in recorded, path


def test_files_not_listed_are_compared_by_their_own_hash():
    readme = R.ROOT / "README.md"
    assert R.recorded_sha256(readme) == R.sha256_bytes(readme.read_bytes())
