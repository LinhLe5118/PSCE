"""Names removed from files whose bytes are recorded by hash (see REDACTIONS.json at the repository root).

Before this repository was published, personal names, the name of the private development repository and the
mentions of the authors' own reports were replaced by neutral tokens (``[author]``, ``[supervisor]``, ``[repository]``,
``[document]``) in a few files whose SHA-256 is recorded in a seal, a protocol hash, a manifest or the frozen-runtime
manifest. Nothing else in those files changed; the records themselves are unchanged.

``REDACTIONS.json`` lists, for every such file, the SHA-256 that the records hold (``original_sha256``), the
SHA-256 of the published file (``redacted_sha256``) and every replaced span (its offset and length in the original
bytes and the token written instead). Applying the spans to the original bytes, which the authors keep, gives the
published bytes.

``recorded_sha256(path)`` is what every integrity check of this repository compares with a recorded hash: the
file's own SHA-256, or, for a published file listed in REDACTIONS.json, the original SHA-256 of that entry. The
lookup is by content, so it also works on copies of a file.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "REDACTIONS.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def entries() -> dict[str, dict]:
    """Published path -> ledger entry."""
    if not LEDGER.exists():
        return {}
    return {entry["path"]: entry for entry in json.loads(LEDGER.read_text(encoding="utf-8"))["files"]}


@lru_cache(maxsize=1)
def _original_by_redacted() -> dict[str, str]:
    return {entry["redacted_sha256"]: entry["original_sha256"] for entry in entries().values()}


def original_by_redacted() -> dict[str, str]:
    """Published SHA-256 -> recorded original SHA-256, for every file listed in REDACTIONS.json."""
    return dict(_original_by_redacted())


def with_recorded_hashes(path: str | Path) -> None:
    """Rewrite a freshly computed output so that it names redacted files by their recorded hashes, as the committed
    outputs do (for example the protocol hash that a rerun analysis writes into result.json)."""
    path = Path(path)
    data = path.read_bytes()
    new = data
    for redacted, original in _original_by_redacted().items():
        new = new.replace(redacted.encode("ascii"), original.encode("ascii"))
    if new != data:
        path.write_bytes(new)


def recorded_sha256_of_bytes(data: bytes) -> str:
    digest = sha256_bytes(data)
    return _original_by_redacted().get(digest, digest)


def recorded_sha256(path: str | Path) -> str:
    """SHA-256 to compare with a recorded hash: the original hash for a listed redacted file, else the file's own."""
    return recorded_sha256_of_bytes(Path(path).read_bytes())
