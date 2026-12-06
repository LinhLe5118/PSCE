"""Per-pilot checkpoints of the sealed folders, stored as one ZIP archive per folder.

Each folder below holds one small JSON file per pilot: the Block 2 checkpoint (posterior, accepted draws and the
learners' results on the sampled MDPs). In this repository the folder is stored as ``<folder>.zip``: the members are
the files of the folder, byte for byte, named by their path inside the folder. ``unpack()`` writes them back to ``<folder>/`` (ignored by git), so every script reads the same paths as when
the files were sealed. It runs inside ``python -m scripts.restore_frozen_runtime`` and before every frozen runner,
and it never overwrites a file that differs from its archive member.

The integrity tests read the members directly (tests/test_sealed_integrity.py): every seal or manifest entry that
names a member, and the digest over all members that each pre-outcome seal records (``oeh_b_groups_sha256``).
"""
from __future__ import annotations

import os
import zipfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]

PACKED = (
    # Test 1, Test 2 and Test 3: Block 2 checkpoints of every pilot, sealed by preoutcome_seal.json
    "artifacts/oeh_v2_sealed_test_2026-10-14/internal/oeh_b_groups",
    "artifacts/oeh_v2_sealed_test_2026-10-14/colosseum2029/oeh_b_groups",
    "artifacts/oeh_v2_sealed_test_2026-10-14/spibb2/oeh_b_groups",
    "artifacts/oeh_v2_sealed_test_2026-10-14/forest/oeh_b_groups",
    "artifacts/oeh_fifth_panel_2026-10-15/frozenlake/oeh_b_groups",
    "artifacts/oeh_fifth_panel_2026-10-15/gambler/oeh_b_groups",
    "artifacts/oeh_panel6_2026-10-15/mdpp/oeh_b_groups",
    "artifacts/oeh_panel6_2026-10-15/labmaze/oeh_b_groups",
    # meta-training cohorts: the checkpoints the heads are fitted on
    "artifacts/oeh_final_development_2026-10-01/groups",
    "artifacts/oeh_final_unseen_120_2026-10-02/oeh_b_groups",
    "artifacts/oeh_confirmatory_unseen_120_2026-10-04/oeh_b_groups",
    # choice of the final method: prior diagnosis per development set
    "artifacts/week8/oeh_v2_development_2026-10-14/prior_diagnosis/cohort8",
    "artifacts/week8/oeh_v2_development_2026-10-14/prior_diagnosis/colosseum2027",
    "artifacts/week8/oeh_v2_development_2026-10-14/prior_diagnosis/spibb",
)


def archive_of(folder: str) -> Path:
    return ROOT / (folder + ".zip")


def _member_parts(name: str) -> tuple[str, ...]:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name or name.endswith("/"):
        raise ValueError(f"Invalid archive member name: {name!r}")
    return path.parts


def members(folder: str) -> Iterator[tuple[str, bytes]]:
    """(repository-relative path, bytes) of every file of a packed folder, in archive order (sorted by name)."""
    with zipfile.ZipFile(archive_of(folder)) as archive:
        for info in archive.infolist():
            yield "/".join((folder, *_member_parts(info.filename))), archive.read(info)  # read() checks the CRC


def unpack(*, check: bool = False, verify_bytes: bool = False) -> dict:
    """Write missing members to their folders. An existing file must have the member's size (and bytes, when
    ``verify_bytes``); ``check`` only verifies and fails on a missing file."""
    written = present = 0
    for folder in PACKED:
        base = ROOT / folder
        with zipfile.ZipFile(archive_of(folder)) as archive:
            for info in archive.infolist():
                target = base.joinpath(*_member_parts(info.filename))
                if target.is_file():
                    same = target.stat().st_size == info.file_size
                    if same and verify_bytes:
                        same = target.read_bytes() == archive.read(info)
                    if not same:
                        raise ValueError(f"Unpacked checkpoint differs from its archive; refusing to overwrite: {target}")
                    present += 1
                elif check:
                    raise FileNotFoundError(f"Checkpoint is not unpacked: {target}")
                else:
                    data = archive.read(info)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    partial = target.with_name(f".{target.name}.{os.getpid()}.partial")
                    partial.write_bytes(data)
                    os.replace(partial, target)  # atomic; parallel workers write identical bytes
                    written += 1
    return {"archives": len(PACKED), "checkpoint_files": written + present, "unpacked_now": written}


if __name__ == "__main__":
    import json

    print(json.dumps(unpack(verify_bytes=True), indent=2))
