"""Per-pilot checkpoint archives (scripts/packed_artifacts.py)."""
from __future__ import annotations

import zipfile

import pytest

from scripts import packed_artifacts as P


def test_archives_are_deterministic_and_their_members_are_unpacked_unchanged():
    total = 0
    for folder in P.PACKED:
        with zipfile.ZipFile(P.archive_of(folder)) as archive:
            infos = archive.infolist()
            names = [i.filename for i in infos]
            assert names == sorted(names) and len(set(names)) == len(names), folder
            assert all(i.date_time == (1980, 1, 1, 0, 0, 0) for i in infos), folder
        for path, data in P.members(folder):
            assert (P.ROOT / path).read_bytes() == data, path
            total += 1
    assert total == 7470
    assert P.unpack(check=True, verify_bytes=True)["checkpoint_files"] == total


def test_member_names_cannot_leave_their_folder():
    for bad in ("../x.json", "/x.json", "a\\b.json", "", "dir/"):
        with pytest.raises(ValueError):
            P._member_parts(bad)


def test_unpack_refuses_to_overwrite_a_changed_checkpoint():
    folder = P.PACKED[0]
    path, data = next(P.members(folder))
    target = P.ROOT / path
    target.write_bytes(data + b" ")
    try:
        with pytest.raises(ValueError, match="refusing to overwrite"):
            P.unpack()
    finally:
        target.write_bytes(data)
    assert P.unpack(check=True, verify_bytes=True)["unpacked_now"] == 0
