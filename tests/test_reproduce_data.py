"""Comparisons and output redirection of scripts/reproduce/data.py (the data regeneration is run by hand)."""
from __future__ import annotations

import gzip
import hashlib
import importlib
import json

import pytest

from scripts.reproduce import data as D


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_compare_file_accepts_only_line_endings_and_gzip_time(tmp_path):
    sealed = tmp_path / "sealed.csv"
    sealed.write_bytes(b"a,b\r\n1,2\r\n")
    new = tmp_path / "new.csv"
    new.write_bytes(b"a,b\r\n1,2\r\n")
    assert D.compare_file(new, _digest(sealed.read_bytes()), sealed) == (True, "same bytes")
    new.write_bytes(b"a,b\n1,2\n")
    assert D.compare_file(new, _digest(sealed.read_bytes()), sealed)[0]
    new.write_bytes(b"a,b\n1,3\n")
    ok, detail = D.compare_file(new, _digest(sealed.read_bytes()), sealed)
    assert not ok and "1" in detail
    old_gz, new_gz = tmp_path / "old.csv.gz", tmp_path / "new.csv.gz"
    old_gz.write_bytes(gzip.compress(b"x\r\n1\r\n", mtime=1))
    new_gz.write_bytes(gzip.compress(b"x\n1\n", mtime=2))
    assert D.compare_file(new_gz, _digest(old_gz.read_bytes()), old_gz)[0]
    assert not D.compare_file(tmp_path / "missing.csv", "0" * 64, sealed)[0]


def test_compare_file_ignores_only_run_times_and_float_noise(tmp_path):
    sealed, new = tmp_path / "sealed.json", tmp_path / "new.json"
    sealed.write_text(json.dumps({"p": [0.25], "runtime_seconds": 8.3, "xgboost_cf_18": {"a": 0.2}}))
    new.write_text(json.dumps({"p": [0.25], "runtime_seconds": 15.6, "xgboost_cf_18": {"a": 0.4}}))
    assert D.compare_file(new, _digest(sealed.read_bytes()), sealed) == (True, "same except the recorded run times")
    sealed.write_text(json.dumps({"p": [0.25], "xgboost_cf_18": {"a": 0.2}, "xgboost_cf_108": {"a": 3.1}}))
    new.write_text(json.dumps({"p": [0.25], "xgboost_cf_18": {"a": 0.4}, "xgboost_cf_108": {"a": 2.3}}))
    assert D.compare_file(new, _digest(sealed.read_bytes()), sealed)[0]
    new.write_text(json.dumps({"p": [0.26], "runtime_seconds": 8.3, "xgboost_cf_18": {"a": 0.2}}))
    assert not D.compare_file(new, _digest(sealed.read_bytes()), sealed)[0]
    sealed, new = tmp_path / "sealed.csv", tmp_path / "new.csv"
    sealed.write_text("method,p\nv2,0.1\n")
    new.write_text("method,p\nv2,0.10000000000005\n")
    assert D.compare_file(new, _digest(sealed.read_bytes()), sealed)[0]
    new.write_text("method,p\nv2,0.1000001\n")
    assert not D.compare_file(new, _digest(sealed.read_bytes()), sealed)[0]
    new.write_text("method,p\nv3,0.1\n")
    assert not D.compare_file(new, _digest(sealed.read_bytes()), sealed)[0]


def test_manifest_is_compared_with_the_original_machine_block(tmp_path):
    doc = {"instance_count": 1, "generator_provenance": {**D.ORIGINAL_MACHINE, "source_sha256": "s"}, "datasets": [1.5]}
    digest = _digest((json.dumps(doc, indent=2) + "\n").replace("\n", "\r\n").encode())
    doc["generator_provenance"].update(platform="Linux-6", git_commit="abc", python_version="3.12.9")
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    assert D.compare_manifest(path, digest)[0]
    doc["datasets"] = [2.5]
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    assert not D.compare_manifest(path, digest)[0]


@pytest.mark.parametrize("source", ["gambler", "mdpp", "internal"])
def test_runner_writes_only_under_out(tmp_path, monkeypatch, source):
    module = importlib.import_module(D.RUNNERS[D.SOURCES[source]])
    for name in ("OUTPUT", "DATASETS"):
        monkeypatch.setattr(module, name, getattr(module, name))
    monkeypatch.setattr(module, "SEALED_OUTPUT", module.OUTPUT, raising=False)
    sealed = module.OUTPUT
    moved, sealed_folder = D.runner(source, tmp_path)
    assert sealed_folder == sealed
    assert moved.OUTPUT == tmp_path / "artifacts" / sealed.name and moved.DATASETS == tmp_path / "datasets" / sealed.name
    assert moved.protocol()  # the copied protocol passes the runner's own hash check (redacted names included)
    assert (moved.OUTPUT / "protocol.json").read_bytes() == (sealed / "protocol.json").read_bytes()
