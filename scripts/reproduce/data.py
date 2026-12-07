"""Regenerate the data of a final test with the code that produced it, and compare every result with the seals.

    python -m scripts.reproduce.data <source> --out regenerate_out [--steps data,prepare,labels] [--label-mdps 2]

Sources: ``internal``, ``forest``, ``spibb2``, ``colosseum2029`` (Test 1); ``frozenlake``, ``gambler`` (Test 2);
``mdpp``, ``labmaze`` (Test 3). The runner of each test is imported unchanged; only its two output folders are moved
under ``--out``, so nothing is written under ``artifacts/`` or ``datasets/``. Steps, in order:

``data``     the MDPs (kernels) and the logged data: pilots x2, x5, x10 and ten training streams x1 ... x200 per
             behavior policy. Compared with ``dataset_seal.json``: the SHA-256 of every kernel, the instance and
             buffer counts, ``data_only_index.json`` and ``manifest.json`` (both list the SHA-256 of every buffer).
``prepare``  Blocks 1-6 and the registered comparators on the regenerated data, as the runner's ``prepare`` phase.
             Compared with ``preoutcome_seal.json``: every file it records (pilot statistics, lookahead budget,
             learning curve, pilot-only inputs, forecasts) and the digest of the per-pilot checkpoints of Block 2.
``labels``   BC, CFQI and IQL trained on the regenerated streams of the first ``--label-mdps`` MDPs (ten seeds per
             budget) and the 8-of-10 rule, as the runner's ``evaluate`` phase. Compared with the rows of
             ``outcomes.csv.gz`` and ``labels.csv`` of those MDPs. ``--label-mdps 0`` runs every MDP (days of CPU).

A file written on another operating system can differ from the sealed bytes only in its line endings (the sealed
files were written on Windows) or, for ``.gz`` files, in the write time stored in the gzip header; such files are
reported as the same content. ``manifest.json`` also records the machine that generated it (platform, Python, git
commit); it is compared after setting that block to the values of the original machine.

External code needed by some sources (see GUIDE.md, "Generate the data"):
  forest         pymdptoolbox 4.0b3
  spibb2         the SPIBB code at commit 833f32b in tmp/external_spibb
  colosseum2029  a Python 3.9 environment with Colosseum at commit 981b344 (--colosseum-python, --colosseum-src)
  mdpp, labmaze  a Python environment with mdp-playground 1.0.0 and labmaze 1.0.6 (--panel6-python)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNNERS = {"Test 1": "scripts.analysis.run_oeh_v2_sealed_test_20261014",
           "Test 2": "scripts.analysis.run_oeh_fifth_panel_20261015",
           "Test 3": "scripts.analysis.run_oeh_panel6_20261015"}
SOURCES = {"internal": "Test 1", "forest": "Test 1", "spibb2": "Test 1", "colosseum2029": "Test 1",
           "frozenlake": "Test 2", "gambler": "Test 2", "mdpp": "Test 3", "labmaze": "Test 3"}
STEPS = ("data", "prepare", "labels")
# generator_provenance of the machine that generated the sealed data, as the sealed manifests record it. Test 3 was
# generated inside the authors' development checkout, so its manifests also name that checkout's commit.
ORIGINAL_MACHINE = {"git_commit": None, "git_worktree_dirty": None, "python_version": "3.12.7",
                    "python_implementation": "CPython", "platform": "Windows-11-10.0.26200-SP0",
                    "numpy_version": "2.5.1", "scipy_version": "1.18.0"}
ORIGINAL_CHECKOUT = {"Test 3": {"git_commit": "bf1ba9c5d19969434ea14fd8ee176b659d929942", "git_worktree_dirty": True}}
KEYS = ["mdp_id", "policy_family", "algorithm"]
# Fields that hold wall-clock times, left out of the comparisons: the run time of each Block 2 checkpoint, and the
# XGBoost-CF entry of forecast_tuning_preoutcome.json (its fit time per learner).
TIMES = ("runtime_seconds", "xgboost_cf_18")
TOLERANCE = 1e-9  # largest numeric difference counted as the same value (order of floating-point sums)


class Report:
    def __init__(self) -> None:
        self.checks, self.failed = 0, []

    def __call__(self, what: str, ok: bool, detail: str = "") -> None:
        self.checks += 1
        if not ok:
            self.failed.append(what)
        print(f"  {'same' if ok else 'MISMATCH'}: {what}" + (f" ({detail})" if detail else ""), flush=True)


# --------------------------------------------------------------------------- #
# Comparisons
# --------------------------------------------------------------------------- #

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _text(data: bytes, gz: bool) -> bytes:
    return (gzip.decompress(data) if gz else data).replace(b"\r\n", b"\n")


def compare_file(new: Path, digest: str, sealed: Path | None) -> tuple[bool, str]:
    """``new`` against a recorded SHA-256 and, when the bytes differ, against the committed file ``sealed``."""
    if not new.is_file():
        return False, "not written"
    data = new.read_bytes()
    if sha256_bytes(data) == digest:
        return True, "same bytes"
    gz = new.name.endswith(".gz")
    if sealed is not None and sealed.is_file():
        old = sealed.read_bytes()
        if _text(data, gz) == _text(old, gz):
            return True, "same content; " + ("gzip write time" if gz else "line endings") + " differ"
        if new.name.endswith(".json") and _without_times(json.loads(data)) == _without_times(json.loads(old)):
            return True, "same except the recorded run times"
        if new.name.endswith((".csv", ".csv.gz")):
            largest, text = _table_difference(data, old, gz)
            return (largest <= TOLERANCE and text == 0,
                    f"largest numeric difference {largest:.2g}" + (f", {text} other cells differ" if text else ""))
    elif not gz and sha256_bytes(data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")) == digest:
        return True, "same content; line endings differ"
    return False, "different bytes"


def _table_difference(new: bytes, old: bytes, gz: bool) -> tuple[float, int]:
    """Largest absolute difference of the numeric cells, and the number of other cells that differ."""
    a = pd.read_csv(io.BytesIO(gzip.decompress(new) if gz else new))
    b = pd.read_csv(io.BytesIO(gzip.decompress(old) if gz else old))
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return float("inf"), -1
    x = a.apply(pd.to_numeric, errors="coerce").to_numpy(float)
    y = b.apply(pd.to_numeric, errors="coerce").to_numpy(float)
    both = ~np.isnan(x) & ~np.isnan(y)
    text = int(((a.astype(str) != b.astype(str)).to_numpy() & ~both).sum())
    return (float(np.abs(x[both] - y[both]).max()) if both.any() else 0.0), text


def _without_times(doc):
    if isinstance(doc, dict):
        return {k: _without_times(v) for k, v in doc.items() if k not in TIMES}
    if isinstance(doc, list):
        return [_without_times(v) for v in doc]
    return doc


def compare_manifest(path: Path, digest: str, machine: dict | None = None) -> tuple[bool, str]:
    ok, detail = compare_file(path, digest, None)
    if ok:
        return ok, detail
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["generator_provenance"].update(machine or ORIGINAL_MACHINE)
    text = json.dumps(doc, indent=2) + "\n"
    for newline in ("\r\n", "\n"):
        if sha256_bytes(text.replace("\n", newline).encode("utf-8")) == digest:
            return True, "same bytes once generator_provenance holds the original machine (platform, Python, git)"
    return False, "different bytes"


# --------------------------------------------------------------------------- #
# Runners with their output folders moved under --out
# --------------------------------------------------------------------------- #

def runner(source: str, out: Path):
    """Import the runner of ``source`` and point its output folders at ``out``; returns (module, sealed folder)."""
    from scripts.redactions import recorded_sha256

    module = importlib.import_module(RUNNERS[SOURCES[source]])
    sealed = Path(getattr(module, "SEALED_OUTPUT", module.OUTPUT))
    module.SEALED_OUTPUT = sealed
    module.OUTPUT = out / "artifacts" / sealed.name
    module.DATASETS = out / "datasets" / sealed.name
    module.OUTPUT.mkdir(parents=True, exist_ok=True)
    protocol = module.OUTPUT / "protocol.json"
    if not protocol.exists():
        # A protocol published with redacted names keeps its recorded hash in protocol.sha256; the runner compares the
        # file's own hash, so the copy gets the hash of the published bytes once these are checked (REDACTIONS.json).
        if recorded_sha256(sealed / "protocol.json") != (sealed / "protocol.sha256").read_text(encoding="ascii").strip():
            raise SystemExit(f"STOP: {sealed / 'protocol.json'} does not match its recorded hash")
        shutil.copyfile(sealed / "protocol.json", protocol)
        (module.OUTPUT / "protocol.sha256").write_text(sha256_bytes(protocol.read_bytes()) + "\n", encoding="ascii")
    return module, sealed


def _same_record(new, old) -> bool:
    return json.dumps(new, sort_keys=True, default=str) == json.dumps(old, sort_keys=True, default=str)


def check_dataset_seal(module, source: str, sealed: Path, report: Report) -> None:
    new = json.loads((module.OUTPUT / source / "dataset_seal.json").read_text(encoding="utf-8"))
    old = json.loads((sealed / source / "dataset_seal.json").read_text(encoding="utf-8"))
    report("instances and buffers", (new["instances"], new["buffers"]) == (old["instances"], old["buffers"]),
           f"{new['instances']} MDPs, {new['buffers']} buffers")
    kernels_new, kernels_old = new["kernels_sha256"], old["kernels_sha256"]
    if kernels_old:
        wrong = sorted(k for k in kernels_old if kernels_new.get(k) != kernels_old[k])
        report(f"SHA-256 of the {len(kernels_old)} kernels", not wrong and set(kernels_new) == set(kernels_old),
               f"{len(wrong)} differ: {wrong[:3]}" if wrong else "")
    dataset = module.DATASETS / source
    for key, digest in old["sha256"].items():
        name = key.rsplit("/", 1)[-1]
        if name == "manifest.json":
            machine = {**ORIGINAL_MACHINE, **ORIGINAL_CHECKOUT.get(SOURCES[source], {})}
            ok, detail = compare_manifest(dataset / name, digest, machine)
        else:
            ok, detail = compare_file(dataset / name, digest, None)
        report(name, ok, detail)
    files = {"selection_sha256": "selection.csv", "export_meta_sha256": "export_meta.json"}  # Test 3
    for key in sorted(set(old) - {"protocol_sha256", "sealed_at_utc", "instances", "buffers", "kernels_sha256", "sha256"}):
        if key in files:
            ok, detail = compare_file(module.OUTPUT / source / files[key], old[key], sealed / source / files[key])
            report(files[key], ok, detail)
        else:
            report(f"dataset_seal.json: {key}", _same_record(new.get(key), old[key]))


# --------------------------------------------------------------------------- #
# Step: data
# --------------------------------------------------------------------------- #

def data(source: str, out: Path, args, report: Report) -> None:
    module, sealed = runner(source, out)
    target = module.OUTPUT / source
    if not (target / "dataset_seal.json").exists():
        started = time.perf_counter()
        if SOURCES[source] == "Test 1" and source != "colosseum2029":
            module.generate(source, args.workers)
        elif source == "colosseum2029":
            _colosseum(module, sealed, out, args, report)
        elif SOURCES[source] == "Test 2":
            module.generate(source, module.protocol(), module.DATASETS / source, target)
        else:
            _panel6(module, source, sealed, out, args, report)
        print(f"  generated in {time.perf_counter() - started:.0f} s", flush=True)
    check_dataset_seal(module, source, sealed, report)


def _colosseum(module, sealed: Path, out: Path, args, report: Report) -> None:
    """The runner's colosseum2029 branch, with the exporter run on the recorded candidates (``--only``).

    On the original machine the exporter drew candidates in the authors' sampler order and skipped kernels of
    earlier panels; ``colosseum_candidates.json`` records the result. ``--only`` rebuilds exactly those kernels from
    the same sampler draws, so the earlier panels are not needed.
    """
    from collections import defaultdict as dd

    E = module.E
    if not args.colosseum_python or not args.colosseum_src:
        raise SystemExit("STOP: colosseum2029 needs --colosseum-python and --colosseum-src (Colosseum at commit 981b344)")
    spec_doc = module.protocol()["panels"]["colosseum2029"]
    target = module.OUTPUT / "colosseum2029"
    recorded = json.loads((sealed / "colosseum2029/colosseum_candidates.json").read_text(encoding="utf-8"))
    cand = [r for r in recorded["index"] if r["status"] == "candidate"]
    export = out / "colosseum_export"
    export.mkdir(parents=True, exist_ok=True)
    (export / "ids.txt").write_text("\n".join(r["mdp_id"] for r in cand) + "\n", encoding="utf-8")
    subprocess.run([str(args.colosseum_python), str(ROOT / "benchmarks/colosseum/driver/colosseum_export_fast.py"),
                    "--src", str(args.colosseum_src), "--out", str(export), "--prefix", recorded["prefix"],
                    "--seed", str(recorded["sampler_seed"]), "--draws", str(recorded["draws_per_family"]),
                    "--cap", str(recorded["max_per_family"]), "--only", str(export / "ids.txt")], check=True)
    rebuilt = {r["mdp_id"]: r for r in json.loads((export / "candidates.json").read_text(encoding="utf-8"))["index"]
               if r.get("status") == "candidate"}
    wrong = [r["mdp_id"] for r in cand if not _same_record({k: rebuilt.get(r["mdp_id"], {}).get(k) for k in r}, r)]
    report(f"colosseum_candidates.json: {len(cand)} kernels rebuilt from their sampler draws", not wrong,
           f"{len(wrong)} differ: {wrong[:3]}" if wrong else "")
    kernels = target / "kernels"
    kernels.mkdir(parents=True, exist_ok=True)
    for r in cand:
        shutil.copyfile(export / f"{r['mdp_id']}.npz", kernels / f"{r['mdp_id']}.npz")
    shutil.copyfile(sealed / "colosseum2029/colosseum_candidates.json", target / "colosseum_candidates.json")
    from scripts.analysis.run_unseen_validation import archive_imports
    archive_imports()
    from environments.benchmark_environments import BenchmarkSpec, DYNAMIC_RANGE_THRESHOLD
    from environments.tabular_environments import TabularMDP
    from exact_solver import passes_dynamic_range_filter
    registry, specs, selection, counts = {}, [], [], dd(int)
    for r in cand:  # unchanged from the runner: the first 18 passing kernels per family in sampler order
        mdp = E.colosseum_mdp(str(kernels), r["mdp_id"], TabularMDP)
        keep = bool(passes_dynamic_range_filter(mdp, threshold=DYNAMIC_RANGE_THRESHOLD))
        room = counts[r["family"]] < spec_doc["select_per_family"]
        selection.append({"mdp_id": r["mdp_id"], "family": r["family"], "passes_filter": keep, "kept": keep and room})
        if not (keep and room):
            continue
        spec = BenchmarkSpec(instance_id=r["mdp_id"], split="evaluation", family=f"colosseum_{r['family']}",
                             seed=spec_doc["data_seed_base"] + 1_000 * len(specs), ordinal=len(specs),
                             family_ordinal=counts[r["family"]])
        counts[r["family"]] += 1
        registry[spec.instance_id] = mdp
        specs.append(spec)
    manifest = module._generate("colosseum2029", specs, registry=registry)
    dataset = module.DATASETS / "colosseum2029"
    E.write_json(target / "dataset_seal.json", {
        "protocol_sha256": E.sha256(module.OUTPUT / "protocol.json"), "sealed_at_utc": E.now(),
        "learner_outcomes_observed": 0, "instances": manifest["instance_count"], "buffers": manifest["physical_buffer_count"],
        "kernels_sha256": {p.stem: E.sha256(p) for p in sorted(kernels.glob("*.npz"))},
        "sha256": {p.name: E.sha256(p) for p in (dataset / "manifest.json", dataset / "data_only_index.json")},
        "selection": selection, "family_counts": dict(counts)})


def _panel6(module, panel: str, sealed: Path, out: Path, args, report: Report) -> None:
    """The data part of the runner's ``prepare`` (its ``select`` and ``build_dataset``).

    ``select`` also skips a candidate whose kernel equals one of an earlier panel (reasons ``seen_exact`` and
    ``earlier_panel``). Those kernels are not published, so for these candidates the decision is taken from the
    committed ``selection.csv``; every other column and decision is recomputed, and the whole log is compared. The
    runner's check that no data seed was used by an earlier panel reads the earlier manifests and is not repeated.
    """
    E, F = module.E, module.F
    if args.panel6_python:
        F.VENV_PYTHON = Path(args.panel6_python)
    doc = module.protocol()
    fam = doc["families"][panel]
    target, dataset = module.OUTPUT / panel, module.DATASETS / panel
    raw = out / "panel6_export" / panel
    meta = F.export(fam["candidates_list"], raw, doc["export_verify_steps"])
    bad = [m for m, e in meta["kernels"].items() if "verify" in e and not (
        e["verify"]["support_ok"] and e["verify"]["bonferroni_p"] > 1e-3 and e["verify"]["max_abs_reward_error"] == 0)]
    report("exported kernels agree with the source environment (registered simulation check)", not bad,
           f"{len(bad)} disagree: {bad[:5]}" if bad else "")
    recorded = pd.read_csv(sealed / panel / "selection.csv", keep_default_na=False)
    earlier = dict(zip(recorded.mdp_id, recorded.reason))
    kernels = target / "kernels"
    kernels.mkdir(parents=True, exist_ok=True)
    chosen, log, signatures = [], [], set()
    for c in fam["candidates_list"]:  # unchanged order and rules of the runner's select()
        if len(chosen) == fam["mdps"]:
            break
        T, R, rho = F.load(raw / f"{c['mdp_id']}.npz")
        S, A = R.shape
        sig, fp = F.signature(T, R, rho), F.fingerprint(T, R, rho)
        reason = ("size" if S * A > F.SA_CAP else earlier.get(c["mdp_id"]) if earlier.get(c["mdp_id"]) in
                  ("seen_exact", "earlier_panel") else "duplicate" if sig in signatures else "")
        if not reason:
            np.savez(kernels / f"{c['mdp_id']}.npz", T=T, R=R, rho=rho)
            value, passes = F.dynamic_range(kernels, c["mdp_id"])
            if not passes:
                (kernels / f"{c['mdp_id']}.npz").unlink()
                reason = "dynamic_range"
        log.append({**{k: v for k, v in c.items() if k != "family"}, "states": S, "actions_count": A, "signature": sig,
                    "fingerprint": fp, "selected": not reason, "reason": reason})
        if not reason:
            chosen.append(c["mdp_id"])
            signatures.add(sig)
    skipped = sum(r["reason"] in ("seen_exact", "earlier_panel") for r in log)
    print(f"  {len(log)} candidates examined; {skipped} skipped as kernels of earlier panels (decision from the record)",
          flush=True)
    pd.DataFrame(log).to_csv(target / "selection.csv", index=False)
    manifest = module.build_dataset(panel, chosen, kernels, dataset, fam["data_seed_base"], f"OEH panel 6: {panel}")
    E.write_json(target / "export_meta.json", {k: v for k, v in meta.items() if k != "kernels"} |
                 {"kernels": {m: {k: v for k, v in e.items() if k != "source"} for m, e in meta["kernels"].items()}})
    E.write_json(target / "dataset_seal.json", {
        "protocol_sha256": E.sha256(module.OUTPUT / "protocol.json"), "sealed_at_utc": E.now(), "learner_outcomes_observed": 0,
        "instances": manifest["instance_count"], "buffers": manifest["physical_buffer_count"],
        "selection_sha256": E.sha256(target / "selection.csv"), "export_meta_sha256": E.sha256(target / "export_meta.json"),
        "kernels_sha256": {p.stem: E.sha256(p) for p in sorted(kernels.glob("*.npz"))},
        "sha256": {p.name: E.sha256(p) for p in (dataset / "manifest.json", dataset / "data_only_index.json")}})


# --------------------------------------------------------------------------- #
# Step: prepare (Blocks 1-6)
# --------------------------------------------------------------------------- #

def prepare(source: str, out: Path, args, report: Report) -> None:
    from scripts.packed_artifacts import members

    module, sealed = runner(source, out)
    target = module.OUTPUT / source
    if not (target / "dataset_seal.json").exists():
        raise SystemExit("STOP: run the data step first")
    if not (target / "preoutcome_seal.json").exists():
        started = time.perf_counter()
        module.prepare(source, args.workers)
        print(f"  Blocks 1-6 in {time.perf_counter() - started:.0f} s", flush=True)
    seal = json.loads((sealed / source / "preoutcome_seal.json").read_text(encoding="utf-8"))
    for name, digest in seal["artifact_sha256"].items():
        ok, detail = compare_file(target / name, digest, sealed / source / name)
        report(name, ok, detail)
    # Each checkpoint records its own run time, so a new run cannot meet the digest of the seal; the files are compared
    # one by one with the sealed ones (whose digest tests/test_sealed_integrity.py checks), without that field.
    groups = sorted((target / "oeh_b_groups").glob("*.json"))
    folder = f"artifacts/{sealed.name}/{source}/oeh_b_groups"
    sealed_files = {path.rsplit("/", 1)[1]: data for path, data in members(folder)}
    differ = [p.name for p in groups if p.name not in sealed_files or _without_times(json.loads(p.read_bytes()))
              != _without_times(json.loads(sealed_files[p.name]))]
    report(f"Block 2 checkpoints: {len(groups)} files", len(groups) == seal["oeh_b_groups"] == len(sealed_files)
           and not differ, "same except the recorded run times" if not differ else f"{len(differ)} differ: {differ[:3]}")


# --------------------------------------------------------------------------- #
# Step: labels
# --------------------------------------------------------------------------- #

def labels(source: str, out: Path, args, report: Report) -> None:
    from scripts.analysis.compare_difficulty import suffix_event
    from scripts.analysis.run_unseen_validation import archive_imports
    from scripts.analysis import run_oeh_final_120 as R

    module, sealed = runner(source, out)
    E = module.E
    target, dataset = module.OUTPUT / source, module.DATASETS / source
    if not (dataset / "manifest.json").exists():
        raise SystemExit("STOP: run the data step first")
    _, _, _, seed_index = archive_imports()
    R._repo_first()
    manifest = E.load_json(dataset / "manifest.json")
    instances = {i["instance_id"]: i for i in manifest["instances"]}
    by_mdp = defaultdict(list)
    for row in manifest["datasets"]:
        if row.get("stream") == "training":
            by_mdp[row["instance_id"]].append({**row, "seed_index": seed_index(row)})
    chosen = sorted(by_mdp)[: args.label_mdps or None]
    worker = E._mdp_jobs
    if SOURCES[source] == "Test 1":  # as the Test 1 runner's evaluate
        kernels, kind = module._loader_kind(source)
        colosseum = kernels if kind == "colosseum" else None
        worker = module.S._mdp_jobs if kind == "spibb" else E._mdp_jobs
    else:  # as the Test 2 and Test 3 runners
        kernels = colosseum = str(target / "kernels")
    tasks = [{"instance": instances[m], "dataset": str(dataset), "colosseum": colosseum, "kernels": kernels,
              "records": sorted(by_mdp[m], key=lambda x: (x["policy_family"], x["size_multiplier"], x["seed_index"]))}
             for m in chosen]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(tasks)))) as pool:
        outcomes = pd.DataFrame([row for result in pool.map(worker, tasks) for row in result])
    print(f"  {len(outcomes)} training runs on {len(chosen)} MDPs in {time.perf_counter() - started:.0f} s", flush=True)
    outcomes.to_csv(target / "outcomes_sample.csv.gz", index=False)
    old = pd.read_csv(sealed / source / "outcomes.csv.gz")
    old = old[old.mdp_id.isin(chosen)]
    keys = KEYS + ["budget", "training_seed"]
    merged = outcomes.merge(old, on=keys, how="outer", suffixes=("", "_sealed"), indicator=True, validate="one_to_one")
    report(f"outcomes.csv.gz: the {len(old)} training runs of {len(chosen)} MDPs", (merged._merge == "both").all(),
           f"{int((merged._merge != 'both').sum())} unmatched")
    both = merged[merged._merge == "both"]
    report("training buffers (SHA-256)", (both.buffer_sha256 == both.buffer_sha256_sealed).all())
    report("success of each run", (both.success.astype(bool) == both.success_sealed.astype(bool)).all(),
           f"largest normalized-return difference {np.abs(both.normalized_return - both.normalized_return_sealed).max():.3g}")
    counts = outcomes.groupby(KEYS + ["budget"]).success.sum().unstack("budget")
    budgets = list(counts.columns)
    new = counts.reset_index()
    new["event"] = [suffix_event(tuple(int(x) for x in r[:6])) for r in counts.to_numpy()]
    new["event_extended"] = [module.extended_event(tuple(int(x) for x in r)) for r in counts.to_numpy()]
    new = new.rename(columns={b: f"successes_x{b}" for b in budgets})
    sealed_labels = pd.read_csv(sealed / source / "labels.csv")
    sealed_labels = sealed_labels[sealed_labels.mdp_id.isin(chosen)]
    columns = [c for c in sealed_labels.columns if c not in KEYS]
    joined = new.merge(sealed_labels, on=KEYS, suffixes=("", "_sealed"), validate="one_to_one")
    same = len(joined) == len(sealed_labels) and all((joined[c] == joined[f"{c}_sealed"]).all() for c in columns)
    report(f"labels.csv: {len(sealed_labels)} labels (successes per budget, event)", same)


# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=list(SOURCES))
    parser.add_argument("--out", type=Path, default=Path("regenerate_out"))
    parser.add_argument("--steps", default="data,prepare", help="comma-separated subset of " + ", ".join(STEPS))
    parser.add_argument("--label-mdps", type=int, default=2, help="MDPs of the labels step (0: all)")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--colosseum-python", type=Path, default=os.environ.get("COLOSSEUM_PYTHON"))
    parser.add_argument("--colosseum-src", type=Path, default=os.environ.get("COLOSSEUM_SRC"))
    parser.add_argument("--panel6-python", type=Path, default=os.environ.get("PANEL6_PYTHON"))
    args = parser.parse_args(argv)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    if set(steps) - set(STEPS):
        parser.error(f"unknown steps: {sorted(set(steps) - set(STEPS))}")
    out = args.out.resolve()
    if (ROOT / "artifacts") in out.parents or (ROOT / "datasets") in out.parents:
        parser.error("the output folder must not be inside artifacts/ or datasets/")
    report = Report()
    for step in STEPS:
        if step in steps:
            print(f"--- {SOURCES[args.source]}, {args.source}: {step}", flush=True)
            {"data": data, "prepare": prepare, "labels": labels}[step](args.source, out, args, report)
    print(f"{args.source}: {report.checks} checks, {len(report.failed)} mismatches" +
          (f" -> STOP: {report.failed}" if report.failed else ""), flush=True)
    raise SystemExit(1 if report.failed else 0)


if __name__ == "__main__":
    main()
