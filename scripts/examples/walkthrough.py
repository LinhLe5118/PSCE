"""Walk through the pipeline on one MDP of Test 1, one step at a time.

Every step reads what the previous steps wrote in ``--out``, writes its own output there, prints what went in and what
came out, and compares its result with the committed record of Test 1 for the same MDP. It calls the functions that
produced Test 1; nothing is written inside ``artifacts/``.

    python -m scripts.examples.walkthrough data   --out demo   # generate the MDP, its pilots and training streams
    python -m scripts.examples.walkthrough block1 --out demo   # Block 1: generic statistics of the pilot
    python -m scripts.examples.walkthrough block2 --out demo   # Block 2: sampled-MDP training
    python -m scripts.examples.walkthrough block3 --out demo   # Block 3: lookahead budget
    python -m scripts.examples.walkthrough block4 --out demo   # Block 4: pilot learning curve
    python -m scripts.examples.walkthrough heads  --out demo   # Block 5: forecasting heads, and the Baseline
    python -m scripts.examples.walkthrough gate   --out demo   # Block 6: novelty gate, the final forecast
    python -m scripts.examples.walkthrough label  --out demo   # train BC, CFQI and IQL, apply the 8-of-10 rule
    python -m scripts.examples.walkthrough score  --out demo   # IBS and log loss of each forecast
    python -m scripts.examples.walkthrough all    --out demo   # every step in order

Run ``python -m scripts.restore_frozen_runtime`` once before the first step.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TEST1 = ROOT / "artifacts/oeh_v2_sealed_test_2026-10-14"
SEALED = TEST1 / "internal"
NAMESPACE = "oeh-v2-sealed-test-v1-20261014|internal"  # seed namespace of Block 2 for the internal source of Test 1
LINEAGE = ROOT / "artifacts/week8/m1_matched_ablation_2026-10-13/feature_lineage.csv"
KEYS = ["mdp_id", "policy_family", "algorithm"]
P = [f"p_{i}" for i in range(7)]
CLASSES = ("x1", "x2", "x5", "x10", "x20", "x50", ">x50")
BUDGETS = (1, 2, 5, 10, 20, 50, 100, 200)
LEARNERS = {"behavior_cloning_tabular": "BC", "cfqi_tabular": "CFQI", "iql_tabular": "IQL"}
GROUPS = {1: ("G1",), 2: ("G2", "G3", "G6"), 3: ("G4", "G5"), 4: ("G7", "G8")}
HEADS = {"full": "oeh_final", "robust": "legacy", "baseline": "b2_matched"}  # walkthrough name -> method in Test 1
NAMES = {"oeh_final": "full head", "legacy": "robust head", "b2_matched": "Baseline", "v2": "PSCE"}
# Plain meanings of the Block 4 inputs, read from code/stochastic_features.py, code/oeh_risk_v3.py and code/lcoeh_v4.py.
MEANINGS = {
    "oeh3_log1p_requirement": "log(1 + transitions) at which the action-identification risk meets the target, "
                              "at the planning depth that needs the fewest",
    "oeh3_selected_qvi_fraction": "that planning depth divided by the number of depths tried",
    "oeh3_risk_at_pilot": "action-identification risk left at the pilot size (empirical Bernstein bound)",
    "oeh3_policy_instability": "share of visited states whose greedy action changes when the pilot trajectories are "
                               "split in two halves",
    "lcoeh4_risk_at_pilot": "1 - score of the learner trained on 4/5 of the x10 pilot and scored on the held-out "
                            "fifth (0 = best, 1 = worst action values in that fifth)",
    "lcoeh4_contraction_rate": "power-law rate at which that shortfall shrinks from x2 to x5 to x10",
    "lcoeh4_pessimistic_return": "cross-fitted score at x10 minus 1.645 standard errors, in [0, 1]",
    "lcoeh4_return_se": "standard error of the cross-fitted score over the five folds",
    "lcoeh4_validation_support_mass": "share of the learner's action choices that the held-out fifth has observed",
    "lcoeh4_trajectory_independence_fraction": "independent trajectory groups available for the five folds, / 5",
}
STEPS = ("data", "block1", "block2", "block3", "block4", "heads", "gate", "label", "score")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _setup() -> None:
    from scripts.analysis.run_unseen_validation import archive_imports
    from scripts.analysis import run_oeh_final_120 as R

    archive_imports()
    R._repo_first()


def _title(text: str) -> None:
    print(f"\n=== {text} ===")


def _frozen() -> tuple[dict, int]:
    from scripts.analysis import run_oeh_eighth_cohort_20261014 as E

    frozen = E.load_json(E.COHORT7 / "protocol.json")["oeh_final"]
    return frozen["structure"], int(frozen["requirement_draws"])


def _sealed(name: str, mdp: str) -> pd.DataFrame:
    frame = pd.read_csv(SEALED / name)
    return frame[frame.mdp_id == mdp].reset_index(drop=True)


def _mdp(out: Path) -> str:
    return json.loads((out / "bundle/manifest.json").read_text(encoding="utf-8"))["instances"][0]["instance_id"]


def max_difference(new: pd.DataFrame, old: pd.DataFrame, keys: list[str], columns: list[str]) -> float:
    """Largest absolute difference over ``columns`` after aligning both tables on ``keys``; inf if rows differ."""
    left, right = new.set_index(keys).sort_index(), old.set_index(keys).sort_index()
    if len(left) != len(right) or not left.index.equals(right.index):
        return float("inf")
    a = left[columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    b = right[columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return float("inf")
    both = ~np.isnan(a)
    return float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0


def _report(what: str, difference: float, tolerance: float = 1e-9) -> None:
    verdict = "same as" if difference <= tolerance else "DIFFERENT FROM"
    print(f"check: {what}: {verdict} the committed record of Test 1 (largest difference {difference:.3g})")


def scores(probabilities: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integrated Brier score over the six budgets and seven-class log loss of each case, as in Test 1."""
    p, y = np.asarray(probabilities, float), np.asarray(events, int)
    brier = ((np.cumsum(p, 1)[:, :6] - (y[:, None] <= np.arange(6))) ** 2).mean(1)
    log_loss = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))
    return brier, log_loss


def _lineage(block: int) -> pd.DataFrame:
    frame = pd.read_csv(LINEAGE)
    return frame[frame.block.isin(GROUPS[block])]


def _show_features(frame: pd.DataFrame, block: int, per_learner: bool) -> None:
    lineage = _lineage(block)
    columns = [c for c in lineage.column if c in frame.columns]
    rows = frame if per_learner else frame.drop_duplicates(["mdp_id", "policy_family"])
    meaning = {**dict(zip(lineage.column, lineage.meaning)), **MEANINGS}
    for _, row in rows.iterrows():
        who = f"{row.policy_family}" + (f" / {LEARNERS[row.algorithm]}" if per_learner else "")
        print(f"\n{who}")
        for column in columns:
            print(f"  {column:42s} {row[column]:>10.4g}   {meaning[column]}")


# --------------------------------------------------------------------------- #
# Steps
# --------------------------------------------------------------------------- #

def data(out: Path, mdp: str) -> None:
    """Generate one MDP of Test 1 with its pilot and ten training streams per behavior policy."""
    _title("Data: generate the MDP, the pilots and the training streams")
    bundle = out / "bundle"
    if not (bundle / "manifest.json").exists():
        from scripts.analysis.run_unseen_validation import archive_imports

        _, _, generator, _ = archive_imports()
        from environments.benchmark_environments import BenchmarkSpec

        protocol = json.loads((TEST1 / "protocol.json").read_text(encoding="utf-8"))
        specs = [s for s in protocol["panels"]["internal"]["requested_specs"] if s["instance_id"] == mdp]
        if not specs:
            raise SystemExit(f"{mdp} is not an MDP of the internal source of Test 1")
        generator.SIZE_MULTIPLIERS = BUDGETS
        generator.generate_benchmark_bundle(
            bundle, specs=[BenchmarkSpec(**specs[0])], pilot_seeds=(0,), training_seeds=tuple(range(10)), max_size=None,
            horizon=100, run_mode="test", deviation_reason="walkthrough: one MDP of Test 1",
            pilot_size_multipliers=(2, 5, 10))
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    inst = manifest["instances"][0]
    sa = inst["num_states"] * inst["num_actions"]
    print(f"input : the frozen generator and the Test 1 protocol entry of {inst['instance_id']}")
    print(f"output: {bundle} (manifest.json, data_only_index.json, one .npz buffer per logged stream)")
    print(f"\nMDP {inst['instance_id']}: family {inst['family']}, |S| = {inst['num_states']}, |A| = {inst['num_actions']}, "
          f"|S||A| = {sa}, gamma = {inst['gamma']}, optimal return {inst['optimal_return']:.3f}, "
          f"random return {inst['random_return']:.3f}")
    print(f"a budget xb means b * {sa} transitions; the pilot is x10 = {10 * sa} transitions\n")
    rows = manifest["datasets"]
    for family in sorted({r["policy_family"] for r in rows}):
        pilot = sorted((r for r in rows if r["policy_family"] == family and r["stream"] == "pilot"),
                       key=lambda r: r["size_multiplier"])
        train = [r for r in rows if r["policy_family"] == family and r["stream"] == "training"]
        seeds = len({r["sha256"] for r in train if int(r["size_multiplier"]) == 200})
        print(f"  {family:20s} pilot " + ", ".join(f"x{r['size_multiplier']}: {r['size']}" for r in pilot)
              + f" | training streams: {seeds}, each with prefixes x1 ... x200")
    first = sorted((r for r in rows if r["stream"] == "pilot" and int(r["size_multiplier"]) == 10),
                   key=lambda r: r["policy_family"])[0]
    with np.load(bundle / first["file"], allow_pickle=False) as z:
        frame = pd.DataFrame({k: z[k][: int(first["size"])] for k in ("state", "action", "reward", "next_state", "done")})
    print(f"\nfirst transitions of the x10 pilot of {first['policy_family']}:")
    print(frame.head(6).to_string(index=False))
    pairs = frame.groupby(["state", "action"]).ngroups
    print(f"this pilot has {len(frame)} transitions and visits {pairs} of the {sa} state-action pairs")
    used = _sealed_buffers(inst["instance_id"])
    made = {r["sha256"] for r in rows if r["stream"] == "training"}
    print(f"check: {len(made & used)} of the {len(used)} training buffers used for the labels of Test 1 are byte-identical "
          f"(SHA-256 in outcomes.csv.gz); {len(made - used)} generated buffers are not among them")


def _sealed_buffers(mdp: str) -> set[str]:
    outcomes = pd.read_csv(SEALED / "outcomes.csv.gz", usecols=["mdp_id", "buffer_sha256"])
    return set(outcomes.loc[outcomes.mdp_id == mdp, "buffer_sha256"])


def _features(out: Path, workers: int) -> pd.DataFrame:
    from scripts.analysis import run_oeh_eighth_cohort_20261014 as E

    return E.pilot_features(out / "bundle", out / "pilot_features.csv", workers)


def block1(out: Path, workers: int) -> None:
    _title("Block 1: generic statistics of the pilot")
    print("input : the x10 pilot of each behavior policy (and its x2, x5 prefixes), |S|, |A|")
    print(f"output: {out / 'pilot_features.csv'}, 18 statistics per pilot (the same for the three learners)")
    frame = _features(out, workers)
    _show_features(frame, 1, per_learner=False)
    columns = list(_lineage(1).column)
    _report("Block 1", max_difference(frame, _sealed("pilot_features.csv", _mdp(out)), KEYS, columns))


def block2(out: Path, workers: int) -> None:
    from scripts.analysis import run_oeh_final_120 as R

    _title("Block 2: sampled-MDP training")
    structure, draws = _frozen()
    print("input : the x10 pilot, the learner, the frozen posterior structure "
          f"{structure} and {draws} accepted draws")
    print(f"output: {out / 'oeh_b_groups'}, one JSON per pilot: the posterior, the accepted draws and, per learner, "
          "the class of each draw and the class probabilities")
    R.run_oeh_b(out / "bundle", out / "oeh_b_groups", structure, draws, NAMESPACE, workers, "cpu")
    largest, same_pilot = 0.0, True
    for path in sorted((out / "oeh_b_groups").glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        old = json.loads((SEALED / "oeh_b_groups" / path.name).read_text(encoding="utf-8"))
        same_pilot &= doc["pilot_sha256"] == old["pilot_sha256"]
        print(f"\n{doc['policy_family']}: {doc['sampling'].get('accepted', draws)} draws kept "
              f"of {doc['sampling'].get('proposals', '?')} proposals")
        print("  " + " " * 6 + "".join(f"{c:>7s}" for c in CLASSES))
        for name, value in doc["learners"].items():
            print(f"  {LEARNERS[name]:6s}" + "".join(f"{v:7.3f}" for v in value["probabilities"]))
            largest = max(largest, float(np.abs(np.subtract(value["probabilities"],
                                                            old["learners"][name]["probabilities"])).max()))
    print("\nEach row is the share of sampled MDPs in which the learner first reached the target at that budget "
          "(Krichevsky-Trofimov estimate). It is an input of the heads, not a forecast.")
    print(f"check: the pilots are byte-identical to those of Test 1: {same_pilot}")
    _report("Block 2", largest)


def block3(out: Path, workers: int) -> None:
    from scripts.analysis import run_oeh_final_120 as R

    _title("Block 3: lookahead budget")
    structure, _ = _frozen()
    print("input : the posterior mean model of the x10 pilot")
    print(f"output: {out / 'horizon.csv'}: h_H (log base |A| of the logged transitions needed), its depth, N_k, status")
    frame = R.run_horizon(out / "bundle", out / "horizon.csv", structure, workers, oracle=False)
    frame = pd.read_csv(out / "horizon.csv") if frame is None else frame
    for _, row in frame.sort_values("policy_family").iterrows():
        if row.data_oeh_h_status == "identified":
            print(f"  {row.policy_family:20s} h_H = {row.data_oeh_h:6.3f}  at depth {int(row.data_oeh_h_depth):3d}: "
                  f"N_k = {row.data_oeh_h_requirement:,.0f} logged transitions")
        else:
            print(f"  {row.policy_family:20s} h_H not identified (status {row.data_oeh_h_status})")
    print("h_H = log base |A| of N_k: the fewest logged transitions at which the return lost through wrongly ranked "
          "actions fits within the margin, over the depths whose greedy policy reaches the target. "
          "'degenerate_range' means that the pilot model gives every policy the same value (for example, no reward "
          "observed).")
    old = _sealed("horizon_preoutcome.csv", _mdp(out))
    numeric = [c for c in frame.columns if c not in ("mdp_id", "policy_family") and pd.api.types.is_numeric_dtype(old[c])]
    _report("Block 3", max_difference(frame, old, ["mdp_id", "policy_family"], numeric))


def block4(out: Path, workers: int) -> None:
    _title("Block 4: pilot learning curve")
    print("input : the pilot prefixes x2, x5, x10 and the learner (no fitted model)")
    print(f"output: {out / 'pilot_features.csv'}: action-identification risk (oeh3_*) and the cross-fitted learning "
          "curve of the learner (lcoeh4_*)")
    frame = _features(out, workers)
    _show_features(frame, 4, per_learner=True)
    columns = [c for c in _lineage(4).column if c in frame.columns]
    _report("Block 4", max_difference(frame, _sealed("pilot_features.csv", _mdp(out)), KEYS, columns))


def _query(out: Path, workers: int) -> pd.DataFrame:
    """Blocks 1 to 4 joined into one row per pilot and learner, as the Test 1 runner joins them."""
    path = out / "query.csv.gz"
    if path.exists():
        return pd.read_csv(path)
    from scripts.analysis import run_oeh_eighth_cohort_20261014 as E
    from scripts.analysis import run_oeh_final_120 as R
    from scripts.analysis import oeh_final_forecast as F
    from scripts.analysis.develop_cross_learner_context import with_context
    from scripts.analysis.develop_cohort8_candidates_20261014 import add_fields

    structure, draws = _frozen()
    bundle = out / "bundle"
    R.run_oeh_b(bundle, out / "oeh_b_groups", structure, draws, NAMESPACE, workers, "cpu")
    R.run_horizon(bundle, out / "horizon.csv", structure, workers, oracle=False)
    curve = R.run_curve(bundle, out / "curve.csv", structure, draws, workers)
    published = E.published(bundle, out / "published.csv", workers, None)
    query = _features(out, workers).merge(F.oeh_feature_rows(out / "oeh_b_groups", out / "horizon.csv"), on=KEYS,
                                          validate="one_to_one")
    query = query.merge(R.curve_features(curve), on=KEYS, validate="one_to_one")
    query = query.merge(published, on=["mdp_id", "policy_family"], validate="many_to_one")
    query = add_fields(with_context(query))
    query["panel"] = "primary"
    query = query.sort_values(KEYS).reset_index(drop=True)
    query.to_csv(path, index=False)
    return query


def heads(out: Path, workers: int) -> None:
    from scripts.analysis import oeh_pipeline as OP
    from scripts.analysis import run_oeh_eighth_cohort_20261014 as E

    _title("Block 5: forecasting heads (and the Baseline)")
    query = _query(out, workers)
    sets = E.forecast_sets()
    print(f"input : {out / 'query.csv.gz'} (108 inputs per case from Blocks 1-4) and the meta-training panel of 720 "
          "MDPs with their labels")
    print(f"output: {out / 'heads.csv'}: seven probabilities per case from the full head (108 inputs), the finite-only "
          "head, the robust head (46 inputs: Blocks 1 and 4) and the Baseline (18 inputs: Block 1)")
    _report("the 108 inputs of each case", max_difference(query, _sealed("query_preoutcome.csv.gz", _mdp(out)), KEYS,
                                                          list(sets["oeh_final"])))
    spec = OP.load_spec()
    train = OP.training_panel(spec)
    tables = OP.fit_heads(train, query, workers, out / "work", extra={"baseline": (sets["b2_matched"], False)})
    frames = []
    for name in ("full", "full_finite", "robust", "baseline"):
        frame = query[KEYS].copy()
        frame["head"] = name
        frame[P] = tables[name]
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(out / "heads.csv", index=False)
    _show_forecasts(result.rename(columns={"head": "method"}), {"full": "full head", "robust": "robust head",
                                                                "baseline": "Baseline"})
    sealed = pd.read_csv(SEALED / "predictions_preoutcome.csv")
    for name, method in HEADS.items():
        old = sealed[(sealed.mdp_id == _mdp(out)) & (sealed.method == method)]
        new = result[result["head"] == name]
        _report(NAMES[method], max_difference(new, old, KEYS, P))


def _show_forecasts(frame: pd.DataFrame, names: dict) -> None:
    for (family, learner), group in frame.groupby(["policy_family", "algorithm"]):
        print(f"\n{family + ' / ' + LEARNERS[learner]:30s}" + "".join(f"{c:>7s}" for c in CLASSES))
        for method, name in names.items():
            row = group[group.method == method]
            if len(row):
                print(f"  {name:28s}" + "".join(f"{v:7.3f}" for v in row[P].to_numpy(float)[0]))


def gate(out: Path, workers: int) -> None:
    from scripts.analysis import oeh_pipeline as OP

    _title("Block 6: novelty gate, the final forecast")
    spec = OP.load_spec()
    params = spec["parameters"]
    query = _query(out, workers)
    heads_frame = pd.read_csv(out / "heads.csv")
    tables = {name: heads_frame[heads_frame["head"] == name].sort_values(KEYS)[P].to_numpy(float)
              for name in ("full", "full_finite", "robust")}
    train = OP.training_panel(spec)
    print(f"input : {out / 'heads.csv'}, the distance d of each pilot to the meta-training pilots, and the frozen "
          f"settings lambda_max = {params['lambda_max']}, eps_max = {params['eps_max']}, d0 = {params['d0']}")
    print(f"output: {out / 'forecast.csv'}: the final seven probabilities of each case")
    law, d = OP.final_law(tables, train, query.sort_values(KEYS).reset_index(drop=True), spec)
    result = query.sort_values(KEYS)[KEYS].reset_index(drop=True)
    result[P] = law
    result["distance"] = d
    result.to_csv(out / "forecast.csv", index=False)
    for family, group in result.groupby("policy_family"):
        dist = float(group.distance.iloc[0])
        share = min(1.0, dist / params["d0"])
        print(f"\n{family}: d = {dist:.3f}, weight of the robust head lambda = {params['lambda_max'] * share:.3f}, "
              f"weight of the learner's class frequencies eps = {params['eps_max'] * share:.4f}")
        for _, row in group.iterrows():
            print(f"  {LEARNERS[row.algorithm]:6s}" + "".join(f"{c:>6s} {v:.3f}" for c, v in zip(CLASSES, row[P])))
    sealed = pd.read_csv(SEALED / "predictions_preoutcome.csv")
    old = sealed[(sealed.mdp_id == _mdp(out)) & (sealed.method == "v2")]
    _report("the final forecast", max_difference(result, old, KEYS, P))


def label(out: Path, workers: int) -> None:
    from scripts.analysis.run_unseen_validation import archive_imports
    from scripts.analysis.compare_difficulty import suffix_event
    from scripts.analysis import run_oeh_eighth_cohort_20261014 as E

    _title("Label: train the learners on the training streams")
    print("input : the ten training streams of each behavior policy (never the pilot), at the budgets x1 ... x200")
    print(f"output: {out / 'outcomes.csv.gz'} (normalized return of every run) and {out / 'labels.csv'}")
    _, _, _, seed_index = archive_imports()
    _setup()  # keep this repository's scripts package first for the worker processes
    bundle = out / "bundle"
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    instance = manifest["instances"][0]
    path = out / "outcomes.csv.gz"
    if path.exists():
        outcomes = pd.read_csv(path)
    else:
        records = [{**r, "seed_index": seed_index(r)} for r in manifest["datasets"] if r.get("stream") == "training"]
        tasks = [{"instance": instance, "dataset": str(bundle), "colosseum": None, "kernels": None,
                  "records": sorted((r for r in records if r["policy_family"] == family),
                                    key=lambda x: (x["size_multiplier"], x["seed_index"]))}
                 for family in sorted({r["policy_family"] for r in records})]
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks)))) as pool:
            outcomes = pd.DataFrame([row for rows in pool.map(E._mdp_jobs, tasks) for row in rows])
        outcomes.to_csv(path, index=False)
    counts = outcomes.groupby(["mdp_id", "policy_family", "algorithm", "budget"]).success.sum().unstack("budget")
    counts = counts.reindex(columns=list(BUDGETS))
    labels = counts.reset_index().rename(columns={b: f"successes_x{b}" for b in BUDGETS})
    labels["event"] = [suffix_event(tuple(int(x) for x in r[:6])) for r in counts.to_numpy()]
    labels.to_csv(out / "labels.csv", index=False)
    print(f"\n{len(outcomes)} training runs; successful runs (normalized return >= 0.95) out of 10 at each budget:")
    print(" " * 30 + "".join(f"{'x' + str(b):>6s}" for b in BUDGETS[:6]) + "   label")
    for _, row in labels.iterrows():
        print(f"  {row.policy_family:20s} {LEARNERS[row.algorithm]:6s}"
              + "".join(f"{int(row[f'successes_x{b}']):6d}" for b in BUDGETS[:6]) + f"   {CLASSES[int(row.event)]}")
    print("label = the first budget from which at least 8 of 10 runs succeed at that budget and at every larger one")
    old = pd.read_csv(SEALED / "outcomes.csv.gz")
    old = old[old.mdp_id == _mdp(out)]
    run_keys = ["mdp_id", "policy_family", "algorithm", "budget", "training_seed"]
    _report("the normalized return of every run", max_difference(outcomes, old, run_keys, ["normalized_return"]))
    _report("the labels", max_difference(labels, _sealed("labels.csv", _mdp(out)), KEYS, ["event"]), 0)


def score(out: Path, workers: int) -> None:
    _title("Evaluation: score each forecast against the label")
    print(f"input : {out / 'heads.csv'}, {out / 'forecast.csv'} and {out / 'labels.csv'}")
    print(f"output: {out / 'scores.csv'}: IBS (integrated Brier score over the six budgets) and LL (log loss) per case")
    labels = pd.read_csv(out / "labels.csv")[KEYS + ["event"]]
    heads_frame = pd.read_csv(out / "heads.csv")
    frames = [pd.read_csv(out / "forecast.csv").assign(method="v2")]
    frames += [heads_frame[heads_frame["head"] == name].assign(method=method) for name, method in HEADS.items()]
    merged = pd.concat(frames, ignore_index=True)[KEYS + ["method"] + P].merge(labels, on=KEYS, validate="many_to_one")
    merged["brier"], merged["log_loss"] = scores(merged[P].to_numpy(float), merged.event.to_numpy())
    merged.to_csv(out / "scores.csv", index=False)
    print("\nmean over the cases of this MDP (lower is better):")
    for method in ("v2", "oeh_final", "legacy", "b2_matched"):
        part = merged[merged.method == method]
        print(f"  {NAMES[method]:12s} IBS {part.brier.mean():.4f}   LL {part.log_loss.mean():.4f}")
    old = pd.read_csv(TEST1 / "scored.csv.gz")
    old = old[(old.mdp_id == _mdp(out)) & old.method.isin(list(NAMES))]
    _report("the scores", max_difference(merged, old, KEYS + ["method"], ["brier", "log_loss"]), 1e-7)
    result = json.loads((TEST1 / "result.json").read_text(encoding="utf-8"))
    step = result["steps"]["step1"]
    print("\nOne MDP decides nothing. The registered comparisons average over all MDPs of a test and use bootstrap lower "
          f"bounds. Test 1, step 1 (PSCE against the robust head on the external MDPs): {step['verdict']}")
    for contrast in step["contrasts"]:
        print(f"  {contrast['metric']:8s} mean improvement {contrast['mean_improvement']:.4f}, "
              f"simultaneous 95% lower bound {contrast['simultaneous_lower_95']:.4f}")
    print("Recompute every test with: python -m scripts.reproduce --out reproduce_out")


# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=(*STEPS, "all"))
    parser.add_argument("--out", type=Path, required=True, help="a folder outside artifacts/; steps reuse what it holds")
    parser.add_argument("--mdp", default="v2t_bottleneck_004", help="an MDP of the internal source of Test 1 (data step)")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if out == ROOT / "artifacts" or ROOT / "artifacts" in out.parents:
        parser.error("--out must be outside artifacts/")
    out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(ROOT / "code"), str(ROOT)]
    steps = STEPS if args.step == "all" else (args.step,)
    for step in steps:
        if step != "data" and not (out / "bundle/manifest.json").exists():
            parser.error(f"run the data step first: python -m scripts.examples.walkthrough data --out {args.out}")
        _setup()  # before every step: worker processes must import this repository's scripts package first
        if step == "data":
            data(out, args.mdp)
        else:
            globals()[step](out, args.workers)


if __name__ == "__main__":
    main()
