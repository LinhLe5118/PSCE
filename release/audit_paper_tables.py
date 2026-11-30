"""Compare the quantitative tables of the article (manuscript of 25 November 2026) with the committed evidence.

    python release/audit_paper_tables.py [--out release/PAPER_TABLES_AUDIT.md]

Read-only: it reads summary.csv, result.json, scored.csv.gz, labels.csv, feature_lineage.csv, protocol.json and kernel
audit files under artifacts/, recomputes a few averages and the post hoc decision table with numpy and pandas, and writes one
Markdown report. It imports no module of the research pipeline, fits nothing and writes nothing under artifacts/.
The article values below were transcribed from the PDF; each comparison allows half a unit of the printed last digit.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
T1, T2, T3 = ART / "oeh_v2_sealed_test_2026-10-14", ART / "oeh_fifth_panel_2026-10-15", ART / "oeh_panel6_2026-10-15"
TABPFN_T1 = ART / "week8/baseline_tabpfn_t3_2026-10-15/scores_by_panel.csv"
LINEAGE = ART / "week8/m1_matched_ablation_2026-10-13/feature_lineage.csv"
BUDGETS = np.array([1, 2, 5, 10, 20, 50])
P = [f"p_{i}" for i in range(7)]

rows: list[dict] = []


def check(table: str, item: str, printed: str, value: float | None, source: str, decimals: int | None = None):
    if value is None:
        rows.append(dict(table=table, item=item, article=printed, evidence="not found", source=source, ok=False))
        return
    text = printed.replace("%", "").replace(",", "").replace("+", "")
    target = float(text)
    if decimals is None:
        decimals = len(text.split(".")[1]) if "." in text else 0
    ok = abs(value - target) <= 0.5 * 10 ** -decimals + 1e-9
    rows.append(dict(table=table, item=item, article=printed, evidence=f"{value:.{decimals + 2}f}", source=source, ok=ok))


# ---------------------------------------------------------------- Table 2: feature groups (p. 8)
lin = pd.read_csv(LINEAGE)
g = lin.block.value_counts()
src = "artifacts/week8/m1_matched_ablation_2026-10-13/feature_lineage.csv"
check("Table 2", "G1 (Block 1)", "18", g["G1"], src)
check("Table 2", "G2 + G3 + G6 (Block 2)", "38", g["G2"] + g["G3"] + g["G6"], src)
check("Table 2", "G4 + G5 (Block 3)", "24", g["G4"] + g["G5"], src)
check("Table 2", "G7 + G8 (Block 4)", "28", g["G7"] + g["G8"], src)
check("Table 2", "all features (full head)", "108", int(lin.in_oeh_full_108.sum()), src)
check("Section 4.6", "robust head: Blocks 1 and 4", "46", g["G1"] + g["G7"] + g["G8"], src)

# ---------------------------------------------------------------- Table 3: registered comparisons (p. 17)
r1 = json.loads((T1 / "result.json").read_text(encoding="utf-8"))["steps"]
r2 = json.loads((T2 / "result.json").read_text(encoding="utf-8"))["gate"]
r3 = json.loads((T3 / "result.json").read_text(encoding="utf-8"))


def contrast(step, baseline, group, metric):
    return next(c for c in r1[step]["contrasts"] if c["baseline"] == baseline and c["group"] == group and c["metric"] == metric)


s = "artifacts/oeh_v2_sealed_test_2026-10-14/result.json"
for metric, d, lb in (("brier", "0.0171", "+0.0107"), ("log_loss", "0.0597", "+0.0344")):
    c = contrast("step1", "legacy", "external", metric)
    check("Table 3", f"T1 step 1, robust head, {metric}, difference", d, c["mean_improvement"], s)
    check("Table 3", f"T1 step 1, robust head, {metric}, LB", lb, c["simultaneous_lower_95"], s)
for metric, lb in (("brier", "+0.0003"), ("log_loss", "+0.0045")):
    check("Table 3", f"T1 step 2, full head inside, {metric}, LB", lb,
          contrast("step2", "oeh_final", "internal_noninferiority", metric)["simultaneous_lower_95"], s)
for metric, d, lb in (("brier", "0.0047", "+0.0028"), ("log_loss", "0.0662", "+0.0398")):
    c = contrast("step2", "oeh_final", "external", metric)
    check("Table 3", f"T1 step 2, full head outside, {metric}, difference", d, c["mean_improvement"], s)
    check("Table 3", f"T1 step 2, full head outside, {metric}, LB", lb, c["simultaneous_lower_95"], s)
lbs = [c["simultaneous_lower_95"] for c in r1["step3"]["contrasts"]]
check("Table 3", "T1 step 3, number of LBs", "24", len(lbs), s)
check("Table 3", "T1 step 3, LBs above zero", "24", sum(x > 0 for x in lbs), s)
s = "artifacts/oeh_fifth_panel_2026-10-15/result.json"
for c, d, lb in zip(r2["contrasts"], ("-0.0017", "0.0117"), ("-0.0067", "-0.0196")):
    check("Table 3", f"T2 robust head, {c['metric']}, difference", d, c["mean_improvement"], s)
    check("Table 3", f"T2 robust head, {c['metric']}, LB", lb, c["simultaneous_lower_95"], s)
rows.append(dict(table="Table 3", item="T2 verdict", article="not passed", evidence=r2["verdict"], source=s, ok=r2["verdict"] == "NO-GO"))
s = "artifacts/oeh_panel6_2026-10-15/result.json"
for c, d, lb in zip(r3["gates"]["F1"]["contrasts"], ("0.0315", "0.1034"), ("+0.0247", "+0.0808")):
    check("Table 3", f"T3 F1 prefix/FQE, {c['metric']}, difference", d, c["mean_improvement"], s)
    check("Table 3", f"T3 F1 prefix/FQE, {c['metric']}, LB", lb, c["simultaneous_lower_95"], s)
sum3 = pd.read_csv(T3 / "summary.csv").set_index(["scope", "method"])
for c, pct, lb, col in zip(r3["gates"]["F2"]["contrasts"], ("43.8%", "32.8%"), ("+0.0616", "+0.2025"), ("ibs_ge", "ll_ext")):
    base = sum3.loc[("pooled", "b2_matched"), col]
    check("Table 3", f"T3 F2 Baseline, {c['metric']}, relative difference", pct, 100 * c["mean_improvement"] / base,
          s + " and summary.csv")
    check("Table 3", f"T3 F2 Baseline, {c['metric']}, LB", lb, c["simultaneous_lower_95"], s)
for c, d, lb in zip(r3["registered_estimates"]["F3"]["contrasts"], ("2.61", "7.91"), ("1.29", "6.13")):
    check("Table 3", f"T3 F3 regret vs {c['comparator']}, difference", d, c["mean_improvement"], s)
    check("Table 3", f"T3 F3 regret vs {c['comparator']}, LB", lb, c["simultaneous_lower_95"], s)
for f in ("F1", "F2"):
    rows.append(dict(table="Table 3", item=f"T3 {f} verdict", article="passed", evidence=r3["gates"][f]["verdict"], source=s,
                     ok=r3["gates"][f]["verdict"] == "GO"))

# ---------------------------------------------------------------- Table 4: Test 1 (p. 18)
T4 = {  # method: internal, Colosseum, SPIBB, forest, pooled external (IBS / LL)
    "v2": ".0476/.562 .1080/.833 .0189/.358 .1097/.790 .0662/.599",
    "oeh_final": ".0475/.563 .1153/.951 .0188/.352 .1216/.941 .0709/.665",
    "legacy": ".0497/.579 .1154/.873 .0190/.354 .1794/1.022 .0832/.659",
    "tabpfn_v2": ".0485/.559 .1448/.990 .0266/.425 .2251/1.091 .1057/.744",
    "b2_matched": ".0565/.613 .1407/.989 .0252/.420 .2370/1.285 .1063/.782",
    "xgboost_cf_18": ".0596/1.122 .1436/1.256 .0277/.457 .2535/1.447 .1118/.918",
    "cb_only": ".0917/.804 .1409/1.102 .0612/.658 .2085/1.548 .1174/.986",
    "lce_raw": ".1080/1.197 .1891/1.380 .0269/.523 .1096/.760 .0955/.844",
    "b2_plus_cb": ".0560/.607 .1375/.984 .0224/.391 .2108/1.164 .0984/.741",
    "b2_plus_lce": ".0544/.597 .1396/.995 .0249/.400 .1299/.865 .0832/.686",
}
PANELS1 = ("internal", "colosseum2029", "spibb2", "forest")
MDPS1 = {"colosseum2029": 72, "spibb2": 108, "forest": 48}
s1 = pd.read_csv(T1 / "summary.csv")
tab = pd.read_csv(TABPFN_T1).set_index(["source_panel", "canonical"])
for method, cells in T4.items():
    for col, cell in zip((*PANELS1, "pooled external"), cells.split()):
        ibs, ll = cell.split("/")
        if method == "tabpfn_v2":
            src = "artifacts/week8/baseline_tabpfn_t3_2026-10-15/scores_by_panel.csv"
            if col == "pooled external":
                vals = [sum(MDPS1[p] * tab.loc[(p, "tabpfn_v2"), k] for p in MDPS1) / 228 for k in ("ibs", "ll")]
                src += " (MDP-weighted mean of the three external panels)"
            else:
                vals = [tab.loc[(col, "tabpfn_v2"), k] for k in ("ibs", "ll")]
        else:
            src = "artifacts/oeh_v2_sealed_test_2026-10-14/summary.csv"
            sel = s1[(s1.method == method) & ((s1.scope == "pooled_external") if col == "pooled external"
                                              else ((s1.scope == "panel") & (s1.source_panel == col)))]
            vals = [float(sel.brier.iloc[0]), float(sel.log_loss.iloc[0])] if len(sel) else [None, None]
        check("Table 4", f"{method}, {col}, IBS", ibs, vals[0], src)
        check("Table 4", f"{method}, {col}, LL", ll, vals[1], src)

# ---------------------------------------------------------------- Table 5: Test 2 (p. 18)
T5 = {"oeh": ".0040/.082 .0931/.752 .0486/.417", "oeh_full_head": ".0038/.079 .0951/.795 .0495/.437",
      "robust": ".0105/.154 .0831/.703 .0468/.428", "b2_matched": ".0122/.153 .0958/.797 .0540/.475",
      "lce_raw": ".0007/.025 .1132/1.174 .0569/.599"}
s2 = pd.read_csv(T2 / "summary.csv").set_index(["scope", "method"])
for method, cells in T5.items():
    for col, cell in zip(("frozenlake", "gambler", "pooled"), cells.split()):
        ibs, ll = cell.split("/")
        check("Table 5", f"{method}, {col}, IBS", ibs, s2.loc[(col, method), "brier"], "artifacts/oeh_fifth_panel_2026-10-15/summary.csv")
        check("Table 5", f"{method}, {col}, LL", ll, s2.loc[(col, method), "log_loss"], "artifacts/oeh_fifth_panel_2026-10-15/summary.csv")

# ---------------------------------------------------------------- Table 6: Test 3 (p. 18)
T6 = {"oeh": ".1176/1.211 .0767/.867 .0915/.475", "oeh_full_head": ".1104/1.151 .0777/.855 .0858/.451",
      "robust": ".1226/1.239 .1053/1.005 .1147/.556", "b2_plus_prefix_fqe": ".1347/1.209 .1024/.969 .1229/.579",
      "tabpfn_v2": ".1563/1.329 .1269/1.072 .1463/.640", "b2_matched": ".1740/1.501 .1326/1.092 .1629/.708",
      "lce_raw": ".0886/1.234 .1294/1.434 .1289/.767"}
tab3 = pd.read_csv(T3 / "tabpfn_descriptive.csv").set_index(["scope", "method"])
for method, cells in T6.items():
    frame, src = (tab3, "artifacts/oeh_panel6_2026-10-15/tabpfn_descriptive.csv") if method == "tabpfn_v2" else \
        (sum3, "artifacts/oeh_panel6_2026-10-15/summary.csv")
    for col, cell, keys in zip(("mdpp", "labmaze", "pooled"), cells.split(), (("ibs", "ll"), ("ibs", "ll"), ("ibs_ge", "ll_ext"))):
        a, b = cell.split("/")
        check("Table 6", f"{method}, {col}, {keys[0]}", a, frame.loc[(col, method), keys[0]], src)
        check("Table 6", f"{method}, {col}, {keys[1]}", b, frame.loc[(col, method), keys[1]], src)

# ---------------------------------------------------------------- Table 7: decisions with the pilot counted (p. 20, post hoc)
scored = []
for test, folder, oeh in (("Test 1", T1, "v2"), ("Test 2", T2, "oeh"), ("Test 3", T3, "oeh")):
    d = pd.read_csv(folder / "scored.csv.gz", usecols=["mdp_id", "policy_family", "algorithm", "method", "source_panel", *P, "event"])
    d = d[d.method.isin([oeh, "b2_matched"])].copy()
    d["who"] = np.where(d.method == oeh, "PSCE", "Baseline")
    d["part"] = test if test != "Test 1" else np.where(d.source_panel == "internal", "Test 1 int.", "Test 1 ext.")
    scored.append(d)
scored = pd.concat(scored, ignore_index=True)


def rule(x: pd.DataFrame, kind: str) -> tuple[float, float]:
    """Mean data per case in multiples of |S||A| (pilot of x10 counted and reused) and % of reachable targets met."""
    e = x.event.to_numpy(int)
    finite = e <= 5
    if kind == "registered":  # smallest budget whose forecast success probability reaches 0.8; skip if none
        ok = np.cumsum(x[P].to_numpy(float), 1)[:, :6] >= 0.8
        chosen = ok.any(1)
        j = np.where(chosen, ok.argmax(1), -1)
        data = np.where(chosen, np.maximum(10, BUDGETS[np.maximum(j, 0)]), 10).astype(float)
        met = chosen & (e <= j)
    elif kind == "cautious":  # collect x50 unless the forecast is at least 90% sure that no budget suffices
        collect = x.p_6.to_numpy() < 0.9
        data, met = np.where(collect, 50.0, 10.0), collect & finite
    else:
        data, met = np.full(len(e), 50.0), finite
    m = pd.DataFrame({"data": data, "met": met, "finite": finite}, dtype=float).groupby(x.mdp_id.to_numpy()).mean()
    return float(m.data.mean()), float(100 * m.met.mean() / m.finite.mean())


T7 = {("Always x50", "PSCE", "always"): "50.0/100 50.0/100 50.0/100 50.0/100",
      ("PSCE, registered", "PSCE", "registered"): "14.0/59 17.4/76 10.4/7 15.3/62",
      ("PSCE, cautious", "PSCE", "cautious"): "27.5/98 28.2/98 18.0/63 30.2/95",
      ("Baseline, registered", "Baseline", "registered"): "14.0/46 15.8/54 11.4/18 13.4/48",
      ("Baseline, cautious", "Baseline", "cautious"): "29.7/99 31.2/98 23.9/79 39.2/95"}
for (label, who, kind), cells in T7.items():
    for part, cell in zip(("Test 1 int.", "Test 1 ext.", "Test 2", "Test 3"), cells.split()):
        data, met = rule(scored[(scored.part == part) & (scored.who == who)], kind)
        a, b = cell.split("/")
        src = "scored.csv.gz of the three tests (recomputed here)"
        check("Table 7", f"{label}, {part}, data", a, data, src)
        check("Table 7", f"{label}, {part}, % met", b + "%", met, src)

# ---------------------------------------------------------------- counts in the text
labels = []
for folder, panels in ((T1, PANELS1), (T2, ("frozenlake", "gambler")), (T3, ("mdpp", "labmaze"))):
    for p in panels:
        labels.append(pd.read_csv(folder / p / "labels.csv").assign(test=folder.name, panel=p))
labels = pd.concat(labels, ignore_index=True)
src = "labels.csv of the eight final-test sources"
check("Section 5.4", "final-test cases", "8,604", len(labels), src)
check("Section 5.4", "final-test MDPs", "660", labels.groupby("test").mdp_id.nunique().sum(), src)
check("Section 5.4", "share up to x10", "24.5%", 100 * (labels.event <= 3).mean(), src)
check("Section 5.4", "share x20 or x50", "7.9%", 100 * labels.event.isin([4, 5]).mean(), src)
check("Section 5.4", "share >x50", "67.5%", 100 * (labels.event == 6).mean(), src)
t1 = labels[labels.test == T1.name]
for alg, pct in (("behavior_cloning_tabular", "91.3%"), ("cfqi_tabular", "40.1%"), ("iql_tabular", "79.1%")):
    check("Section 5.4", f"Test 1 censored share, {alg}", pct, 100 * (t1[t1.algorithm == alg].event == 6).mean(), src)
fl = labels[labels.panel == "frozenlake"]
check("Section 5.4", "FrozenLake cases, all censored", "540", int((fl.event == 6).sum()), src)

# ---------------------------------------------------------------- 2,088 MDPs (p. 3)
# Every labelled set of the route the article describes (Sec. 5.4): meta-training, development and final tests.
T8 = ART / "oeh_eighth_cohort_2026-10-14"
SETS = [
    ("meta-training", "E1", "difficulty_e1_posthoc_2026-09-30/labels.csv"),
    ("meta-training", "validation 60, first", "independent_difficulty_2026-09-30/labels.csv"),
    ("meta-training", "validation 60, second", "oeh_difficulty_confirmation_2026-10-01/labels.csv"),
    ("meta-training", "cohort 1", "oeh_difficulty_unseen_120_2026-10-01/labels.csv"),
    ("meta-training", "cohort 2", "oeh_pooled_successor_unseen_120_2026-10-01/labels.csv"),
    ("meta-training", "cohort 3", "oeh_cross_capacity_unseen_120_2026-10-01/labels.csv"),
    ("meta-training", "cohort 4", "oeh_final_unseen_120_2026-10-02/labels.csv"),
    ("development", "cohort 7", "oeh_confirmatory_unseen_120_2026-10-04/labels.csv"),
    ("development", "cohort 8", "oeh_eighth_cohort_2026-10-14/internal/labels.csv"),
    ("development", "Colosseum, sampler seed 2027", "week8/colosseum_confirm_2026-10-14/colosseum_labels.csv"),
    ("development", "Colosseum, sampler seed 2028", "oeh_eighth_cohort_2026-10-14/colosseum/labels.csv"),
    ("development", "SPIBB", "oeh_spibb_panel_2026-10-14/spibb/labels.csv"),
    ("development", "alternative behavior policies (not adopted)", "oeh_v2_behavior_cohort_2026-10-14/labels.csv"),
] + [("final tests", f"{f.name}/{p}", f"{f.name}/{p}/labels.csv")
     for f, ps in ((T1, PANELS1), (T2, ("frozenlake", "gambler")), (T3, ("mdpp", "labmaze"))) for p in ps]
mdp_sets = [(part, name, rel, set(pd.read_csv(ART / rel, usecols=["mdp_id"]).mdp_id.astype(str))) for part, name, rel in SETS]
src = "labels.csv of the 21 labelled sets listed below"
check("Section 1", "MDPs, all labelled sets", "2,088", sum(len(s) for *_, s in mdp_sets), src)
check("Section 5.4", "development MDPs with alternative behavior policies", "168", len(mdp_sets[12][3]), src)

# Double counting: identical identifiers in two sets, then the kernels or seeds behind them.
shared = [(a[1], b[1], len(a[3] & b[3])) for i, a in enumerate(mdp_sets) for b in mdp_sets[i + 1:] if a[3] & b[3]]
GENERATOR = {name: rel.split("/")[0] for part, name, rel in SETS if not rel.startswith(("week8/", "oeh_spibb"))
             and "colosseum" not in rel and "spibb" not in rel and "forest" not in rel and "/" in rel
             and rel.split("/")[0] not in (T2.name, T3.name)}
def instance_seeds(obj, acc):  # (family, seed) of each requested MDP instance in a protocol
    if isinstance(obj, dict):
        if isinstance(obj.get("seed"), int) and any(k in obj for k in ("instance_id", "mdp_id")):
            acc.add((obj.get("family"), obj["seed"]))
        for v in obj.values():
            instance_seeds(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            instance_seeds(v, acc)
    return acc
SEEDS = {n: instance_seeds(json.loads((ART / d / "protocol.json").read_text(encoding="utf-8")), set()) for n, d in GENERATOR.items()}
FPS = {}
for n, d in GENERATOR.items():
    f = ART / d / "actual_kernel_audit_preoutcome.json"
    if f.exists():
        FPS[n] = set(re.findall(r"[0-9a-f]{64}", json.dumps((lambda a: a.get("actual_kernel_fingerprints", a))(json.loads(f.read_text(encoding="utf-8"))))))
names = list(GENERATOR)
OVERLAP = []
for i, a in enumerate(names):
    for b in names[i + 1:]:
        if SEEDS[a] and SEEDS[b]:
            OVERLAP.append((f"{a} / {b}", "generator (family, seed)", len(SEEDS[a] & SEEDS[b])))
        if a in FPS and b in FPS:
            OVERLAP.append((f"{a} / {b}", "kernel fingerprints", len(FPS[a] & FPS[b])))
NO_SEEDS = [n for n in names if not SEEDS[n]]


def report() -> str:
    out = ["# The article's tables against the committed evidence", "",
           "Generated by `python release/audit_paper_tables.py`. Article: manuscript of 25 November 2026. Each value",
           "printed in the article is compared with the committed file named in the last column, allowing half a unit of",
           "the last printed digit. Table 1 is qualitative and is not compared. Table 7 is post hoc in the article and is",
           "recomputed here from the sealed forecasts and labels with the decision rules stated on pp. 19 and 20.", ""]
    df = pd.DataFrame(rows)
    out += ["| Table | Values compared | Agree | Differ |", "|---|---:|---:|---:|"]
    for t, f in df.groupby("table", sort=False):
        out.append(f"| {t} | {len(f)} | {int(f.ok.sum())} | {int((~f.ok).sum())} |")
    bad = df[~df.ok]
    out += ["", "## Differences", ""]
    out += ["None." if bad.empty else "| Table | Item | Article | Evidence | Source |\n|---|---|---|---|---|"]
    out += [f"| {r.table} | {r.item} | {r.article} | {r.evidence} | `{r.source}` |" for r in bad.itertuples()]
    out += ["", "## The 2,088 MDPs of p. 3", "",
            "The number is the sum, over the labelled sets below, of the distinct `mdp_id` of each set's `labels.csv`.",
            "It includes the deterministic controls of meta-training and the development sets.", "",
            "| Part | Set | MDPs | File under `artifacts/` |", "|---|---|---:|---|"]
    out += [f"| {p} | {n} | {len(s)} | `{rel}` |" for p, n, rel, s in mdp_sets]
    out += ["", "Subtotals (not printed in the article): " + ", ".join(
        f"{part} {sum(len(s) for p, _, _, s in mdp_sets if p == part)}" for part in ("meta-training", "development", "final tests"))
        + f"; total {sum(len(s) for *_, s in mdp_sets)}."]
    out += ["", "Identifiers found in two sets: " + ("; ".join(f"{a} and {b}, {k}" for a, b, k in shared) or "none") + ".",
            "", "Generator sets: every pair was compared on the (family, seed) of each MDP instance requested in its",
            "`protocol.json`, and on the kernel fingerprints of `actual_kernel_audit_preoutcome.json` where both sets have",
            "one. The cohort 7 protocol records that cohorts 4 and 7 reuse readable identifiers while their kernel",
            "fingerprints are disjoint.", "",
            "| Pair | Compared on | Shared |", "|---|---|---:|"]
    out += [f"| {pair} | {what} | {k} |" for pair, what, k in OVERLAP]
    out += ["", "Not checked: " + ", ".join(NO_SEEDS) + " (their protocols record no seed per MDP instance), except by",
            "identifier; and whether the three Colosseum sets, or the two SPIBB sets, share an instance (their",
            "identifiers differ; their kernels were not compared).", ""]
    out += ["", "## All values", "", "| Table | Item | Article | Evidence | Source |", "|---|---|---|---|---|"]
    out += [f"| {r.table} | {r.item} | {r.article} | {r.evidence} | `{r.source}` |" for r in df.itertuples()]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "release" / "PAPER_TABLES_AUDIT.md")
    args = parser.parse_args()
    if ART in args.out.resolve().parents:
        raise SystemExit("STOP: the report must not be written under artifacts/")
    args.out.write_text(report(), encoding="utf-8", newline="\n")
    df = pd.DataFrame(rows)
    print(df.groupby("table", sort=False).ok.agg(["size", "sum"]).to_string())
    print(df[~df.ok].to_string() if (~df.ok).any() else "all values agree")
