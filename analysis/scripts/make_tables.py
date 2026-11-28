"""Generate every manuscript number for the v1.3 rewrite from frozen report/run artifacts.

Inputs (all copied verbatim from the canonical run root):
  ../report_v13/{graph_value_assessment,cross_dataset_summary,compute_costs}.csv
  data/{ranking_metrics_all,budget_metrics_all,policy_selection_all}.csv, data/cohort_manifests.json
Outputs: tables/*.tex, figdata/*.dat, numbers.json   (run from analysis/: python3 scripts/make_tables.py)
"""
import csv, json, os, statistics as st, collections

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(HERE, "..", "report_v13")
DAT = os.path.join(HERE, "data")
os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
os.makedirs(os.path.join(HERE, "figdata"), exist_ok=True)

DS = ["yelpnyc", "yelpchi_restaurant", "yelpchi_hotel"]
DSN = {"yelpnyc": "YelpNYC", "yelpchi_restaurant": "YelpCHI-Restaurant", "yelpchi_hotel": "YelpCHI-Hotel"}
DSS = {"yelpnyc": "NYC", "yelpchi_restaurant": "Restaurant", "yelpchi_hotel": "Hotel"}
MODELS = ["B0", "B1", "B2", "B3", "B4a", "B4b", "B5", "B6", "G1", "G2", "D0"]
MNAME = {"B0": "Random reference", "B1": "TF-IDF logistic (word+char)", "B2": "DeBERTa-v3 (fine-tuned)",
         "B3": "LightGBM, metadata (R, A)", "B4a": "MLP (T, R, A)", "B4b": "LightGBM (T, R, A)",
         "B5": "MLP + neighbor summaries (T, R, A, P)", "B6": "LightGBM + neighbor summaries (T, R, A, P)",
         "G1": "Flat GraphSAGE (T, R, A, E)", "G2": "HGT (T, R, A, E)", "D0": "Text-embedding MLP (T)"}
HEAD_B = ["0.001", "0.005", "0.01", "0.02"]
ALL_B = ["0.001", "0.005", "0.01", "0.02", "0.05", "0.10", "0.20"]
N = {}  # numbers.json


def rd(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def main_run(model, seed):
    return f"{model}.main.CFULL.deterministic.RC-LOO.full.s{seed}"


def f4(x):
    return f"{x:.4f}"


def sgn(x):
    return ("+" if x >= 0 else "$-$") + f"{abs(x):.4f}"


def ci(lo, hi):
    return f"[{float(lo):+.4f}, {float(hi):+.4f}]".replace("-", "$-$")


EVID = {"favors_first": "first", "favors_comparator": "comparator", "uncertain": "uncertain"}

# ---------------- cohort ----------------
cm = json.load(open(os.path.join(DAT, "cohort_manifests.json")))
rows = []
for d in DS:
    c = {(x["split"], x["label_state"]): x["n"] for x in cm[f"{d}/S0/cohort_manifest.json"]["counts"]}
    rec = {}
    for s in ("train", "validation", "test"):
        pos, neg = c[(s, "positive")], c[(s, "negative")]
        rec[s] = (pos + neg, pos, pos / (pos + neg))
    N[f"cohort_{d}"] = {s: {"n": v[0], "pos": v[1], "prev": round(v[2], 4)} for s, v in rec.items()}
    rows.append(f"{DSN[d]} & " + " & ".join(f"{rec[s][0]:,} & {rec[s][1]:,}" for s in ("train", "validation", "test"))
                + f" & {rec['test'][2]:.4f} \\\\")
open(os.path.join(HERE, "tables", "tab_cohort.tex"), "w").write("\n".join(rows) + "\n")

# ---------------- absolute S0 ranking ----------------
rk = [r for r in rd(os.path.join(DAT, "ranking_metrics_all.csv")) if r["split_id"] == "S0"]
idx = {(r["dataset_id"], r["run_or_policy"]): r for r in rk}
abs_ap, abs_auc = {}, {}
for d in DS:
    for m in MODELS:
        aps = [float(idx[(d, main_run(m, s))]["AP"]) for s in range(42, 47)]
        aucs = [float(idx[(d, main_run(m, s))]["ROC_AUC"]) for s in range(42, 47)]
        abs_ap[(d, m)] = (st.mean(aps), st.stdev(aps))
        abs_auc[(d, m)] = (st.mean(aucs), st.stdev(aucs))
        N[f"S0_AP_{d}_{m}"] = [round(st.mean(aps), 4), round(st.stdev(aps), 4)]
        N[f"S0_AUC_{d}_{m}"] = [round(st.mean(aucs), 4), round(st.stdev(aucs), 4)]
rows = []
for m in MODELS:
    cells = []
    for d in DS:
        best = max(abs_ap[(d, x)][0] for x in MODELS)
        mu, sd = abs_ap[(d, m)]
        cell = f"{mu:.4f} $\\pm$ {sd:.4f}"
        cells.append(f"\\textbf{{{cell}}}" if mu == best else cell)
        mu2, sd2 = abs_auc[(d, m)]
        cells.append(f"{mu2:.4f}")
    rows.append(f"{m} & {MNAME[m]} & " + " & ".join(cells) + " \\\\")
open(os.path.join(HERE, "tables", "tab_ranking.tex"), "w").write("\n".join(rows) + "\n")

# ---------------- budgets: mean TP / precision ----------------
bm = [r for r in rd(os.path.join(DAT, "budget_metrics_all.csv")) if r["split_id"] == "S0"]
bidx = {(r["dataset_id"], r["run_or_policy"], r["budget"]): r for r in bm}
BUD_MODELS = ["B1", "B2", "B3", "B4b", "B5", "B6", "G1", "G2"]
rows = []
for d in DS:
    first = True
    for b in HEAD_B:
        r0 = bidx[(d, main_run("B6", 42), b)]
        k, pos = int(r0["k"]), int(r0["positives"])
        tps = {m: st.mean(float(bidx[(d, main_run(m, s), b)]["TP"]) for s in range(42, 47)) for m in BUD_MODELS}
        for m in BUD_MODELS:
            N[f"S0_TP_{d}_{m}_{b}"] = round(tps[m], 1)
        N[f"S0_k_{d}_{b}"] = k
        best = max(tps.values())
        cells = [f"\\textbf{{{tps[m]:.1f}}}" if tps[m] == best else f"{tps[m]:.1f}" for m in BUD_MODELS]
        lab = f"\\multirow{{4}}{{*}}{{{DSS[d]}}}" if first else ""
        first = False
        rows.append(f"{lab} & {float(b)*100:g}\\% & {k:,} & {pos:,} & " + " & ".join(cells) + " \\\\")
    rows.append("\\midrule")
open(os.path.join(HERE, "tables", "tab_budget.tex"), "w").write("\n".join(rows[:-1]) + "\n")
for d in DS:  # pgfplots data: mean precision by budget
    with open(os.path.join(HERE, "figdata", f"prec_{d}.dat"), "w") as fh:
        fh.write("budget " + " ".join(BUD_MODELS) + "\n")
        for b in ALL_B:
            vals = [st.mean(float(bidx[(d, main_run(m, s), b)]["precision"]) for s in range(42, 47)) for m in BUD_MODELS]
            fh.write(f"{float(b)*100:g} " + " ".join(f"{v:.5f}" for v in vals) + "\n")

# ---------------- graph-value contrasts ----------------
gva = rd(os.path.join(REP, "graph_value_assessment.csv"))
cds = rd(os.path.join(REP, "cross_dataset_summary.csv"))
CON = [("GRAPH_G1_B5", "G1 $-$ B5"), ("GRAPH_G2_B5", "G2 $-$ B5"), ("GRAPH_G1_B6", "G1 $-$ B6"),
       ("GRAPH_G2_B6", "G2 $-$ B6"), ("GRAPH_POLICY_PREMIUM", "Graph policy $-$ non-graph policy")]
rows = []
for cid, lab in CON:
    cells = []
    for d in DS:
        r = [x for x in gva if x["dataset_id"] == d and x["split_id"] == "S0" and x["contrast_id"] == cid and x["metric"] == "AP"]
        assert len(r) == 1, (cid, d)
        r = r[0]
        md = float(r["mean_difference"])
        N[f"S0AP_{cid}_{d}"] = {"diff": round(md, 4), "lo": round(float(r["crossed_lo"]), 4), "hi": round(float(r["crossed_hi"]), 4), "evidence": r["evidence"]}
        cells.append(f"{sgn(md)} {ci(r['crossed_lo'], r['crossed_hi'])}")
    rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
open(os.path.join(HERE, "tables", "tab_graphvalue_ap.tex"), "w").write("\n".join(rows) + "\n")

rows = []
cnt_total = collections.Counter()
for cid, lab in CON:
    cells = []
    for sp in ("S0", "S1", "S2"):
        c = collections.Counter(x["evidence"] for x in gva if x["contrast_id"] == cid and x["split_id"] == sp)
        cnt_total.update({(cid, k): v for k, v in c.items()})
        cells.append(f"{c['favors_first']} / {c['favors_comparator']} / {c['uncertain']}")
    tot = collections.Counter(x["evidence"] for x in gva if x["contrast_id"] == cid)
    N[f"count_{cid}"] = {"first": tot["favors_first"], "comparator": tot["favors_comparator"], "uncertain": tot["uncertain"], "n": sum(tot.values())}
    rows.append(f"{lab} & " + " & ".join(cells) + f" & {tot['favors_first']} / {tot['favors_comparator']} / {tot['uncertain']} \\\\")
open(os.path.join(HERE, "tables", "tab_evidence_counts.tex"), "w").write("\n".join(rows) + "\n")
N["gva_rows"] = len(gva)

# ---------------- mechanism contrasts (cross_dataset_summary, global queue) ----------------
MECH = [("INFO_RA", "B4a $-$ D0", "adds R, A to T (MLP)"), ("INFO_P", "B5 $-$ B4a", "adds P (MLP)"),
        ("INFO_P_TREE", "B6 $-$ B4b", "adds P (LightGBM)"), ("ARCH", "G2 $-$ G1", "typed vs.\\ flat message passing")]
rows = []
for cid, lab, desc in MECH:
    cells = []
    for d in DS:
        r = [x for x in cds if x["dataset_id"] == d and x["split_id"] == "S0" and x["contrast_id"] == cid and x["metric"] == "AP" and x["scope"] == "global_queue"]
        assert len(r) == 1, (cid, d, len(r))
        r = r[0]
        md = float(r["mean_difference"])
        N[f"S0AP_{cid}_{d}"] = {"diff": round(md, 4), "lo": round(float(r["crossed_lo"]), 4), "hi": round(float(r["crossed_hi"]), 4), "evidence": r["interpretation"]}
        cells.append(f"{sgn(md)} {ci(r['crossed_lo'], r['crossed_hi'])}")
    rows.append(f"{lab} & {desc} & " + " & ".join(cells) + " \\\\")
open(os.path.join(HERE, "tables", "tab_mechanism.tex"), "w").write("\n".join(rows) + "\n")
for cid in ("ARCH", "FUSION_STANDALONE", "FUSION_CONTROL", "POLICY_SWITCH", "GRAPH_G1_N", "GRAPH_G2_N",
            "GRAPH_G1_BESTNONGRAPH", "GRAPH_G2_BESTNONGRAPH", "INFO_P", "INFO_P_TREE", "INFO_RA"):
    c = collections.Counter(x["interpretation"] for x in cds if x["contrast_id"] == cid)
    N[f"count_{cid}"] = dict(c, n=sum(c.values()))
    for sp in ("S0", "S1", "S2"):
        c2 = collections.Counter(x["interpretation"] for x in cds if x["contrast_id"] == cid and x["split_id"] == sp)
        N[f"count_{cid}_{sp}"] = dict(c2, n=sum(c2.values()))

# ---------------- policy selection (non-graph policy, S0, AP objective) ----------------
ps = rd(os.path.join(DAT, "policy_selection_all.csv"))
for d in DS:
    sel = [p["selected_model"] for p in ps if p["dataset_id"] == d and p["split_id"] == "S0" and p["pool_id"] == "nongraph_policy" and p["objective"] == "AP"]
    N[f"nongraph_policy_S0_AP_{d}"] = dict(collections.Counter(sel))
    sel = [p["selected_model"] for p in ps if p["dataset_id"] == d and p["split_id"] == "S0" and p["pool_id"] == "best_standalone" and p["objective"] == "AP"]
    N[f"best_standalone_S0_AP_{d}"] = dict(collections.Counter(sel))

# ---------------- Hotel B2 validation AP (compute_costs) ----------------
for d in DS:
    vals = {}
    with open(os.path.join(REP, "compute_costs.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["dataset_id"] == d and r["split_id"] == "S0" and r["run_id"].startswith("B2.main.CFULL") and r["status"] == "completed":
                vals[r["seed"]] = round(float(r["val_AP"]), 5)
    N[f"B2_valAP_S0_{d}"] = vals

json.dump(N, open(os.path.join(HERE, "numbers.json"), "w"), indent=1, sort_keys=True)
print("tables:", sorted(os.listdir(os.path.join(HERE, "tables"))), "numbers:", len(N))
