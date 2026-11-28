#!/usr/bin/env python3
"""Revision v1 numbers: every new manuscript number comes from here.

Inputs (read-only, no refitting):
  ../report_v13/*.csv                        frozen report copy
  per_seed/<ds>/<split>/seed<k>/*            copy of the canonical run root
      <run-root>/production_v13_final_20261127/<ds>/<split>/seed<k>/
      {ranking_metrics,budget_metrics}.csv, selection.json
Output: revision_numbers.json (+ stdout log saved as revision_numbers.txt)
"""
import csv, json, math, collections, statistics, pathlib

csv.field_size_limit(10**9)
HERE = pathlib.Path(__file__).resolve().parent
REP = HERE.parent / "report_v13"
PULL = HERE / "per_seed"
DS = ["yelpnyc", "yelpchi_restaurant", "yelpchi_hotel"]
SEEDS = [42, 43, 44, 45, 46]
BUDGETS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
# validation (n, pos) on S0 from tables/tab_cohort.tex
VAL = {"yelpnyc": (53857, 5532), "yelpchi_restaurant": (118270, 1245), "yelpchi_hotel": (103248, 116)}
out = {}

def run(m, s):
    return f"{m}.main.CFULL.deterministic.RC-LOO.full.s{s}"

def rows(p):
    return list(csv.DictReader(open(p)))

# ---- per-seed test AP and budget TP (S0) ----
AP, TP, PREC = {}, {}, {}
for d in DS:
    for s in SEEDS:
        base = PULL / d / "S0" / f"seed{s}"
        for r in rows(base / "ranking_metrics.csv"):
            if r["scope"] == "global_queue" and r["condition"] == "all":
                AP[(d, s, r["run_or_policy"])] = float(r["AP"])
        for r in rows(base / "budget_metrics.csv"):
            if r["scope"] == "global_queue" and r["condition"] == "all":
                key = (d, s, r["run_or_policy"], float(r["budget"]))
                TP[key] = int(r["TP"]); PREC[key] = float(r["precision"])

def ap(d, s, m): return AP[(d, s, run(m, s))]

# ---- 1. B2 collapse grouping ----
sel = {(d, s): json.load(open(PULL / d / "S0" / f"seed{s}" / "selection.json")) for d in DS for s in SEEDS}
# B2 checkpoint-selection val_AP as recorded in compute_costs.csv (same source as the s4 diagnostics:
# Hotel 0.00126/0.00112/0.00118/0.00112/0.04896). selection.json re-scores exported validation
# scores and differs slightly on NYC (s45 0.10406 vs 0.10384); both reported, grouping identical.
ckpt = {(r["dataset_id"], int(r["seed"])): float(r["val_AP"]) for r in rows(REP / "compute_costs.csv")
        if r["model_id"] == "B2" and r["split_id"] == "S0" and r["phase"] == "final"
        and r["status"] == "completed" and r["run_id"] == run("B2", r["seed"])}
coll = {}
for d in DS:
    n, p = VAL[d]; prev = p / n
    for s in SEEDS:
        v = ckpt[(d, s)]
        gain = (v - prev) / (1 - prev)  # normalized AP gain over the validation positive share
        v2 = sel[(d, s)]["val_AP"]["B2"]
        assert ((v2 - prev) / (1 - prev) < 0.01) == (gain < 0.01)
        coll[(d, s)] = dict(val_AP=v, val_AP_selection_json=v2, val_prev=prev, norm_gain=gain, collapsed=gain < 0.01)
out["b2_collapse"] = {f"{d}/s{s}": v for (d, s), v in coll.items()}
ncoll = sum(v["collapsed"] for v in coll.values())
gains_c = [v["norm_gain"] for v in coll.values() if v["collapsed"]]
gains_n = [v["norm_gain"] for v in coll.values() if not v["collapsed"]]
out["b2_collapse_summary"] = dict(n_collapsed=ncoll, n_total=len(coll),
                                  max_gain_collapsed=max(gains_c), min_gain_normal=min(gains_n),
                                  per_dataset={d: sum(coll[(d, s)]["collapsed"] for s in SEEDS) for d in DS})

# ---- 2. seed-group contrasts (test AP, mean over seeds of paired difference) ----
CON = {"G1-B6": ("G1", "B6"), "G2-B6": ("G2", "B6"), "INFO_P (B5-B4a)": ("B5", "B4a"),
       "INFO_P_TREE (B6-B4b)": ("B6", "B4b")}
grp = {}
for d in DS:
    for name, (a, b) in CON.items():
        diffs = {s: ap(d, s, a) - ap(d, s, b) for s in SEEDS}
        g = {"all": [diffs[s] for s in SEEDS],
             "collapsed": [diffs[s] for s in SEEDS if coll[(d, s)]["collapsed"]],
             "normal": [diffs[s] for s in SEEDS if not coll[(d, s)]["collapsed"]]}
        grp[f"{d}|{name}"] = {k: (dict(n=len(v), mean=statistics.fmean(v), min=min(v), max=max(v)) if v else None)
                             for k, v in g.items()}
        grp[f"{d}|{name}"]["per_seed"] = diffs
out["seed_group_contrasts"] = grp
# check full-seed means against Table 5/8 (tab_graphvalue_ap / tab_mechanism)
CHK = {("yelpnyc", "G1-B6"): -0.0653, ("yelpchi_restaurant", "G1-B6"): -0.2771, ("yelpchi_hotel", "G1-B6"): -0.1267,
       ("yelpnyc", "G2-B6"): -0.0781, ("yelpchi_restaurant", "G2-B6"): -0.2511, ("yelpchi_hotel", "G2-B6"): -0.2556,
       ("yelpnyc", "INFO_P (B5-B4a)"): -0.0020, ("yelpchi_restaurant", "INFO_P (B5-B4a)"): -0.0162,
       ("yelpchi_hotel", "INFO_P (B5-B4a)"): 0.0372, ("yelpnyc", "INFO_P_TREE (B6-B4b)"): 0.0334,
       ("yelpchi_restaurant", "INFO_P_TREE (B6-B4b)"): 0.0805, ("yelpchi_hotel", "INFO_P_TREE (B6-B4b)"): 0.0908}
for (d, c), v in CHK.items():
    assert round(grp[f"{d}|{c}"]["all"]["mean"], 4) == v, (d, c, grp[f"{d}|{c}"]["all"]["mean"])

# ---- 3. B3 yield/precision; reproduce existing table/figure columns first ----
def mtp(d, m, b): return statistics.fmean(TP[(d, s, run(m, s), b)] for s in SEEDS)
def mprec(d, m, b): return statistics.fmean(PREC[(d, s, run(m, s), b)] for s in SEEDS)
assert round(mtp("yelpnyc", "B6", 0.001), 1) == 50.2
assert round(mtp("yelpchi_restaurant", "B6", 0.01), 1) == 609.4
assert round(mtp("yelpchi_hotel", "G2", 0.01), 1) == 97.2
FIG = {"yelpnyc": "prec_yelpnyc.dat", "yelpchi_restaurant": "prec_yelpchi_restaurant.dat",
       "yelpchi_hotel": "prec_yelpchi_hotel.dat"}
for d, f in FIG.items():  # every existing figure value must reproduce at 5 decimals
    lines = (HERE / "figdata" / f).read_text().split("\n")
    hdr = lines[0].split()
    for ln in lines[1:]:
        if not ln.strip(): continue
        vals = ln.split(); b = float(vals[0]) / 100
        for m, v in zip(hdr[1:], vals[1:]):
            assert f"{mprec(d, m, b):.5f}" == v, (d, m, b, mprec(d, m, b), v)
out["B3_mean_TP_headline"] = {f"{d}|{b}": mtp(d, "B3", b) for d in DS for b in BUDGETS[:4]}
out["B3_mean_precision_all"] = {f"{d}|{b}": round(mprec(d, "B3", b), 5) for d in DS for b in BUDGETS}
assert round(out["B3_mean_TP_headline"]["yelpnyc|0.001"], 1) == 50.8  # verification criterion
TABM = ["B1", "B2", "B3", "B4b", "B5", "B6", "G1", "G2"]
out["budget_table_means"] = {f"{d}|{b}": {m: round(mtp(d, m, b), 1) for m in TABM} for d in DS for b in BUDGETS[:4]}

# ---- 4. fusion alpha distribution (all splits) ----
alpha = collections.defaultdict(collections.Counter)
for p in sorted(PULL.glob("*/S*/seed4?/selection.json")):
    for f in json.load(open(p))["fusion"]:
        # registered endpoints only: AP + precision at 7 budgets (8 per seed); F_G_active and
        # the fixed-policy mean_lift objective are policy-pool internals, excluded
        if f["family"] not in ("F_G", "F_N") or f["objective"] not in ("AP", "precision"):
            continue
        a = float(f["alpha"])
        alpha[f["family"]]["alpha=0" if a == 0 else "alpha=1" if a == 1 else "interior"] += 1
out["fusion_alpha"] = {k: dict(v, n=sum(v.values())) for k, v in alpha.items()}

# ---- 5. policy switch / fusion overlap (cross_dataset_summary.csv) ----
cds = rows(REP / "cross_dataset_summary.csv")
B = ["mean_difference", "user_lo", "user_hi", "business_lo", "business_hi", "crossed_lo", "crossed_hi"]
ps = [r for r in cds if r["contrast_id"] == "POLICY_SWITCH"]
zero = [r for r in ps if all(float(r[k]) == 0 for k in B)]
diffsel = []
for r in zero:
    refs = json.loads(r["run_policy_refs"])
    seeds = [s for s, v in refs.items() if v["first"]["runs"] != v["comparator"]["runs"]]
    if seeds:
        diffsel.append(dict(dataset=r["dataset_id"], split=r["split_id"], budget=r["budget"],
                            seeds={s: (refs[s]["first"]["runs"], refs[s]["comparator"]["runs"]) for s in seeds}))
out["policy_switch"] = dict(n=len(ps), exact_zero=len(zero), exact_zero_different_selection=diffsel)
key = lambda r: (r["dataset_id"], r["split_id"], r["metric"], r["budget"])
gpp = {key(r): r for r in cds if r["contrast_id"] == "GRAPH_POLICY_PREMIUM"}
for c in ["FUSION_STANDALONE", "FUSION_CONTROL"]:
    rs = [r for r in cds if r["contrast_id"] == c]
    same = sum(all(float(r[k]) == float(gpp[key(r)][k]) for k in ["mean_difference", "crossed_lo", "crossed_hi"]) for r in rs)
    out[f"{c}_equal_GPP"] = f"{same}/{len(rs)}"

# ---- 6. graph-value row composition ----
gva = rows(REP / "graph_value_assessment.csv")
out["graph_value_rows"] = dict(collections.Counter(r["contrast_id"] for r in gva), total=len(gva))

# ---- 7. G2 S0 code revision per dataset ----
rev = collections.defaultdict(collections.Counter)
for r in rows(REP / "compute_costs.csv"):
    if r["model_id"] == "G2" and r["split_id"] == "S0" and r["run_id"] == run("G2", r["seed"]) and r["status"] == "completed":
        rev[r["dataset_id"]][json.loads(r["environment"])["code_commit"][:8]] += 1
out["G2_S0_code_commit"] = {k: dict(v) for k, v in rev.items()}

# ---- 8. zero-difference cells with different selections: same TP? ----
for c in diffsel:
    b = float(c["budget"])
    for s, (fr, cr) in c["seeds"].items():
        t1, t2 = TP[(c["dataset"], int(s), fr[0], b)], TP[(c["dataset"], int(s), cr[0], b)]
        assert t1 == t2, (c, t1, t2)
        c.setdefault("TP_each", {})[s] = t1

# ---- 9. cost records (for the 'recorded but not same-condition comparable' wording) ----
cc = rows(REP / "compute_costs.csv")
out["cost_records"] = dict(n_runs=len(cc), runtime_s_present=sum(bool(r["runtime_s"]) for r in cc),
                           peak_mem_present=sum(bool(r["peak_mem_GB"]) for r in cc),
                           hardware=dict(collections.Counter(r["hardware"] for r in cc)),
                           numeric_precision=dict(collections.Counter(r["numeric_precision"] for r in cc)),
                           timing_boundary=dict(collections.Counter(r["timing_boundary"] for r in cc)))

(HERE / "revision_numbers.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps({k: v for k, v in out.items() if k not in ("seed_group_contrasts", "b2_collapse")}, indent=1, default=str))
print("b2_collapse:")
for k, v in out["b2_collapse"].items():
    print(f"  {k:24s} valAP={v['val_AP']:.5f} prev={v['val_prev']:.5f} gain={v['norm_gain']:.4f} collapsed={v['collapsed']}")
print("seed-group contrasts (test AP):")
for k, v in grp.items():
    print(f"  {k:40s}", {g: (None if v[g] is None else f"n={v[g]['n']} mean={v[g]['mean']:+.4f}") for g in ("all", "collapsed", "normal")})
print("ALL ASSERTS PASSED")
