#!/usr/bin/env python3
"""A4 Y/N sensitivity: Tables YN-1..YN-4 (AMENDMENT_YN_FROZEN.md §6). Frozen with A4, before any Y/N result.

Inputs (read only):
  --v13-report  v1.3 report dir (graph_value_assessment.csv)
  --yn-report   Y/N scope report dir (graph_value_assessment.csv from `ecr report`)
  --yn-scope    Y/N scope root: <ds>/S0/cohort_manifest.json (YN-1 support) and <ds>/S0/run_registry.csv (YN-4 B2)
  --out         output dir for yn1..yn4 CSVs + yn_summary.md
`--selftest` checks the v1.3 column of YN-2 against the amendment table (v13_baseline.py values) and exits.
"""
import argparse, csv, json, math, sys, collections
from fractions import Fraction
from pathlib import Path

csv.field_size_limit(10**9)
YN_DS = ("yelpchi_hotel_ynctx", "yelpchi_restaurant_ynctx", "yelpchi_hotel_yn", "yelpchi_restaurant_yn")
BUDGETS = ("0.001", "0.005", "0.01", "0.02", "0.05", "0.10", "0.20")
CLAIMS = {"C1_C2_graph_vs_B6": ("GRAPH_G1_B6", "GRAPH_G2_B6"), "C3_policy_premium": ("GRAPH_POLICY_PREMIUM",),
          "C4_graph_vs_B5": ("GRAPH_G1_B5", "GRAPH_G2_B5")}
# amendment §6 table: v1.3 S0 full_context evidence counts
V13_EXPECT = {("yelpchi_hotel", "C1_C2_graph_vs_B6"): {"favors_comparator": 10, "uncertain": 6},
              ("yelpchi_restaurant", "C1_C2_graph_vs_B6"): {"favors_comparator": 15, "uncertain": 1},
              ("yelpchi_hotel", "C3_policy_premium"): {"favors_comparator": 3, "uncertain": 5},
              ("yelpchi_restaurant", "C3_policy_premium"): {"favors_comparator": 7, "uncertain": 1},
              ("yelpchi_hotel", "C4_graph_vs_B5"): {"favors_first": 5, "uncertain": 11},
              ("yelpchi_restaurant", "C4_graph_vs_B5"): {"favors_comparator": 15, "uncertain": 1}}


def base(ds):
    return ds.replace("_ynctx", "").replace("_yn", "")


def gva(report):
    rows = [r for r in csv.DictReader(open(Path(report) / "graph_value_assessment.csv"))
            if r["split_id"] == "S0" and r["scope"] == "full_context"]
    return {(r["dataset_id"], r["contrast_id"], r["metric"], r["budget"]): r for r in rows}


def claim_counts(cells, ds):
    out = {}
    for claim, cids in CLAIMS.items():
        out[claim] = collections.Counter(r["evidence"] for (d, c, _, _), r in cells.items() if d == ds and c in cids)
    return out


def w(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def selftest(v13):
    cells = gva(v13)
    for ds in ("yelpchi_hotel", "yelpchi_restaurant"):
        got = claim_counts(cells, ds)
        for claim, exp in V13_EXPECT.items():
            if claim[0] == ds:
                assert dict(got[claim[1]]) == exp, (claim, dict(got[claim[1]]), exp)
    print("SELFTEST OK: v1.3 YN-2 columns match amendment §6")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v13-report", required=True)
    ap.add_argument("--yn-report")
    ap.add_argument("--yn-scope")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.v13_report)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    v13, yn = gva(a.v13_report), gva(a.yn_report)
    present = [d for d in YN_DS if any(k[0] == d for k in yn)]
    yn1, yn2, yn3, yn4, md = [], [], [], [], ["# A4 Y/N sensitivity — YN-1..YN-4", ""]
    for ds in YN_DS:
        # YN-1 support
        cm = Path(a.yn_scope) / ds / "S0" / "cohort_manifest.json"
        if cm.exists():
            cnt = {(c["split"], c["label_state"]): c["n"] for c in json.loads(cm.read_text())["counts"]}
            row = {"dataset_id": ds}
            for sp in ("train", "validation", "test"):
                row[f"{sp}_n"] = cnt.get((sp, "positive"), 0) + cnt.get((sp, "negative"), 0)
                row[f"{sp}_pos"] = cnt.get((sp, "positive"), 0)
            row["context_n"] = sum(v for (sp, _), v in cnt.items() if sp == "context")
            row["prevalence"] = round(sum(row[f"{s}_pos"] for s in ("train", "validation", "test")) /
                                      sum(row[f"{s}_n"] for s in ("train", "validation", "test")), 5)
            for b in BUDGETS:
                k = math.ceil(Fraction(b) * row["test_n"])
                row[f"k_{b}"] = k
                row[f"coarse_{b}"] = k < 50
            yn1.append(row)
            # YN-4 B2 diagnostics
            reg = Path(a.yn_scope) / ds / "S0" / "run_registry.csv"
            if reg.exists():
                last = {}
                for r in csv.DictReader(open(reg)):
                    last[r["run_id"]] = r
                prev = row["validation_pos"] / row["validation_n"]
                for rid, r in sorted(last.items()):
                    if r["model_id"] == "B2" and r["evaluation_regime"] == "main":
                        ap_ = float(r["val_AP"]) if r["val_AP"] else float("nan")
                        yn4.append({"dataset_id": ds, "seed": r["seed"], "status": r["status"], "val_AP": r["val_AP"],
                                    "best_epoch": r["best_epoch"], "val_prevalence": round(prev, 5),
                                    "near_baseline": ap_ <= 1.5 * prev})
        if ds not in present:
            md.append(f"- {ds}: no graph_value_assessment rows (not reported yet)")
            continue
        b = base(ds)
        cy, cv = claim_counts(yn, ds), claim_counts(v13, b)
        for claim in CLAIMS:
            r = {"dataset_id": ds, "v13_dataset": b, "claim": claim}
            for e in ("favors_first", "favors_comparator", "uncertain"):
                r[f"v13_{e}"], r[f"yn_{e}"] = cv[claim].get(e, 0), cy[claim].get(e, 0)
            r["v13_other"] = sum(v for e, v in cv[claim].items() if e not in ("favors_first", "favors_comparator", "uncertain"))
            r["yn_other"] = sum(v for e, v in cy[claim].items() if e not in ("favors_first", "favors_comparator", "uncertain"))
            if claim in ("C1_C2_graph_vs_B6", "C3_policy_premium"):
                ff = [k for k, x in yn.items() if k[0] == ds and k[1] in CLAIMS[claim] and x["evidence"] == "favors_first"]
                r["reading"] = "changed" if ff else "held"
                r["favors_first_cells"] = "; ".join(f"{k[1]}/{k[2]}/{k[3] or '-'}"
                                                   f"{' (coarse)' if yn[k]['coarse_queue'] == 'True' else ''}" for k in ff)
            else:
                r["reading"] = "count shift (descriptive)"
                r["favors_first_cells"] = ""
            yn2.append(r)
            md.append(f"- {ds} {claim}: v1.3 {dict(cv[claim])} -> Y/N {dict(cy[claim])} => {r['reading']}"
                      f"{(' [' + r['favors_first_cells'] + ']') if r['favors_first_cells'] else ''}")
        agree = collections.Counter()
        for (d, c, m, bud), x in sorted(yn.items()):
            if d != ds or c not in sum(CLAIMS.values(), ()):
                continue
            o = v13.get((b, c, m, bud))
            agree[(o["evidence"] if o else "NA", x["evidence"])] += 1
            yn3.append({"dataset_id": ds, "contrast_id": c, "metric": m, "budget": bud,
                        "v13_evidence": o["evidence"] if o else "NA", "yn_evidence": x["evidence"],
                        "yn_mean_difference": x["mean_difference"], "yn_crossed_lo": x["crossed_lo"],
                        "yn_crossed_hi": x["crossed_hi"], "yn_k": x["k"], "yn_coarse_queue": x["coarse_queue"],
                        "yn_support": x["support"]})
        md.append(f"  agreement (v1.3 -> Y/N): {dict(agree)}")
    w(out / "yn1_support.csv", yn1); w(out / "yn2_claims.csv", yn2)
    w(out / "yn3_cells.csv", yn3); w(out / "yn4_b2.csv", yn4)
    (out / "yn_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
