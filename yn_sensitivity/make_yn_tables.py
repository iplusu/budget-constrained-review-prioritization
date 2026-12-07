# Build Table 7 row bodies (tab_yn_claims.tex, tab_yn_ap.tex) straight from the compare_yn.py output CSVs.
# usage: python3 make_yn_tables.py <compare_yn_results_dir> <out_dir>
#   e.g. python3 make_yn_tables.py results tables
import csv, sys, os
C, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
DS = [("yelpchi_hotel_ynctx", "Hotel, Y/N + context"), ("yelpchi_restaurant_ynctx", "Restaurant, Y/N + context"),
      ("yelpchi_hotel_yn", "Hotel, Y/N only"), ("yelpchi_restaurant_yn", "Restaurant, Y/N only")]
CL = [("C1_C2_graph_vs_B6", "G1, G2 $-$ B6"), ("C3_policy_premium", "Graph policy premium"), ("C4_graph_vs_B5", "G1, G2 $-$ B5")]
rd = lambda f: list(csv.DictReader(open(os.path.join(C, f), newline="")))

claims = {(r["dataset_id"], r["claim"]): r for r in rd("yn2_claims.csv")}
rows = []
for i, (d, dn) in enumerate(DS):
    for j, (c, cn) in enumerate(CL):
        r = claims[(d, c)]
        v13 = " / ".join(r["v13_" + k] for k in ("favors_first", "favors_comparator", "uncertain"))
        yn = " / ".join(r["yn_" + k] for k in ("favors_first", "favors_comparator", "uncertain", "other"))
        rows.append(f"{dn if j == 0 else ''} & {cn} & {v13} & {yn} & {'Held' if r['reading'] == 'held' else 'Descriptive'} \\\\")
    if i < len(DS) - 1: rows.append("\\addlinespace")
open(os.path.join(out, "tab_yn_claims.tex"), "w").write("\n".join(rows) + "\n")

num = lambda x: ("$-$" if float(x) < 0 else "+") + f"{abs(float(x)):.4f}"
TAG = {"favors_first": "F", "favors_comparator": "C", "uncertain": "U", "lacks_support": "S"}
cells = {(r["dataset_id"], r["contrast_id"]): r for r in rd("yn3_cells.csv") if r["metric"] == "AP"}
CT = [("GRAPH_G1_B6", "G1 $-$ B6"), ("GRAPH_G2_B6", "G2 $-$ B6"), ("GRAPH_POLICY_PREMIUM", "Graph policy premium"),
      ("GRAPH_G1_B5", "G1 $-$ B5"), ("GRAPH_G2_B5", "G2 $-$ B5")]
rows = []
for vi, (vn, pair) in enumerate([("Y/N + context", DS[:2]), ("Y/N only", DS[2:])]):
    for j, (c, cn) in enumerate(CT):
        parts = []
        for d, _ in pair:  # Hotel, Restaurant
            r = cells[(d, c)]
            parts.append(f"{num(r['yn_mean_difference'])} [{num(r['yn_crossed_lo'])}, {num(r['yn_crossed_hi'])}] {TAG[r['yn_evidence']]}")
        if j == 0: rows.append(("\\addlinespace\n" if vi else "") + f"\\multicolumn{{3}}{{@{{}}l}}{{\\textit{{{vn}}}}} \\\\")
        rows.append(f"{cn} & " + " & ".join(parts) + " \\\\")
open(os.path.join(out, "tab_yn_ap.tex"), "w").write("\n".join(rows) + "\n")

# self-check: totals quoted in the text
ff = sum(int(claims[(d, c)]["yn_favors_first"]) for d, _ in DS for c in ("C1_C2_graph_vs_B6", "C3_policy_premium"))
n_b6 = sum(1 for r in rd("yn3_cells.csv") if r["contrast_id"] in ("GRAPH_G1_B6", "GRAPH_G2_B6"))
n_pp = sum(1 for r in rd("yn3_cells.csv") if r["contrast_id"] == "GRAPH_POLICY_PREMIUM")
assert ff == 0 and (n_b6, n_pp) == (64, 32), (ff, n_b6, n_pp)
print("ok ff=0 n_b6=64 n_pp=32")
