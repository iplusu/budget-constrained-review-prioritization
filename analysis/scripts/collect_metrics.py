"""Collect per-seed ranking/budget metrics + cohort manifests from the canonical v1.3 run root.
Run:  ECR_RUN_ROOT=<run-root>/production_v13_final_20261127 python3 collect_metrics.py <out_dir>
Stdlib only. Rows kept verbatim (global_queue, condition=all) — no transformation.
"""
import csv, glob, json, os, sys

F = os.environ["ECR_RUN_ROOT"]
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for name in ("ranking_metrics", "budget_metrics", "policy_selection", "fusion_selection"):
    rows, header = [], None
    for p in sorted(glob.glob(f"{F}/*/S*/seed*/{name}.csv")):
        with open(p) as fh:
            r = csv.DictReader(fh)
            header = header or r.fieldnames + ["source_file"]
            for row in r:
                if name in ("ranking_metrics", "budget_metrics") and (row.get("scope") != "global_queue" or row.get("condition") != "all"):
                    continue
                row["source_file"] = os.path.relpath(p, F)
                rows.append(row)
    with open(f"{out}/{name}_all.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    print(name, len(rows))
cm = {}
for p in sorted(glob.glob(f"{F}/*/S*/cohort_manifest.json")):
    cm[os.path.relpath(p, F)] = json.load(open(p))
json.dump(cm, open(f"{out}/cohort_manifests.json", "w"), indent=1, default=str)
print("cohort manifests", len(cm))
