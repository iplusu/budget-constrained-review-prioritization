#!/usr/bin/env python3
"""Panel diagnostics (no training; reads frozen S0 split manifests, Y/N flag keys, per-seed ranking metrics).

usage: panel_diagnostics.py <production_root> <yn_keys_dir> <ecr_src_dir> <out_dir>

(a) provenance_only.csv : YelpCHI full-label S0 test, score = 1 for business-page reviews (Y/N), 0 for
    profile-page reviews (NR/YR); AP and ROC AUC with the pipeline's own ecr.evaluation functions.
(b) reviewer_overlap.csv: S0 train/test reviewer overlap (denominator = distinct test reviewers) and the share
    of test reviews whose reviewer also has a training review.
(c) seed_signs.csv + seed_diffs.csv: per-seed S0 test-AP differences G1-B6, G2-B6, graph policy premium
    (full context, RC-LOO, full pathway), from each seed's ranking_metrics.csv.
"""
import csv, gzip, sys
from pathlib import Path

import pandas as pd

root, keys, src, out = (Path(a) for a in sys.argv[1:5])
sys.path.insert(0, str(src))
from ecr.evaluation import average_precision, roc_auc  # noqa: E402

out.mkdir(parents=True, exist_ok=True)
DS = ("yelpnyc", "yelpchi_restaurant", "yelpchi_hotel")
SEEDS = (42, 43, 44, 45, 46)


def split(ds):
    return pd.read_parquet(root / ds / "S0" / "split_manifest.parquet",
                           columns=["review_id", "split", "label_state", "user_id"])


# (a) provenance-only score
rows = []
for ds in ("yelpchi_restaurant", "yelpchi_hotel"):
    flag = dict(csv.reader(gzip.open(keys / f"yn_flag_keys_{ds.split('_')[1]}.tsv.gz", "rt"), delimiter="\t"))
    t = split(ds).query("split == 'test'")
    f = t.review_id.map(flag)
    assert f.notna().all()
    y = (t.label_state == "positive").astype(int).to_numpy()
    s = f.isin(["Y", "N"]).astype(int).to_numpy()
    assert set(f[y == 1]) == {"Y"}  # every positive is a business-page filtered review
    n_yn, pos = int(s.sum()), int(y.sum())
    ap = average_precision(y, s)
    # self-check: all positives sit in the single top tie block, so AP = pos / |business-page test reviews|
    assert abs(ap - pos / n_yn) < 1e-12, (ds, ap, pos, n_yn)
    rows.append(dict(dataset=ds, n_test=len(t), test_pos=pos, n_test_Y=int((f == "Y").sum()),
                     n_test_N=int((f == "N").sum()), n_test_NR=int((f == "NR").sum()),
                     n_test_YR=int((f == "YR").sum()), n_test_YN=n_yn, AP=ap, ROC_AUC=roc_auc(y, s)))
pd.DataFrame(rows).to_csv(out / "provenance_only.csv", index=False)

# (b) reviewer overlap
rows = []
for ds in DS:
    d = split(ds)
    tr = set(d.loc[d.split == "train", "user_id"])
    te = d[d.split == "test"]
    tu = set(te.user_id)
    rows.append(dict(dataset=ds, test_reviewers=len(tu), test_reviewers_in_train=len(tu & tr),
                     reviewer_overlap=len(tu & tr) / len(tu), test_reviews=len(te),
                     test_reviews_reviewer_in_train=int(te.user_id.isin(tr).sum()),
                     review_overlap=float(te.user_id.isin(tr).mean())))
pd.DataFrame(rows).to_csv(out / "reviewer_overlap.csv", index=False)

# (c) per-seed paired AP signs
PAIRS = {"G1-B6": ("G1.main.CFULL.deterministic.RC-LOO.full.s{s}", "B6.main.CFULL.deterministic.RC-LOO.full.s{s}"),
         "G2-B6": ("G2.main.CFULL.deterministic.RC-LOO.full.s{s}", "B6.main.CFULL.deterministic.RC-LOO.full.s{s}"),
         "graph_policy_premium": ("graph_policy@AP", "nongraph_policy@AP")}
diffs = []
for ds in DS:
    for sd in SEEDS:
        m = pd.read_csv(root / ds / "S0" / f"seed{sd}" / "ranking_metrics.csv")
        m = m[(m.scope == "global_queue") & (m.condition == "all")].set_index("run_or_policy").AP
        for name, (a, b) in PAIRS.items():
            diffs.append(dict(dataset=ds, seed=sd, contrast=name, diff=m[a.format(s=sd)] - m[b.format(s=sd)]))
dd = pd.DataFrame(diffs)
dd.to_csv(out / "seed_diffs.csv", index=False)
sg = dd.assign(neg=dd["diff"] < 0, pos=dd["diff"] > 0).groupby(["dataset", "contrast"])[["neg", "pos"]].sum()
sg.assign(n=5).reset_index().to_csv(out / "seed_signs.csv", index=False)
# B2 near-share seeds (validation AP near the positive share; manuscript Section 4, text-model diagnostics)
NEAR = {"yelpnyc": {45}, "yelpchi_restaurant": {42, 44, 45}, "yelpchi_hotel": {42, 43, 44, 45}}
dd["group"] = ["near_share" if r.seed in NEAR[r.dataset] else "other" for r in dd.itertuples()]
gm = dd.groupby(["dataset", "contrast", "group"])["diff"].agg(["mean", "min", "max", "count"]).reset_index()
gm.to_csv(out / "seed_group_means.csv", index=False)
print(open(out / "provenance_only.csv").read(), open(out / "reviewer_overlap.csv").read(), sg.to_string(),
      gm.to_string(), sep="\n")
