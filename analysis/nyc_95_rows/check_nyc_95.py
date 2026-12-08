"""Locate the 95 YelpNYC rows absent from the reference file.

Usage: python check_nyc_95.py <YelpNYC release dir containing metadata.csv and reviewContent.csv>

The reference file is the inner join of metadata.csv and reviewContent.csv on
(user_id, prod_id, date, occurrence). The published metadata has 359,052 rows;
reviewContent.csv parses to 358,957 records, so the join drops 95 metadata rows.
"""
import sys
from pathlib import Path

import pandas as pd

d = Path(sys.argv[1])
meta = pd.read_csv(d / "metadata.csv")
content = pd.read_csv(d / "reviewContent.csv")
k = ["user_id", "prod_id", "date"]
for df in (meta, content):
    for c in k:
        df[c] = df[c].astype(str).str.strip()
    df["_occ"] = df.groupby(k).cumcount()

m = meta.merge(content[k + ["_occ"]], on=k + ["_occ"], how="left", indicator=True)
lost = m[m["_merge"] == "left_only"]
kept_users = set(m.loc[m["_merge"] == "both", "user_id"])
out = {
    "metadata_rows": len(meta),
    "metadata_filtered": int((meta["label"] == -1).sum()),
    "reviewContent_parsed_rows": len(content),
    "lost_rows": len(lost),
    "lost_filtered": int((lost["label"] == -1).sum()),
    "lost_users": lost["user_id"].nunique(),
    "lost_users_without_other_rows": len(set(lost["user_id"]) - kept_users),
    "lost_rating_dist": {str(r): int(n) for r, n in lost["rating"].value_counts().sort_index().items()},
}
print(out)
# Values recorded in excess_95_analysis.json (per-user multiset difference).
assert out["metadata_rows"] == 359052 and out["metadata_filtered"] == 36885
assert (out["lost_rows"], out["lost_filtered"], out["lost_users"], out["lost_users_without_other_rows"]) == (95, 25, 94, 24)
assert out["lost_rating_dist"] == {"1.0": 2, "2.0": 1, "3.0": 15, "4.0": 48, "5.0": 29}
print("OK")
