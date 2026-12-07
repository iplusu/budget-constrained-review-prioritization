#!/usr/bin/env python3
"""A4: build the four Y/N CSVs from the sha-verified v1.3 YelpCHI CSVs + review_id->flagged key files.

usage: build_yn_csv.py <v13_raw_dir> <keys_dir> <out_raw_dir>
V-ctx  yelpchi_<ds>_ynctx.csv : all rows; Y->1, N->0, YR/NR rows carry "YR"/"NR" in label (-> unlabeled context).
V-drop yelpchi_<ds>_yn.csv    : Y/N rows only.
Every other column is copied unchanged (csv module round trip). Asserts the AMENDMENT §2 counts.
"""
import csv, gzip, hashlib, json, sys, collections
from pathlib import Path

csv.field_size_limit(10**9)
V13_SHA = {"hotel": "14b752f758fbbfd47f3a3fa6e4dcfddfd3d2b8c8ff7e163a3891eeb250928600",
           "restaurant": "02d9ca693d31c6a3475b0523003207d1733c728f67a192f747596758ff80f61e"}
EXPECT = {"hotel": {"rows": 688328, "Y|1": 779, "N|0": 5078, "YR|0": 266764, "NR|0": 415707},
          "restaurant": {"rows": 788469, "Y|1": 8301, "N|0": 58716, "YR|0": 318678, "NR|0": 402774}}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(raw, keys, out):
    raw, keys, out = Path(raw), Path(keys), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {}
    for ds in ("hotel", "restaurant"):
        src = raw / f"yelpchi_{ds}_reviews.csv"
        assert sha(src) == V13_SHA[ds], f"{src}: sha mismatch"
        kf = keys / f"yn_flag_keys_{ds}.tsv.gz"
        flag = dict(csv.reader(gzip.open(kf, "rt", encoding="utf-8"), delimiter="\t"))
        flag.pop("review_id")
        ct = collections.Counter()
        fc, fd = out / f"yelpchi_{ds}_ynctx.csv", out / f"yelpchi_{ds}_yn.csv"
        with open(src, newline="", encoding="utf-8") as fi, open(fc, "w", newline="", encoding="utf-8") as oc, \
                open(fd, "w", newline="", encoding="utf-8") as od:
            rd = csv.reader(fi)
            hdr = next(rd)
            li = hdr.index("label")
            wc, wd = csv.writer(oc), csv.writer(od)
            wc.writerow(hdr); wd.writerow(hdr)
            n = nd = 0
            for row in rd:
                f = flag[row[0]]  # KeyError = unmatched -> fail loudly
                ct[f"{f}|{row[li]}"] += 1
                n += 1
                if f in ("Y", "N"):
                    assert row[li] == ("1" if f == "Y" else "0"), (row[0], f, row[li])
                    wc.writerow(row); wd.writerow(row); nd += 1
                else:
                    assert f in ("YR", "NR") and row[li] == "0", (row[0], f, row[li])
                    row[li] = f
                    wc.writerow(row)
        exp = EXPECT[ds]
        assert n == exp["rows"] and all(ct[k] == v for k, v in exp.items() if k != "rows"), (ds, n, ct)
        assert nd == exp["Y|1"] + exp["N|0"]
        rec[f"yelpchi_{ds}_ynctx"] = {"path": f"raw/{fc.name}", "sha256": sha(fc), "rows": n, "user_col": "user_id"}
        rec[f"yelpchi_{ds}_yn"] = {"path": f"raw/{fd.name}", "sha256": sha(fd), "rows": nd, "user_col": "user_id"}
        rec[f"_keys_{ds}"] = {"file": kf.name, "sha256": sha(kf), "flag_x_label": dict(sorted(ct.items()))}
    (out.parent / "yn_inputs_manifest.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
