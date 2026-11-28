"""Stage 1 dataset adapters (L29-66). Source files are opened read-only and never written."""
from __future__ import annotations

import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import config as C

CANONICAL_EXTRA = ("real_user",)


class SchemaError(ValueError):
    """Unresolved schema problems are errors, never inferred defaults (Appendix B L449)."""


def _open_text(path: Path):
    raw = open(path, "rb")  # read-only
    return io.TextIOWrapper(gzip.GzipFile(fileobj=raw) if path.suffix == ".gz" else raw, encoding="utf-8")


def _read_csv(handle) -> pd.DataFrame:
    first = handle.readline()
    if first.startswith("review_id,"):
        names = first.strip().split(",")
    else:  # headerless canonical export: 7 raw columns + real_user (data_samples nyc_canonical)
        names = list(C.RAW_COLUMNS) + list(CANONICAL_EXTRA)
        handle = io.StringIO(first + handle.read())
    return pd.read_csv(handle, names=names, header=None, dtype=str, keep_default_na=False)


def read_raw(dataset_id: str, path: str | Path | None = None, verify_sha: bool = True) -> pd.DataFrame:
    src = C.SOURCES[dataset_id]
    path = Path(path) if path else C.DATA_ROOT / src["path"]
    if verify_sha:
        got = C.file_sha256(path)
        if got != src["sha256"]:
            raise SchemaError(f"{dataset_id}: sha256 {got} != registered {src['sha256']}")
    with _open_text(path) as h:
        df = _read_csv(h)
    return normalize(df, dataset_id, source_file_key=str(src["path"]))


def read_samples(path: str | Path = C.REPO_ROOT / "data_samples" / "samples_raw.tsv") -> dict[str, pd.DataFrame]:
    """Parse the sectioned sample file (---name--- headers) into normalized frames per dataset."""
    sections, cur = {}, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("---") and line.rstrip().endswith("---"):
                cur = line.strip().strip("-")
                sections[cur] = []
            elif cur:
                sections[cur].append(line)
    which = {"yelpnyc": "nyc_canonical", "yelpchi_restaurant": "yelpchi_restaurant_reviews",
             "yelpchi_hotel": "yelpchi_hotel_reviews"}
    return {ds: normalize(_read_csv(io.StringIO("".join(sections[sec]))), ds, source_file_key=f"samples:{sec}")
            for ds, sec in which.items()}


def normalize(df: pd.DataFrame, dataset_id: str, source_file_key: str) -> pd.DataFrame:
    missing = [c for c in C.RAW_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"{dataset_id}: missing columns {missing}")
    user_col = C.SOURCES[dataset_id]["user_col"]
    if user_col not in df.columns:
        raise SchemaError(f"{dataset_id}: link-key column {user_col!r} absent (NYC requires canonical file)")
    out = pd.DataFrame({
        "dataset_id": dataset_id,
        "review_id": df["review_id"].astype(str),
        "user_id": df[user_col].astype(str).replace("", np.nan),
        "user_id_raw": df["user_id"].astype(str),
        # L86: entity IDs are link keys only; never numeric codes or ID embeddings in features
        "business_id": df["product_id"].astype(str).replace("", np.nan),
        "rating": pd.to_numeric(df["rating"], errors="coerce"),
        "text": df["text"].astype(str),
        "label_raw": df["label"].astype(str),
        "source_file_key": source_file_key,
    })
    out["text_missing"] = out["text"].str.strip().eq("")
    date = pd.to_datetime(df["timestamp"], errors="coerce")
    # epoch-1970 dates -> missing (audit §2; L86 blocks time analyses only)
    out["date"] = date.where(date.dt.year != C.MISSING_DATE_SENTINEL_YEAR)
    if out["review_id"].eq("").any():
        raise SchemaError(f"{dataset_id}: empty review_id")
    return out


def data_manifest(root: Path = C.DATA_ROOT) -> dict:
    """data_manifest.json content (L30, Appendix C L513)."""
    files = []
    for ds in C.DATASET_IDS:
        src = C.SOURCES[ds]
        p = root / src["path"]
        rec = {"dataset_id": ds, "source_file": src["path"], "registered_sha256": src["sha256"],
               "registered_rows": src["rows"], "exists": p.exists(), "acquisition_date": "unknown",
               "schema": list(C.RAW_COLUMNS) + (["real_user"] if ds == "yelpnyc" else [])}
        if p.exists():
            rec.update(bytes=p.stat().st_size, sha256=C.file_sha256(p))
            rec["sha256_match"] = rec["sha256"] == src["sha256"]
        files.append(rec)
    return {"protocol_version": C.PROTOCOL_VERSION, "files": files,
            "provenance": "phase1/data_manifest.csv; NYC canonical = decision RESOLVE_6 (remap Option A)"}


def _deg_stats(counts: pd.Series) -> dict:
    return {"median": float(counts.median()) if len(counts) else np.nan,
            "p90": float(counts.quantile(0.9)) if len(counts) else np.nan,
            "singleton_share": float((counts == 1).mean()) if len(counts) else np.nan}


def profile(reg: pd.DataFrame, frame: str) -> list[dict]:
    """Structural quantities of L50-64 for one context frame (full_context or labeled_eval)."""
    ds = reg["dataset_id"].iat[0] if len(reg) else ""
    rows = []

    def add(metric, value, definition, support=len(reg)):
        rows.append({"dataset_id": ds, "metric": metric, "context_frame": frame, "value": value,
                     "definition": definition, "support_count": support})

    add("n_reviews", len(reg), "rows")
    add("n_users", reg["user_id"].nunique(), "distinct user_id (link key)")
    add("n_businesses", reg["business_id"].nunique(), "distinct business_id")
    for st in ("positive", "negative", "unlabeled"):
        add(f"n_{st}", int((reg["label_state"] == st).sum()), "label_state count")
    ua, ba = reg.groupby("user_id").size(), reg.groupby("business_id").size()
    for k, v in _deg_stats(ua).items():
        add(f"author_reviews_{k}", v, "reviews per author in this frame")
    for k, v in _deg_stats(ba).items():
        add(f"business_reviews_{k}", v, "reviews per business in this frame")
    bpa = reg.groupby("user_id")["business_id"].nunique()
    add("businesses_per_author_median", float(bpa.median()), "distinct businesses per author")
    sizes = component_sizes(reg)
    add("n_components", len(sizes), "connected components of user-business bipartite graph")
    add("largest_component_reviews", int(sizes.max()) if len(sizes) else 0, "reviews in largest component")
    add("missing_text", int(reg["text_missing"].sum()), "empty text")
    add("missing_rating", int(reg["rating"].isna().sum()), "non-numeric/empty rating")
    add("missing_date", int(reg["date"].isna().sum()), "unparseable or epoch-1970 date")
    add("missing_user_id", int(reg["user_id"].isna().sum()), "empty user link key")
    add("missing_business_id", int(reg["business_id"].isna().sum()), "empty business link key")
    tl = reg["text"].str.len()
    add("text_len_median", float(tl.median()), "characters")
    add("date_min", str(reg["date"].min()), "observed (non-missing) date range")
    add("date_max", str(reg["date"].max()), "observed (non-missing) date range")
    dup = reg[~reg["text_missing"]].groupby("text").size()
    add("dup_text_groups", int((dup > 1).sum()), "identical text across distinct review IDs (retained, L34)")
    add("dup_text_rows", int(dup[dup > 1].sum()), "rows in duplicate-text groups")
    return rows


def component_sizes(reg: pd.DataFrame) -> np.ndarray:
    """Review counts per connected component of the user-business incidence graph."""
    r = reg.dropna(subset=["user_id", "business_id"])
    u = pd.factorize(r["user_id"])[0]
    b = pd.factorize(r["business_id"])[0]
    nu = u.max() + 1 if len(u) else 0
    n = nu + (b.max() + 1 if len(b) else 0)
    if n == 0:
        return np.array([], dtype=int)
    adj = coo_matrix((np.ones(len(u)), (u, b + nu)), shape=(n, n))
    _, lab = connected_components(adj, directed=False)
    return np.bincount(lab[u])


def overlap_audit(regs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Cross-dataset identity overlap by exact source IDs (L35); unresolved semantics recorded."""
    rows, ids = [], list(regs)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            for ent, col in (("review", "review_id"), ("user", "user_id"), ("business", "business_id")):
                sa, sb = set(regs[a][col].dropna()), set(regs[b][col].dropna())
                rows.append({"dataset_pair": f"{a}|{b}", "entity_type": ent,
                             "comparison_method": "exact source ID string match",
                             "resolvability": "partial" if "yelpnyc" in (a, b) else "resolvable",
                             "overlap_count": len(sa & sb), "denominator_a": len(sa), "denominator_b": len(sb),
                             "limitations": ("NYC IDs use a different namespace (u_<N>, numeric products); "
                                             "zero overlap does not establish independence")
                             if "yelpnyc" in (a, b) else "hashed Yelp IDs; same-string = same entity assumed"})
    return pd.DataFrame(rows)
