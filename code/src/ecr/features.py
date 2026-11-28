"""Stage 4 information bundles T/R/A/P (L88-113) and Stage 12A gated recomputation (L334-337).

Feature code receives a label-free context frame; label columns are rejected (L352, L473).
All A/P values are computed by one gated routine: CFULL = every incidence retained,
C0 = none, CP = hash mask. So CFULL equals the main RC-LOO inputs by construction (L348).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from . import config as C

LABEL_COLUMNS = ("label", "label_raw", "label_state")
FRAME_COLUMNS = ("dataset_id", "review_id", "user_id", "business_id", "rating", "text", "text_missing", "date")
ENTITY_COLS = {"author": "user_id", "business": "business_id"}
A_STATS = ("access", "count", "n_rated", "mean", "sd", "mean_missing", "sd_missing")
R_COLUMNS = ("rating", "rating_missing", "log_text_chars", "log_text_words", "year", "month", "weekday",
             "date_missing", "text_missing")


def assert_label_free(df: pd.DataFrame) -> None:
    bad = [c for c in df.columns if c in LABEL_COLUMNS]
    if bad:
        raise ValueError(f"label columns {bad} must not enter feature creation (L352)")


def context_frame(registry: pd.DataFrame) -> pd.DataFrame:
    """Registered full observed context frame (L85): reliable review nodes, labels dropped."""
    return registry.loc[registry["context_node"], list(FRAME_COLUMNS)].reset_index(drop=True)


@dataclass(frozen=True)
class Codes:
    """Integer entity codes per review (-1 = missing link). Link keys only, never features (L86)."""
    author: np.ndarray
    business: np.ndarray
    n_author: int
    n_business: int

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> "Codes":
        assert_label_free(frame)
        a, ua = pd.factorize(frame["user_id"])
        b, ub = pd.factorize(frame["business_id"])
        return cls(a, b, len(ua), len(ub))

    def of(self, kind: str):
        return (self.author, self.n_author) if kind == "author" else (self.business, self.n_business)


# --- R: focal-review metadata (L108) ----------------------------------------
def build_R(frame: pd.DataFrame) -> pd.DataFrame:
    assert_label_free(frame)
    d = frame["date"]
    rating = frame["rating"].astype(float)
    return pd.DataFrame({
        "rating": rating, "rating_missing": rating.isna().astype(float),
        "log_text_chars": np.log1p(frame["text"].str.len()).astype(float),
        "log_text_words": np.log1p(frame["text"].str.split().str.len().fillna(0)).astype(float),
        "year": d.dt.year.astype(float), "month": d.dt.month.astype(float), "weekday": d.dt.weekday.astype(float),
        "date_missing": d.isna().astype(float), "text_missing": frame["text_missing"].astype(float),
    })


# --- A: entity rating moments (L109, L111, L335) ----------------------------
def entity_moments(codes: np.ndarray, n_ent: int, rating: np.ndarray, retained: np.ndarray,
                   target_included: bool = False) -> dict[str, np.ndarray]:
    """Per-review moments over other reviews of the same entity whose incidence is retained.

    Gating (L335): if review r's own incidence is not retained -> access 0, count 0, moments missing.
    LOO (L109): remove r from the count; remove its rating only if observed. Mean missing if no observed
    ratings remain; sample SD missing if fewer than two. Variance uses (n*S2 - S1^2)/(n(n-1)), exact
    for integer ratings, clipped at 0 against roundoff.
    """
    rating = np.asarray(rating, dtype=np.float64)
    ret = np.asarray(retained, bool) & (codes >= 0)
    obs = ~np.isnan(rating)
    x = np.where(obs, rating, 0.0)
    cnt = np.bincount(codes[ret], minlength=n_ent).astype(np.float64)
    nr = np.bincount(codes[ret & obs], minlength=n_ent).astype(np.float64)
    s1 = np.bincount(codes[ret & obs], weights=x[ret & obs], minlength=n_ent)
    s2 = np.bincount(codes[ret & obs], weights=x[ret & obs] ** 2, minlength=n_ent)
    c = np.where(ret, codes, 0)
    self_in = ret & (not target_included)
    n_r = np.where(ret, cnt[c] - self_in, 0.0)
    nr_r = np.where(ret, nr[c] - (self_in & obs), 0.0)
    s1_r = np.where(ret, s1[c] - np.where(self_in, x, 0.0), 0.0)
    s2_r = np.where(ret, s2[c] - np.where(self_in, x * x, 0.0), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(nr_r > 0, s1_r / nr_r, np.nan)
        var = np.where(nr_r > 1, (nr_r * s2_r - s1_r * s1_r) / (nr_r * (nr_r - 1)), np.nan)
    sd = np.sqrt(np.maximum(var, 0.0))  # L109 guard against negative variance from roundoff
    return {"access": ret.astype(float), "count": n_r, "n_rated": nr_r, "mean": mean, "sd": sd,
            "mean_missing": np.isnan(mean).astype(float), "sd_missing": np.isnan(sd).astype(float)}


def entity_level_moments(codes: np.ndarray, n_ent: int, rating: np.ndarray, retained: np.ndarray) -> pd.DataFrame:
    """Shared-node (SH-Full) aggregates per entity over retained incidences, target included (L184-187)."""
    rating = np.asarray(rating, dtype=np.float64)
    ret = np.asarray(retained, bool) & (codes >= 0)
    obs = ~np.isnan(rating)
    x = np.where(obs, rating, 0.0)
    m = ret & obs
    cnt = np.bincount(codes[ret], minlength=n_ent).astype(float)
    nr = np.bincount(codes[m], minlength=n_ent).astype(float)
    s1 = np.bincount(codes[m], weights=x[m], minlength=n_ent)
    s2 = np.bincount(codes[m], weights=x[m] ** 2, minlength=n_ent)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(nr > 0, s1 / nr, np.nan)
        var = np.where(nr > 1, (nr * s2 - s1 * s1) / (nr * (nr - 1)), np.nan)
    sd = np.sqrt(np.maximum(var, 0.0))
    return pd.DataFrame({"access": (cnt > 0).astype(float), "count": cnt, "n_rated": nr, "mean": mean, "sd": sd,
                         "mean_missing": np.isnan(mean).astype(float), "sd_missing": np.isnan(sd).astype(float)})


def build_A(frame: pd.DataFrame, retained: dict[str, np.ndarray] | None = None,
            target_included: bool = False, codes: Codes | None = None) -> pd.DataFrame:
    """Review-conditioned A for both entity types. retained=None -> full observed context (CFULL)."""
    assert_label_free(frame)
    codes = codes or Codes.from_frame(frame)
    n = len(frame)
    cols = {}
    for kind in ("author", "business"):
        cd, ne = codes.of(kind)
        ret = np.ones(n, bool) if retained is None else retained[kind]
        for k, v in entity_moments(cd, ne, frame["rating"].to_numpy(float), ret, target_included).items():
            cols[f"{kind}_{k}"] = v
    return pd.DataFrame(cols)


# --- P: static neighbor text summaries (L110, L335) --------------------------
def neighbor_means(codes: np.ndarray, n_ent: int, T: np.ndarray, retained: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean frozen embedding of other retained reviews of the same entity; target excluded.

    Returns (P [n, d] float32, missing indicator [n]). Zero vector + indicator when no permitted neighbor
    or the focal incidence itself is masked (L110, L335).
    """
    ret = np.asarray(retained, bool) & (codes >= 0)
    n = len(codes)
    idx = np.flatnonzero(ret)
    M = sparse.csr_matrix((np.ones(len(idx)), (codes[idx], idx)), shape=(n_ent, n))
    sums = np.asarray(M @ T.astype(np.float64))
    cnt = np.asarray(M.sum(axis=1)).ravel()
    c = np.where(ret, codes, 0)
    k = np.where(ret, cnt[c] - 1.0, 0.0)
    P = np.zeros((n, T.shape[1]), dtype=np.float64)
    ok = k > 0
    P[ok] = (sums[c[ok]] - T[ok]) / k[ok, None]
    return P.astype(np.float32), (~ok).astype(np.float32)


def build_P(frame: pd.DataFrame, T: np.ndarray, retained: dict[str, np.ndarray] | None = None,
            codes: Codes | None = None) -> dict[str, np.ndarray]:
    assert_label_free(frame)
    codes = codes or Codes.from_frame(frame)
    out = {}
    for kind in ("author", "business"):
        cd, ne = codes.of(kind)
        ret = np.ones(len(frame), bool) if retained is None else retained[kind]
        out[f"P_{kind}"], out[f"P_{kind}_missing"] = neighbor_means(cd, ne, T, ret)
    return out


# --- natural context condition counts (L297) --------------------------------
def natural_groups(frame: pd.DataFrame) -> pd.DataFrame:
    """Other observed reviews by the same author/business in the full frame (target excluded)."""
    assert_label_free(frame)
    a = frame.groupby("user_id")["review_id"].transform("size") - 1
    b = frame.groupby("business_id")["review_id"].transform("size") - 1
    return pd.DataFrame({"review_id": frame["review_id"], "author_other": a, "business_other": b,
                         "author_group": _group(a, C.AUTHOR_GROUPS), "business_group": _group(b, C.BUSINESS_GROUPS)})


def _group(x: pd.Series, spec) -> pd.Series:
    out = pd.Series(pd.NA, index=x.index, dtype=object)
    for gid, lo, hi in spec:
        out[(x >= lo) & ((x <= hi) if hi is not None else True)] = gid
    return out


# --- preprocessing fitted on permitted training rows only (L85, L109, L337) ---
def standardize(X: np.ndarray, train_idx=None, *, state=None, return_state=False):
    """Train-row z-score; optionally retain/reuse the exact fitted transform (L85, L337)."""
    if state is None:
        mu = X[train_idx].mean(axis=0)
        sd = X[train_idx].std(axis=0)
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        state = {"mean": mu.tolist(), "scale": sd.tolist(), "dtype": str(mu.dtype)}
    mu = np.asarray(state["mean"], dtype=state["dtype"])
    sd = np.asarray(state["scale"], dtype=state["dtype"])
    result = ((X - mu) / sd).astype(np.float32)
    return (result, state) if return_state else result


# --- bundles (L92-106, L110, L493) --------------------------------------------
def raw_bundle(T: np.ndarray | None, R: pd.DataFrame, A: pd.DataFrame, P: dict | None) -> dict[str, np.ndarray]:
    """Raw (pre-imputation) blocks. B5 and B6 receive this exact object (L110, L493)."""
    b = {"R": R.to_numpy(np.float64), "A": A.to_numpy(np.float64)}
    if T is not None:
        b["T"] = np.asarray(T, np.float32)
    if P is not None:
        b["P"] = np.concatenate([P["P_author"], P["P_author_missing"][:, None],
                                 P["P_business"], P["P_business_missing"][:, None]], axis=1)
    return b


def model_inputs(model_id: str, bundle: dict[str, np.ndarray]) -> list[tuple[str, np.ndarray]]:
    """(block name, raw block) in registered order; KeyError if a required block is missing."""
    return [(b, bundle[b]) for b in C.MODELS[model_id]["inputs"] if b in ("T", "R", "A", "P")]


def train_medians(bundle: dict, train_idx: np.ndarray) -> dict[str, np.ndarray]:
    """Per-column train medians for blocks with missing values; all-missing column -> 0 (L109, L337)."""
    import warnings
    out = {}
    for k in ("R", "A"):
        if k in bundle:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[k] = np.nan_to_num(np.nanmedian(bundle[k][train_idx], axis=0), nan=0.0)
    return out


def imputed_blocks(model_id: str, bundle: dict, medians: dict) -> list[tuple[str, np.ndarray]]:
    out = []
    for name, b in model_inputs(model_id, bundle):
        b = np.asarray(b, np.float64)
        if name in medians:
            b = np.where(np.isnan(b), medians[name][None, :], b)
        out.append((name, b))
    return out


def array_hash(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def feature_manifest(regime: str, retention_id: str, mask_id: str, t_dim: int | None) -> list[dict]:
    """feature_manifest.json records (L112)."""
    base = dict(evaluation_regime=regime, retention_id=retention_id, mask_id=mask_id, uses_label_directly=False)
    rows = [dict(base, feature_name=c, source="focal review row", dtype="float", dimension=1,
                 fit_population="train rows (imputer/scaler)", aggregation_population="none (focal)",
                 target_included=True, time_availability="review time (own fields)",
                 missing_rule="train-median impute + explicit indicator") for c in R_COLUMNS]
    for kind in ("author", "business"):
        for s in A_STATS:
            rows.append(dict(base, feature_name=f"{kind}_{s}", source=f"{kind} incidences", dtype="float",
                             dimension=1, fit_population="train rows (imputer/scaler)",
                             aggregation_population="retained full observed context frame (label-free)",
                             target_included=False, time_availability="snapshot (retrospective)",
                             missing_rule="mean missing if 0 rated others; sd missing if <2"))
        if t_dim:
            rows.append(dict(base, feature_name=f"P_{kind}", source="frozen B2 encoder T", dtype="float32",
                             dimension=t_dim, fit_population="B2 trained on train labels",
                             aggregation_population="retained full observed context frame",
                             target_included=False, time_availability="snapshot (retrospective)",
                             missing_rule="zero vector + P_missing indicator"))
    if t_dim:
        rows.append(dict(base, feature_name="T", source="B2 encoder mean pool", dtype="float32", dimension=t_dim,
                         fit_population="B2 trained on train labels", aggregation_population="none (focal)",
                         target_included=True, time_availability="review time", missing_rule="empty text -> ''"))
    return rows
