"""Artifact writers with Appendix C minimum-content contracts (L507-582) and report assembly.

Reporting reads saved result files only and never selects policies (L463).
"""
from __future__ import annotations

import json
import fcntl
import os
from contextlib import contextmanager
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from . import config as C

# Minimum columns per tabular artifact (Appendix C).
CONTRACTS = {
    "label_audit.csv": ["dataset_id", "label_raw", "label_state", "count", "verified_meaning", "join_rows",
                        "conflicts", "mapping_evidence"],
    "review_registry.parquet": ["dataset_id", "review_id", "user_id", "business_id", "date", "label_raw",
                                "label_state", "evaluation_eligible", "exclusion_reason", "source_file_key"],
    "split_manifest.parquet": ["dataset_id", "data_version", "split_id", "review_id", "split", "label_state",
                               "user_id", "business_id", "evaluation_eligible"],
    "dataset_profile.csv": ["dataset_id", "metric", "context_frame", "value", "definition", "support_count"],
    "overlap_audit.csv": ["dataset_pair", "entity_type", "comparison_method", "resolvability", "overlap_count",
                          "denominator_a", "denominator_b", "limitations"],
    "exclusion_log.csv": ["dataset_id", "source_key", "rule", "reason", "affected_cohort", "stage"],
    "retained_incidences.parquet": ["dataset_id", "split_id", "level", "mask_id", "review_id", "entity_id",
                                    "entity_type", "hash_value", "retained", "incidence_key"],
    "context_access_profile.csv": ["dataset_id", "split_id", "level", "mask_id", "isolated_share", "definition"],
    "run_registry.csv": ["run_id", "dataset_id", "split_id", "seed", "model_id", "evaluation_regime",
                         "retention_id", "mask_id", "representation", "pathway", "config_hash", "feature_hash",
                         "edge_hash", "checkpoint", "environment", "runtime_s", "status", "failure_reason"],
    "tuning_log.csv": ["config_id", "tuning_seed", "val_AP", "selected"],
    "review_scores.parquet": ["run_id", "review_id", "partition", "raw_score", "evaluation_eligible"],
    "fusion_selection.csv": ["dataset_id", "split_id", "seed", "family", "objective", "budget", "component_T",
                             "component_X", "transform", "alpha", "val_value", "tie_rule"],
    "policy_selection.csv": ["dataset_id", "split_id", "seed", "pool_id", "objective", "budget",
                             "selected_family", "selected_model", "alpha", "val_value"],
    "budget_metrics.csv": ["dataset_id", "split_id", "seed", "run_or_policy", "scope", "condition", "budget",
                           "n_eval", "positives", "k", "TP", "precision", "recall", "lift", "ceiling", "coarse_queue"],
    "ranking_metrics.csv": ["dataset_id", "split_id", "seed", "run_or_policy", "scope", "condition", "AP", "ROC_AUC"],
    "queue_overlap.csv": ["dataset_id", "split_id", "seed", "component_a", "component_b", "budget", "overlap",
                          "unique_a", "unique_b", "pos_overlap", "pos_unique_a", "pos_unique_b"],
    "queue_turnover.csv": ["dataset_id", "split_id", "seed", "first", "comparator", "budget", "k", "entering",
                           "leaving", "entering_pos", "leaving_pos", "delta_TP"],
    "contrast_summary.csv": ["dataset_id", "split_id", "contrast_id", "first", "comparator", "metric", "budget",
                             "mean_difference", "seed_sd", "user_lo", "user_hi", "business_lo", "business_hi",
                             "crossed_lo", "crossed_hi", "user_n_valid", "business_n_valid", "crossed_n_valid"],
    "paired_bootstrap.parquet": ["scheme", "replicate", "contrast_id", "metric", "budget", "estimate", "valid",
                                 "invalid_reason"],
    "selection_stability.csv": ["scheme", "kind", "selector", "selected", "count", "frequency"],
    "context_contrasts.csv": ["dataset_id", "split_id", "contrast_id", "graph", "comparator", "metric", "budget",
                              "mean_difference", "n_seeds", "n_masks"],
    "graph_value_assessment.csv": ["dataset_id", "budget", "scope", "comparator_pool", "first", "comparator",
                                   "extra_TP", "precision_gap", "intervals", "added_time_s", "added_memory_GB",
                                   "support", "evidence", "unmeasured_adoption_costs"],
    "cross_dataset_summary.csv": ["explanation_id", "dataset_id", "contrast_id", "scope", "metric", "budget",
                                  "mean_difference", "intervals", "interpretation"],
    "compute_costs.csv": ["dataset_id", "split_id", "seed", "run_id", "model_id", "evaluation_regime",
                          "retention_id", "mask_id", "hardware", "runtime_s", "peak_mem_GB", "timing_boundary"],
}


@contextmanager
def _atomic_target(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        tmp.replace(path)
        # L543/556: durable publication, including ancestry created by callers before this write.
        # ponytail: sync all ancestors; track created directories only if this becomes a bottleneck.
        from .models.checkpoints import fsync_dir
        for parent in path.resolve().parents:
            fsync_dir(parent)
    finally:
        tmp.unlink(missing_ok=True)


def write(df: pd.DataFrame, path: Path, contract: str | None = None) -> Path:
    """Write a tabular artifact after checking its contract columns are present."""
    name = contract or path.name
    missing = [c for c in CONTRACTS.get(name, []) if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing contract columns {missing}")
    with _atomic_target(path) as tmp:
        if path.suffix == ".parquet":
            df.to_parquet(tmp, index=False)
        else:
            df.to_csv(tmp, index=False)
    return path


def write_json(obj, path: Path) -> Path:
    with _atomic_target(path) as tmp:
        tmp.write_text(json.dumps(obj, indent=1, default=_jsonable))
    return path


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def append_csv(df: pd.DataFrame, path: Path, contract: str | None = None) -> None:
    """Append rows (run_registry, tuning_log); contract checked on every write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(f".{path.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            df = pd.concat([pd.read_csv(path, float_precision="round_trip"), df], ignore_index=True)
        write(df, path, contract)


def read_contrasts(path: Path) -> pd.DataFrame:
    """L303/582: lossless textual identities; undefined numeric cells remain numeric NA."""
    numeric = ["mean_difference", "seed_sd", "n_seeds", "n_masks", "k", "extra_TP",
               *[f"{s}_{k}" for s in C.BOOTSTRAP_SCHEMES for k in ("lo", "hi", "n_valid", "invalid_rate")]]
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in set(numeric) & set(df):
        df[col] = pd.to_numeric(df[col].mask(df[col].isin(["", "NA", "nan"])), errors="raise")
    for col in ("coarse_queue", "support_limited"):
        if col in df:
            df[col] = df[col].map({"True": True, "False": False, "": False})
            if df[col].isna().any():
                raise ValueError(f"invalid support flag: {col}")
    return df


def support_reason(row: pd.Series) -> str:
    reasons = []
    if row.get("coarse_queue", False) == True:
        reasons.append("coarse_queue")
    if row.get("support_limited", False) == True:
        reasons.append("support_limited")
    for s in C.BOOTSTRAP_SCHEMES:
        if not row.get(f"{s}_n_valid", 0) > 0:
            reasons.append(f"{s}: no valid replicates")
        elif any(pd.isna(row.get(f"{s}_{k}", np.nan)) for k in ("lo", "hi")):
            reasons.append(f"{s}: undefined interval")
    return "; ".join(reasons)


# --- evidence classification (L274, L307) -------------------------------------
def evidence(row: pd.Series) -> str:
    """favors_first / favors_comparator only when all three scheme intervals exclude zero in the same
    direction; any interval containing zero -> uncertain (never 'equivalent'); coarse/invalid -> lacks support."""
    if support_reason(row):
        return "lacks_support"
    los = [row[f"{s}_lo"] for s in C.BOOTSTRAP_SCHEMES]
    his = [row[f"{s}_hi"] for s in C.BOOTSTRAP_SCHEMES]
    if any(pd.isna(v) for v in los + his):
        return "lacks_support"
    if all(lo > 0 for lo in los):
        return "favors_first"
    if all(hi < 0 for hi in his):
        return "favors_comparator"
    return "uncertain"


def graph_value_assessment(contrasts: pd.DataFrame, costs: pd.DataFrame | None) -> pd.DataFrame:
    """One row per dataset/budget/scope for graph-policy premium and graph-vs-summary contrasts (L274)."""
    keep = contrasts["contrast_id"].isin(["GRAPH_POLICY_PREMIUM", "GRAPH_G1_B5", "GRAPH_G2_B5", "GRAPH_G1_B6",
                                          "GRAPH_G2_B6", "CTX_FULL_NONE"])
    rows = []
    for _, r in contrasts[keep].iterrows():
        t_add = m_add = np.nan
        reason = "no measured costs"
        if costs is not None and len(costs):
            # L272: never use family-wide means or a command wall time as separated measured costs.
            from .cli import Paths, run_identity
            times = ["preprocessing_s", "context_summary_s", "graph_construction_s", "train_s", "inference_s"]
            try:
                first, comp = json.loads(r["first_runs"]), json.loads(r["comparator_runs"])
                if set(first) != set(comp) or not first:
                    raise ValueError("incomplete seed/component cost identities")
                latest = costs.drop_duplicates(["dataset_id", "split_id", "run_id"], keep="last")
                delta, memory = [], []
                for seed in first:
                    if len(first[seed]) != 1 or len(comp[seed]) != 1:
                        raise ValueError("multi-level contrast or policy composition not cost-resolved")
                    pair = []
                    for name in (first[seed][0], comp[seed][0]):
                        identity = run_identity(Paths(Path("."), r["dataset_id"], r["split_id"]), name)
                        if identity["seed"] != int(seed):
                            raise ValueError("cost seed mismatch")
                        sub = latest
                        for k, v in identity.items():
                            sub = sub[sub[k] == v]
                        if len(sub) != 1 or sub.iloc[0]["status"] != "completed":
                            raise ValueError("missing or failed exact run costs")
                        pair.append(sub.iloc[0])
                    a, b = pair
                    if (a.model_id in C.T_DEPENDENT) != (b.model_id in C.T_DEPENDENT):
                        raise ValueError("encoder dependency costs not resolved")
                    if a.hardware != b.hardware or a.timing_boundary != b.timing_boundary:
                        raise ValueError("incomparable hardware or timing boundaries")
                    if not np.isfinite(np.asarray([a[times], b[times]], dtype=float)).all():
                        raise ValueError("incomplete measured timing components")
                    delta.append(float(a[times].sum() - b[times].sum()))
                    memory.append(float(a.peak_mem_GB - b.peak_mem_GB))
                t_add = float(np.mean(delta))
                if np.isfinite(memory).all():
                    m_add = float(np.mean(memory))
                reason = "" if np.isfinite(m_add) else "peak memory not measured on matching boundaries"
            except (KeyError, TypeError, ValueError, RuntimeError) as e:
                reason = f"unavailable exact component costs: {e}"
        rows.append({**r.to_dict(), "dataset_id": r["dataset_id"], "budget": r["budget"], "metric": r["metric"],
                     "scope": "controlled_retention" if r["contrast_id"].startswith("CTX") else "full_context",
                     "comparator_pool": r["contrast_id"], "first": r["first"], "comparator": r["comparator"],
                     "k": r.get("k"), "extra_TP": r.get("extra_TP"),
                     "precision_gap": r["mean_difference"] if r["metric"] == "precision" else np.nan,
                     "intervals": "; ".join(f"{s}[{r[f'{s}_lo']:.4f},{r[f'{s}_hi']:.4f}]" for s in C.BOOTSTRAP_SCHEMES),
                     "added_time_s": t_add, "added_memory_GB": m_add, "cost_reason": reason,
                     "support": ("coarse_queue" if r.get("coarse_queue", False) == True else
                                 "support_limited" if support_reason(r) else "ok"),
                     "support_reason": support_reason(r),
                     "evidence": evidence(r),
                     "unmeasured_adoption_costs": "investigation time, deployment/maintenance, value of "
                                                  "adjudicated discoveries, error consequences (L27, L273)"})
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=CONTRACTS["graph_value_assessment.csv"])


EXPLANATION_OF = {"INFO_RA": "E1", "INFO_P": "E1", "INFO_P_TREE": "E1", "GRAPH_G1_B5": "E2", "GRAPH_G2_B5": "E2",
                  "GRAPH_G1_B6": "E2", "GRAPH_G2_B6": "E2", "ARCH": "E2", "CTX_FULL_NONE": "E2",
                  "CTX_PARTIAL_NONE": "E2", "CTX_FULL_PARTIAL": "E2", "FUSION_STANDALONE": "E3",
                  "FUSION_CONTROL": "E3", "POLICY_SWITCH": "E3", "GRAPH_POLICY_PREMIUM": "E3"}


def cross_dataset_summary(contrasts: pd.DataFrame) -> pd.DataFrame:
    """Side-by-side alignment without pooling (L305-307)."""
    df = contrasts.copy()
    df["explanation_id"] = df["contrast_id"].map(EXPLANATION_OF).fillna("other")
    if "scope" not in df:
        df["scope"] = np.where(df["contrast_id"].str.startswith("CTX"), "controlled_retention", "global_queue")
    df["intervals"] = df.apply(lambda r: "; ".join(f"{s}[{r[f'{s}_lo']:.4f},{r[f'{s}_hi']:.4f}]"
                                                   for s in C.BOOTSTRAP_SCHEMES), axis=1)
    df["support_reason"] = df.apply(support_reason, axis=1)
    df["interpretation"] = df.apply(evidence, axis=1).map(
        {"favors_first": "supporting pattern (if predicted positive)", "favors_comparator": "opposing pattern",
         "uncertain": "uncertain", "lacks_support": "support limited"})
    # L567/577/581: retain exact first/comparator, per-seed run/policy refs, masks and scope.
    return df.sort_values([c for c in ("explanation_id", "contrast_id", "graph", "first", "comparator",
                                       "scope", "metric", "budget", "dataset_id", "split_id") if c in df])
