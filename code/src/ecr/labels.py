"""Label mapping, P/N/U states, exclusion log (L31-49, Appendix B L469).

Labels live only in the registry; feature code never imports this module (L352, L463).
"""
from __future__ import annotations

import pandas as pd

from . import config as C


def build_registry(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (review_registry, exclusion_log, label_audit).

    - exact duplicate copies of a source review (same review_id, same content) collapse to one (L34)
    - same review_id with different labels -> unlabeled 'label_conflict' (L46)
    - label values outside the verified mapping -> unlabeled 'unverified_label' (L33, L48: never fill with 0)
    """
    ds = df["dataset_id"].iat[0]
    excl = []
    content = ["review_id", "user_id", "business_id", "rating", "text", "label_raw"]
    dup_copy = df.duplicated(subset=content, keep="first")
    for rid in df.loc[dup_copy, "review_id"]:
        excl.append(_ex(ds, rid, "duplicate_copy", "identical copy of a source review collapsed", "registry"))
    reg = df.loc[~dup_copy].copy()

    labels = reg.groupby("review_id")["label_raw"].nunique()
    conflict_ids = set(labels[labels > 1].index)
    dupkey = reg.duplicated("review_id", keep="first")
    for rid in reg.loc[dupkey, "review_id"]:
        rule = "label_conflict_copy" if rid in conflict_ids else "duplicate_key"
        excl.append(_ex(ds, rid, rule, "same review_id with differing content; first row kept", "registry"))
    reg = reg.loc[~dupkey].copy()

    as_int = pd.to_numeric(reg["label_raw"], errors="coerce")
    state = as_int.map(C.LABEL_MAPPING).fillna("unlabeled")
    reason = pd.Series("", index=reg.index)
    reason[state.eq("unlabeled")] = "unverified_label"
    is_conf = reg["review_id"].isin(conflict_ids)
    state[is_conf], reason[is_conf] = "unlabeled", "label_conflict"
    # L86 missing entity IDs: excluded from supervised cohort (no reliable links); 0 occur in audit.
    no_ent = reg["user_id"].isna() | reg["business_id"].isna()
    reason[no_ent & reason.eq("")] = "missing_entity_id"
    reg["label_state"] = state
    reg["evaluation_eligible"] = state.isin(["positive", "negative"]) & ~no_ent
    reg["exclusion_reason"] = reason
    # L48: unlabeled rows remain context nodes only when their entity links are reliable
    reg["context_node"] = ~no_ent
    for rid, why in zip(reg.loc[reason.ne(""), "review_id"], reason[reason.ne("")]):
        excl.append(_ex(ds, rid, why, f"excluded from supervised cohort: {why}", "labels"))

    audit = (reg.groupby(["label_raw", "label_state"]).size().rename("count").reset_index())
    audit.insert(0, "dataset_id", ds)
    audit["verified_meaning"] = audit["label_state"].map(
        {"positive": "suspicious (proxy, not adjudicated fraud)", "negative": "recommended/normal",
         "unlabeled": "no verified label"})
    audit["join_rows"], audit["conflicts"] = len(df), len(conflict_ids)
    audit["mapping_evidence"] = C.LABEL_MAPPING_EVIDENCE
    cols = ["dataset_id", "review_id", "user_id", "user_id_raw", "business_id", "date", "rating", "text",
            "text_missing", "label_raw", "label_state", "evaluation_eligible", "exclusion_reason",
            "context_node", "source_file_key"]
    return reg[cols].reset_index(drop=True), pd.DataFrame(excl, columns=_EX_COLS), audit


_EX_COLS = ["dataset_id", "source_key", "rule", "reason", "affected_cohort", "stage"]


def _ex(ds, rid, rule, reason, stage):
    return {"dataset_id": ds, "source_key": rid, "rule": rule, "reason": reason,
            "affected_cohort": "supervised+evaluation", "stage": stage}


def binary_labels(registry: pd.DataFrame, review_ids) -> pd.Series:
    """Evaluation-only label join: 1 positive, 0 negative; raises on unlabeled IDs (L47)."""
    st = registry.set_index("review_id").loc[list(review_ids), "label_state"]
    if not st.isin(["positive", "negative"]).all():
        raise ValueError("unlabeled review requested as supervised/evaluation label")
    return st.eq("positive").astype(int)
