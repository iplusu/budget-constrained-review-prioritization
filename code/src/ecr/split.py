"""Stage 3 partitions (L81-87): versioned 70/15/15 stratified splits with saved membership."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import config as C


def make_split(registry: pd.DataFrame, split_id: str, data_version: str = "v1") -> pd.DataFrame:
    """Return split_manifest rows (Appendix C L519) for every registry review.

    Within each verified class, eligible reviews are ordered by SHA256(dataset|split_id|split_seed|review_id)
    (process/version independent) and cut at floor(0.70 n) / floor(0.15 n); the remainder is test (L81).
    Unlabeled reliable rows get split=context, evaluation_eligible=False (L82); unreliable rows split=excluded.
    """
    ds = registry["dataset_id"].iat[0]
    seed = C.SPLIT_SEEDS[split_id]
    split = pd.Series("excluded", index=registry.index, dtype=object)
    split[registry["context_node"] & ~registry["evaluation_eligible"]] = "context"
    elig = registry[registry["evaluation_eligible"]]
    for _, grp in elig.groupby("label_state"):
        keys = np.array([C.stable_hash_hex(ds, split_id, seed, r) for r in grp["review_id"]])
        order = grp.index.to_numpy()[np.lexsort((grp["review_id"].to_numpy(), keys))]
        n = len(order)
        n_tr, n_va = math.floor(C.SPLIT_RATIOS[0] * n), math.floor(C.SPLIT_RATIOS[1] * n)
        split[order[:n_tr]] = "train"
        split[order[n_tr:n_tr + n_va]] = "validation"
        split[order[n_tr + n_va:]] = "test"
    return pd.DataFrame({
        "dataset_id": ds, "data_version": data_version, "split_id": split_id, "split_seed": seed,
        "review_id": registry["review_id"], "split": split, "label_state": registry["label_state"],
        "user_id": registry["user_id"], "business_id": registry["business_id"],
        "evaluation_eligible": registry["evaluation_eligible"],
    })


def check_split(manifest: pd.DataFrame, registry: pd.DataFrame) -> dict:
    """Appendix B L471: disjoint train/val/test; union = eligible cohort; context rows in none."""
    sets = {s: set(manifest.loc[manifest["split"] == s, "review_id"]) for s in ("train", "validation", "test")}
    cohort = set(registry.loc[registry["evaluation_eligible"], "review_id"])
    ctx = set(manifest.loc[manifest["split"] == "context", "review_id"])
    checks = {
        "disjoint": not (sets["train"] & sets["validation"] or sets["train"] & sets["test"]
                         or sets["validation"] & sets["test"]),
        "union_equals_cohort": set().union(*sets.values()) == cohort,
        "context_in_no_partition": not (ctx & set().union(*sets.values())),
        "context_not_eligible": not manifest.loc[manifest["split"] == "context", "evaluation_eligible"].any(),
    }
    if not all(checks.values()):
        raise AssertionError(f"split check failed: {checks}")
    return checks


def membership(manifest: pd.DataFrame, part: str) -> np.ndarray:
    """Boolean mask over manifest rows (canonical registry order) for one partition."""
    return (manifest["split"] == part).to_numpy()
