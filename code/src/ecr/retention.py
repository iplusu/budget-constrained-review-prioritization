"""Stage 12A incidence retention (L315-349).

An incidence is one review-entity association; its forward and reverse edges are one unit (L332).
Masks never receive labels, scores, or errors: no function here takes a label argument (L332, L495).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .features import ENTITY_COLS, assert_label_free

PATHWAY_OF = {"author": "author_review", "business": "review_business"}


def incidence_values(dataset_id: str, split_id: str, mask_seed: int, pathway: str,
                     review_ids, entity_ids) -> np.ndarray:
    """SHA256-derived value in [0,1) of 'dataset|split|mask_seed|pathway|review|entity' (UTF-8, L332)."""
    return np.array([C.hash_unit(dataset_id, split_id, mask_seed, pathway, r, e)
                     for r, e in zip(review_ids, entity_ids)], dtype=np.float64)


def mask_id(level: str, mask_seed: int | None) -> str:
    return f"m{mask_seed}" if level == "CP" else C.DETERMINISTIC_MASK_ID  # L508


def retained_masks(frame: pd.DataFrame, split_id: str, level: str, mask_seed: int | None = None,
                   values: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Boolean retained-incidence arrays per entity kind (aligned with frame rows).

    C0 retains nothing, CFULL everything (deterministic endpoints); CP retains value < p (L332).
    Missing entity IDs have no incidence. Using the same hash value for every p makes levels nested.
    """
    assert_label_free(frame)
    p = C.RETENTION_LEVELS[level]
    out = {}
    for kind, col in ENTITY_COLS.items():
        has = frame[col].notna().to_numpy()
        if level == "CFULL":
            out[kind] = has.copy()
        elif level == "C0":
            out[kind] = np.zeros(len(frame), bool)
        else:
            v = values[kind] if values is not None else incidence_values(
                frame["dataset_id"].iat[0], split_id, mask_seed, PATHWAY_OF[kind], frame["review_id"], frame[col])
            out[kind] = has & (v < p)
    return out


def incidence_table(frame: pd.DataFrame, split_id: str, level: str, mask_seed: int | None,
                    values: dict[str, np.ndarray], retained: dict[str, np.ndarray]) -> pd.DataFrame:
    """retained_incidences.parquet rows (Appendix C L533): one record pairs both edge directions."""
    parts = []
    for kind, col in ENTITY_COLS.items():
        parts.append(pd.DataFrame({
            "dataset_id": frame["dataset_id"], "split_id": split_id, "level": level,
            "retention_fraction": C.RETENTION_LEVELS[level], "mask_id": mask_id(level, mask_seed),
            "mask_seed": mask_seed if level == "CP" else pd.NA, "review_id": frame["review_id"],
            "entity_id": frame[col], "entity_type": kind, "pathway": PATHWAY_OF[kind],
            "hash_value": values[kind], "retained": retained[kind],
            "incidence_key": frame["review_id"].astype(str) + C.HASH_DELIMITER + frame[col].astype(str),
            "directions": "forward+reverse"}))
    return pd.concat(parts, ignore_index=True)


def access_profile(A: pd.DataFrame, level: str, mask: str, cohort: np.ndarray) -> dict:
    """context_access_profile.csv row: realized accessible counts and isolated share (L333, L346)."""
    ac, bc = A["author_count"].to_numpy(), A["business_count"].to_numpy()
    iso = (ac == 0) & (bc == 0)
    return {"level": level, "mask_id": mask, "n_reviews": len(A), "n_cohort": int(cohort.sum()),
            "isolated_share": float(iso.mean()), "isolated_share_cohort": float(iso[cohort].mean()),
            "author_access_share": float((ac > 0).mean()), "business_access_share": float((bc > 0).mean()),
            "author_count_mean": float(ac.mean()), "author_count_p90": float(np.quantile(ac, 0.9)),
            "business_count_mean": float(bc.mean()), "business_count_p90": float(np.quantile(bc, 0.9)),
            "definition": "accessible = other reviews whose incidence with the same entity is retained, "
                          "only when the focal incidence is retained; isolated = 0 author and 0 business"}


def check_nesting(masks_by_level: dict[str, dict[str, np.ndarray]]) -> bool:
    """C0 ⊂ CP ⊂ CFULL per entity kind within one mask (L333, L495)."""
    for kind in ENTITY_COLS:
        c0, cp, cf = (masks_by_level[l][kind] for l in ("C0", "CP", "CFULL"))
        if (c0 & ~cp).any() or (cp & ~cf).any():
            return False
    return True


def edges_from_incidences(retained: dict[str, np.ndarray], codes) -> dict[tuple, np.ndarray]:
    """Directed edge index per relation from retained incidences; reverse edges come from the same
    records, so they are paired by construction (L106, L332)."""
    out = {}
    for kind, (rel_f, rel_r) in {"author": (("user", "writes", "review"), ("review", "written_by", "user")),
                                 "business": (("business", "has", "review"), ("review", "about", "business"))}.items():
        cd, _ = codes.of(kind)
        r = np.flatnonzero(retained[kind] & (cd >= 0))
        out[rel_f] = np.vstack([cd[r], r])
        out[rel_r] = np.vstack([r, cd[r]])
    return out


def check_paired(edges: dict[tuple, np.ndarray]) -> bool:
    pairs = [(("user", "writes", "review"), ("review", "written_by", "user")),
             (("business", "has", "review"), ("review", "about", "business"))]
    for f, r in pairs:
        a = set(map(tuple, edges[f].T))
        b = set(map(tuple, edges[r][::-1].T))
        if a != b:
            return False
    return True


def mask_manifest_row(frame, split_id, level, mask_seed, retained, impl_hash: str) -> dict:
    """context_mask_manifest.json entry (Appendix C L531)."""
    from .features import array_hash
    row = {"dataset_id": frame["dataset_id"].iat[0], "split_id": split_id, "level": level,
           "retention_p": C.RETENTION_LEVELS[level], "mask_seed": mask_seed, "mask_id": mask_id(level, mask_seed),
           "edge_hash": array_hash(retained["author"], retained["business"]), "implementation_hash": impl_hash,
           "hash_encoding": f"sha256({C.HASH_ENCODING}, delimiter={C.HASH_DELIMITER!r}) of "
                            "dataset|split|mask_seed|pathway|review_id|entity_id; top 53 bits / 2^53",
           "label_blind": "mask function signature excludes labels; verified by label-permutation test"}
    for kind in ENTITY_COLS:
        row[f"original_{PATHWAY_OF[kind]}"] = int(frame[ENTITY_COLS[kind]].notna().sum())
        row[f"retained_{PATHWAY_OF[kind]}"] = int(retained[kind].sum())
    return row
