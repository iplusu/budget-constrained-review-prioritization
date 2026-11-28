"""Split masks (L81-82, Appendix B L470-471)."""
import numpy as np
import pandas as pd
import pytest

from ecr import config as C
from ecr import labels as L
from ecr import split as S
from conftest import make_registry


@pytest.mark.parametrize("split_id", ["S0", "S1", "S2"])
def test_disjoint_union_context(registry, split_id):
    m = S.make_split(registry, split_id)
    checks = S.check_split(m, registry)
    assert all(checks.values())
    assert set(m.loc[m.split == "context", "review_id"]) == set(registry.loc[~registry.evaluation_eligible, "review_id"])


def test_ratios_stratified(registry):
    m = S.make_split(registry, "S0")
    for st, g in m[m.evaluation_eligible].groupby("label_state"):
        n = len(g)
        assert (g.split == "train").sum() == int(0.70 * n)
        assert (g.split == "validation").sum() == int(0.15 * n)


def test_deterministic_and_seed_dependent(registry):
    a, b = S.make_split(registry, "S0"), S.make_split(registry.sample(frac=1, random_state=1), "S0")
    sa = a.set_index("review_id")["split"]
    sb = b.set_index("review_id")["split"]
    assert sa.equals(sb.loc[sa.index])  # independent of row order
    assert not sa.equals(S.make_split(registry, "S1").set_index("review_id")["split"])
    assert a["split_seed"].iat[0] == C.SPLIT_SEEDS["S0"] and C.SPLIT_SEEDS["S0"] not in C.OPT_SEEDS


def test_check_split_catches_overlap(registry):
    m = S.make_split(registry, "S0")
    m.loc[m.index[m.split == "test"][0], "split"] = "context"
    with pytest.raises(AssertionError):
        S.check_split(m, registry)


def test_label_registry_conflicts_and_unknowns():
    df = make_registry(n=50, unlabeled=0)[["dataset_id", "review_id", "user_id", "user_id_raw", "business_id",
                                           "rating", "text", "label_raw", "source_file_key", "text_missing", "date"]]
    df.loc[3, "label_raw"] = "-1"                      # unverified value -> unlabeled, never 0
    dup = df.iloc[[5]].copy()
    dup["label_raw"] = "1" if df.loc[5, "label_raw"] == "0" else "0"   # conflicting copy
    copy = df.iloc[[7]].copy()                        # exact duplicate copy
    reg, excl, audit = L.build_registry(pd.concat([df, dup, copy], ignore_index=True))
    r = reg.set_index("review_id")
    assert r.loc["r0003", "label_state"] == "unlabeled" and r.loc["r0003", "exclusion_reason"] == "unverified_label"
    assert r.loc["r0005", "label_state"] == "unlabeled" and r.loc["r0005", "exclusion_reason"] == "label_conflict"
    assert reg.review_id.is_unique and len(reg) == 50
    assert {"duplicate_copy", "label_conflict_copy", "label_conflict", "unverified_label"} <= set(excl.rule)
    with pytest.raises(ValueError):
        L.binary_labels(reg, ["r0003"])
