"""Stage 12A retention checks (L332-348, Appendix B L494-499)."""
import numpy as np
import pandas as pd
import pytest

from ecr import config as C
from ecr import features as F
from ecr import retention as RT
from conftest import make_registry


def _masks(frame, seed=260101, split="S0"):
    vals = {k: RT.incidence_values(frame.dataset_id.iat[0], split, seed, RT.PATHWAY_OF[k], frame.review_id,
                                   frame[col]) for k, col in F.ENTITY_COLS.items()}
    return {lvl: RT.retained_masks(frame, split, lvl, seed, vals) for lvl in C.RETENTION_LEVELS}, vals


def test_hash_value_documented_encoding():
    v = RT.incidence_values("yelpchi_hotel", "S0", 260101, "author_review", ["r1"], ["u1"])[0]
    import hashlib
    d = hashlib.sha256("yelpchi_hotel|S0|260101|author_review|r1|u1".encode("utf-8")).digest()
    assert v == (int.from_bytes(d[:8], "big") >> 11) / 2 ** 53 and 0 <= v < 1


def test_nesting_and_endpoints(registry):
    frame = F.context_frame(registry)
    for seed in C.MASK_SEEDS:
        m, _ = _masks(frame, seed)
        assert RT.check_nesting(m)
        assert not m["C0"]["author"].any() and m["CFULL"]["business"].all()
        frac = m["CP"]["author"].mean()
        assert 0.15 < frac < 0.35  # p = 0.25 incidence retention


def test_masks_differ_by_seed_and_reproducible(registry):
    frame = F.context_frame(registry)
    a, _ = _masks(frame, 260101)
    b, _ = _masks(frame, 260102)
    a2, _ = _masks(frame, 260101)
    assert not np.array_equal(a["CP"]["author"], b["CP"]["author"])
    assert np.array_equal(a["CP"]["author"], a2["CP"]["author"])


def test_label_blind(registry):
    flipped = registry.copy()
    flipped["label_state"] = np.where(flipped.label_state == "positive", "negative", "positive")
    m1, _ = _masks(F.context_frame(registry))
    m2, _ = _masks(F.context_frame(flipped))
    for k in ("author", "business"):
        assert np.array_equal(m1["CP"][k], m2["CP"][k])
    with pytest.raises(ValueError):  # masks refuse frames carrying labels
        RT.retained_masks(registry, "S0", "CP", 260101)


def test_paired_reverse_edges(registry):
    frame = F.context_frame(registry)
    m, _ = _masks(frame)
    codes = F.Codes.from_frame(frame)
    for lvl in C.RETENTION_LEVELS:
        e = RT.edges_from_incidences(m[lvl], codes)
        assert RT.check_paired(e)
    assert all(v.shape[1] == 0 for v in RT.edges_from_incidences(m["C0"], codes).values())


def test_cfull_equals_main_inputs(registry):
    frame = F.context_frame(registry)
    m, _ = _masks(frame)
    T = np.random.default_rng(0).normal(size=(len(frame), 8)).astype(np.float32)
    A_main, P_main = F.build_A(frame), F.build_P(frame, T)
    A_full, P_full = F.build_A(frame, m["CFULL"]), F.build_P(frame, T, m["CFULL"])
    pd.testing.assert_frame_equal(A_main, A_full)
    for k in P_main:
        assert np.array_equal(P_main[k], P_full[k])


def test_c0_no_relational_access(registry):
    frame = F.context_frame(registry)
    m, _ = _masks(frame)
    T = np.ones((len(frame), 4), np.float32)
    A, P = F.build_A(frame, m["C0"]), F.build_P(frame, T, m["C0"])
    for k in ("author", "business"):
        assert (A[f"{k}_count"] == 0).all() and (A[f"{k}_access"] == 0).all()
        assert A[f"{k}_mean"].isna().all()
        assert not P[f"P_{k}"].any() and (P[f"P_{k}_missing"] == 1).all()


def test_cp_gating_matches_direct(registry):
    frame = F.context_frame(registry)
    m, _ = _masks(frame)
    A = F.build_A(frame, m["CP"])
    ret = m["CP"]["business"]
    for r in range(0, len(frame), 17):
        if not ret[r]:
            assert A.business_count[r] == 0 and A.business_access[r] == 0
            continue
        nb = (frame.business_id == frame.business_id[r]) & ret
        nb[r] = False
        assert A.business_count[r] == nb.sum()


def test_hidden_context_perturbation_does_not_change_focal_inputs(registry):
    """Change covariates reachable only through removed links; restricted focal inputs stay fixed (L348)."""
    frame = F.context_frame(registry)
    m, _ = _masks(frame)
    T = np.random.default_rng(1).normal(size=(len(frame), 6)).astype(np.float32)
    A0, P0 = F.build_A(frame, m["CP"]), F.build_P(frame, T, m["CP"])
    hidden = ~m["CP"]["author"] & ~m["CP"]["business"]  # reviews whose both incidences are removed
    assert hidden.any()
    f2 = frame.copy()
    f2.loc[hidden, "rating"] = 1.0
    T2 = T.copy()
    T2[hidden] += 100.0
    A1, P1 = F.build_A(f2, m["CP"]), F.build_P(f2, T2, m["CP"])
    keep = ~hidden
    pd.testing.assert_frame_equal(A0[keep].reset_index(drop=True), A1[keep].reset_index(drop=True))
    for k in P0:
        assert np.array_equal(P0[k][keep], P1[k][keep])


def test_access_profile_and_manifest(registry):
    frame = F.context_frame(registry)
    m, vals = _masks(frame)
    A = F.build_A(frame, m["CP"])
    prof = RT.access_profile(A, "CP", "m260101", np.ones(len(frame), bool))
    assert 0 <= prof["isolated_share"] <= 1
    row = RT.mask_manifest_row(frame, "S0", "CP", 260101, m["CP"], "impl")
    assert row["retained_author_review"] == m["CP"]["author"].sum()
    tab = RT.incidence_table(frame, "S0", "CP", 260101, vals, m["CP"])
    assert len(tab) == 2 * len(frame) and tab.retained.sum() == sum(v.sum() for v in m["CP"].values())
