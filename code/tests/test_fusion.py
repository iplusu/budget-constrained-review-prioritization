"""Fusion endpoints, ECDF midrank, alpha/policy tie rules (L208-245, Appendix B L484-485, L502-505)."""
import numpy as np
import pytest

from ecr import config as C
from ecr import evaluation as E
from ecr import selection as S


def _pop(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.15).astype(int)
    ids = np.array([f"r{i}" for i in range(n)])
    return y, ids, E.tie_keys("ds", ids), rng


def test_alpha_grid_registered():
    assert len(C.ALPHA_GRID) == 21 and C.ALPHA_GRID[0] == 0.0 and C.ALPHA_GRID[-1] == 1.0
    assert np.allclose(np.diff(C.ALPHA_GRID), 0.05)
    assert max(C.ALPHA_GRID_ACTIVE) == 0.95


def test_ecdf_midrank_hand_values():
    e = S.ECDF.fit([1.0, 2.0, 2.0, 3.0])
    np.testing.assert_allclose(e([0.5, 1.0, 2.0, 2.5, 3.0, 9.0]), [0, 0.125, 0.5, 0.75, 0.875, 1.0])
    ew = S.ECDF.fit([1.0, 2.0], weights=[3, 1])  # weighted == duplicated
    np.testing.assert_allclose(ew([1.0, 2.0]), S.ECDF.fit([1, 1, 1, 2])([1.0, 2.0]))


def test_endpoints_reproduce_raw_scores_order_queues():
    y, ids, keys, rng = _pop()
    sT_val, sX_val = rng.normal(size=400), rng.normal(size=400)
    sT_te, sX_te = rng.normal(size=400), np.round(rng.normal(size=400), 1)  # ties in raw X
    eT, eX = S.ECDF.fit(sT_val), S.ECDF.fit(sX_val)
    for a, raw in ((0.0, sX_te), (1.0, sT_te)):
        f = S.fuse(a, sT_te, sX_te, eT, eX)
        assert np.array_equal(f, raw)
        assert np.array_equal(E.queue_order(f, keys, ids), E.queue_order(raw, keys, ids))
        assert E.average_precision(y, f) == E.average_precision(y, raw)
    # the ECDF step function would introduce new ties: transformed != raw ordering in general
    coarse = S.ECDF.fit(np.r_[-10, 10])
    assert len(np.unique(coarse(sX_te))) < len(np.unique(sX_te))


def test_alpha_selection_tie_rules():
    # constant objective/AP across alphas -> endpoint proximity then ascending alpha => alpha 0
    table = [(a, {S.AP: 0.5, ("precision", "0.1"): 0.3}) for a in C.ALPHA_GRID]
    assert S.choose_alpha(table, ("precision", "0.1"))[0] == 0.0
    # equal primary, AP breaks tie
    table = [(a, {S.AP: 0.5 + (a == 0.4) * 0.1, ("precision", "0.1"): 0.3}) for a in C.ALPHA_GRID]
    assert S.choose_alpha(table, ("precision", "0.1"))[0] == 0.4
    # equal primary & AP at 0.3 and 0.9 -> 0.9 is closer to endpoint 1
    table = [(a, {S.AP: 0.9 if a in (0.3, 0.9) else 0.1, ("precision", "0.1"): 0.3}) for a in C.ALPHA_GRID]
    assert S.choose_alpha(table, ("precision", "0.1"))[0] == 0.9


def test_aliases_and_registry_include_b6():
    ap = {"B4a": 0.3, "B4b": 0.3, "B5": 0.2, "B6": 0.35, "G1": 0.4, "G2": 0.4}
    al = S.resolve_aliases(ap)
    assert al == {"B4": "B4a", "N": "B6", "G": "G1"}  # ties -> registered order
    assert "B6" in C.ALIASES["N"] and "B6" in C.STANDALONE_POOL and "B6" in C.NONGRAPH_POLICY_POOL
    assert C.POLICY_ORDER == ("B1", "B2", "B3", "B4", "B5", "B6", "G1", "G2", "F_G", "F_N")
    assert set(C.MODELS["B5"]["inputs"]) == set(C.MODELS["B6"]["inputs"])


def _scores(y, rng):
    sig = y * 1.0
    return {m: sig * q + rng.normal(size=len(y)) for m, q in
            {"B1": .5, "B2": 1.0, "B3": .3, "B4a": .8, "B4b": .9, "B5": 1.0, "B6": 1.1, "G1": 1.2, "G2": .7}.items()}


def test_run_selection_full_records():
    y, ids, keys, rng = _pop(600)
    val = _scores(y, rng)
    rec = S.run_selection(val, S.EvalPop(y, keys, ids))
    assert not rec["reduced_pool"]
    pools = {(p["pool_id"], p["objective"], p["budget"]) for p in rec["policies"]}
    assert ("fixed_policy", "mean_lift_fixed", ",".join(C.FIXED_POLICY_BUDGETS)) in pools
    for b in C.BUDGETS:
        assert ("budget_specific_policy", "precision", b) in pools
    for f in rec["fusion"]:
        if f["family"] == "F_G_active":
            assert f["alpha"] < 1.0  # positive graph coefficient (L243)
        assert f["component_X"] in ("G1", "G2", rec["aliases"]["N"])
    graph = [p for p in rec["policies"] if p["pool_id"] == "graph_policy"]
    assert all(p["selected_family"] in C.GRAPH_POLICY_POOL for p in graph)
    nongraph = [p for p in rec["policies"] if p["pool_id"] == "nongraph_policy"]
    assert all(p["selected_family"] in C.NONGRAPH_POLICY_POOL for p in nongraph)


def test_missing_candidate_must_be_explicit():
    y, ids, keys, rng = _pop()
    val = _scores(y, rng)
    del val["G2"]
    with pytest.raises(ValueError):
        S.run_selection(val, S.EvalPop(y, keys, ids))
    assert S.run_selection(val, S.EvalPop(y, keys, ids), reduced_pool=True)["missing_candidates"] == ["G2"]


def test_apply_policy_endpoint_and_interior():
    y, ids, keys, rng = _pop()
    val, test = _scores(y, rng), _scores(y, rng)
    al = {"B4": "B4b", "N": "B6", "G": "G1"}
    assert np.array_equal(S.apply_policy({"family": "F_G", "alpha": 1.0}, val, test, al), test["B2"])
    assert np.array_equal(S.apply_policy({"family": "F_N", "alpha": 0.0}, val, test, al), test["B6"])
    mid = S.apply_policy({"family": "F_G", "alpha": 0.5}, val, test, al)
    assert mid.min() >= 0 and mid.max() <= 1
