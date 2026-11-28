"""Queue construction (L221-222, Appendix B L480-481, L486-489)."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ecr import evaluation as E
from ecr.resampling import entity_codes, replicate_weights


def _pop(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.array([f"rev_{i}" for i in range(n)])
    return rng.integers(0, 2, n), rng.integers(0, 10, n) / 10.0, ids  # heavy ties


@pytest.mark.parametrize("budget", ["0.001", "0.005", "0.01", "0.02", "0.05", "0.10", "0.20"])
def test_exact_k(budget):
    y, s, ids = _pop()
    keys = E.tie_keys("ds", ids)
    m = E.budget_metrics(y, s, keys, ids, budget)
    take = E.queue_take(E.queue_order(s, keys, ids), m["k"])
    assert take.sum() == m["k"] == E.budget_k(budget, 1000)
    assert m["TP"] <= min(m["k"], m["positives"])


def test_tie_order_hash_then_id():
    ids = np.array(["b", "a", "c"])
    keys = E.tie_keys("ds", ids)
    order = E.queue_order(np.zeros(3), keys, ids)
    assert list(ids[order]) == list(ids[np.argsort(keys)])
    # identical hash keys fall back to review_id
    order = E.queue_order(np.zeros(3), np.array(["k", "k", "k"]), ids)
    assert list(ids[order]) == ["a", "b", "c"]


def test_ties_reproducible_across_processes():
    _, s, ids = _pop(200)
    code = ("import numpy as np, sys; from ecr import evaluation as E\n"
            "ids=np.array([f'rev_{i}' for i in range(200)]); rng=np.random.default_rng(0);"
            "rng.integers(0,2,200); s=rng.integers(0,10,200)/10.0\n"
            "print(','.join(map(str,E.queue_order(s,E.tie_keys('ds',ids),ids))))")
    outs = set()
    for hseed in ("1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=hseed, PYTHONPATH="src")
        outs.add(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                check=True).stdout.strip())
    local = ",".join(map(str, E.queue_order(s, E.tie_keys("ds", ids), ids)))
    assert outs == {local}


def test_precision_ceiling_and_saturation():
    y = np.r_[np.ones(3, int), np.zeros(97, int)]
    s = np.linspace(1, 0, 100)
    ids = np.array([f"r{i}" for i in range(100)])
    m = E.budget_metrics(y, s, E.tie_keys("d", ids), ids, "0.20")
    assert m["k"] == 20 and m["ceiling"] == pytest.approx(3 / 20) and m["recall"] == 1.0


def _explicit(y, s, ids, w):
    rep = np.repeat(np.arange(len(y)), w)
    return y[rep], s[rep], ids[rep]


@pytest.mark.parametrize("budget", ["0.01", "0.05", "0.10", "0.20"])
def test_integer_weights_equal_explicit_duplication(budget):
    rng = np.random.default_rng(3)
    y, s, ids = _pop(300, 3)
    w = rng.integers(0, 4, 300)
    keys = E.tie_keys("ds", ids)
    mw = E.budget_metrics(y, s, keys, ids, budget, weights=w)
    yd, sd, idd = _explicit(y, s, ids, w)
    md = E.budget_metrics(yd, sd, E.tie_keys("ds", idd), idd, budget)
    for f in ("n_eval", "positives", "k", "TP", "precision", "recall", "lift"):
        assert mw[f] == pytest.approx(md[f]), f
    assert E.average_precision(y, s, w) == pytest.approx(E.average_precision(yd, sd))
    assert E.roc_auc(y, s, w) == pytest.approx(E.roc_auc(yd, sd))


def test_partially_used_boundary_row():
    y = np.array([1, 0, 1])
    s = np.array([0.9, 0.5, 0.1])
    ids = np.array(["a", "b", "c"])
    w = np.array([1, 5, 1])  # W=7, budget .5 -> k=4: 1 copy of a + 3 of 5 copies of b
    take = E.queue_take(E.queue_order(s, E.tie_keys("d", ids), ids), 4, w)
    assert list(take) == [1, 3, 0]
    assert E.budget_metrics(y, s, E.tie_keys("d", ids), ids, "0.5", w)["TP"] == 1


def test_turnover_identity():
    rng = np.random.default_rng(5)
    y, ids = rng.integers(0, 2, 500), np.array([f"r{i}" for i in range(500)])
    keys = E.tie_keys("d", ids)
    oa, ob = E.queue_order(rng.random(500), keys, ids), E.queue_order(rng.random(500), keys, ids)
    a, b = E.queue_sets(oa, ob, 50)
    t = E.turnover(a, b, y)
    assert t["entering_pos"] - t["leaving_pos"] == t["delta_TP"] == int((a & (y == 1)).sum() - (b & (y == 1)).sum())
    assert t["entering"] == t["leaving"]
    o = E.overlap(a, b, y)
    assert o["overlap"] + o["unique_a"] == 50


def test_replicate_weights_reproducible_and_schemes():
    users = entity_codes(["u1", "u1", "u2", "u3", "u3", "u3"])
    biz = entity_codes(["b1", "b2", "b1", "b2", "b2", "b1"])
    w1 = replicate_weights(users, biz, "crossed", 7)
    assert np.array_equal(w1, replicate_weights(users, biz, "crossed", 7))
    wu = replicate_weights(users, biz, "user", 0)
    assert wu[0] == wu[1] and wu[3] == wu[4] == wu[5]  # same user -> same multiplicity
    assert wu[[0, 2, 3]].sum() == 3  # 3 users drawn with replacement -> multiplicities sum to 3
