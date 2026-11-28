"""Stage 10 metrics and fixed-size queues (L221-239), weighted for Stage 11 resampling (L289-291).

Weights are integer multiplicities: weight w == w explicit copies of the row (L289, L489).
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from . import config as C

NA = float("nan")


def budget_k(budget: str | float, n_eval: int) -> int:
    """k = ceil(budget * n_eval), computed exactly with rationals (L221). 0 when n_eval is 0."""
    return math.ceil(Fraction(str(budget)) * int(n_eval))


def tie_keys(dataset_id: str, review_ids) -> np.ndarray:
    """Stable SHA256(dataset_id|review_id) hex keys for queue tie-breaks (L222)."""
    return np.array([C.stable_hash_hex(dataset_id, r) for r in review_ids])


def queue_order(scores: np.ndarray, keys: np.ndarray, review_ids: np.ndarray) -> np.ndarray:
    """Descending score, then ascending hash, then ascending review_id on hash collision (L222)."""
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite prediction scores (Appendix B L506)")
    return np.lexsort((np.asarray(review_ids).astype(str), keys, -scores))


def queue_take(order: np.ndarray, k: int, weights: np.ndarray | None = None) -> np.ndarray:
    """Copies of each row inside the top-k queue; boundary row counts only the copies that fit (L289)."""
    n = len(order)
    w = np.ones(n, dtype=np.int64) if weights is None else np.asarray(weights, dtype=np.int64)
    take = np.zeros(n, dtype=np.int64)
    ws = w[order]
    before = np.cumsum(ws) - ws
    take[order] = np.clip(k - before, 0, ws)
    return take


def budget_metrics(y, scores, keys, review_ids, budget, weights=None, order=None) -> dict:
    """TP, Precision, Recall, Lift, ceiling, coarse flag at one budget (L225-239, L291)."""
    y = np.asarray(y, dtype=np.int64)
    w = np.ones(len(y), dtype=np.int64) if weights is None else np.asarray(weights, dtype=np.int64)
    n_eval, pos = int(w.sum()), int((w * y).sum())
    k = budget_k(budget, n_eval)
    out = {"budget": str(budget), "n_eval": n_eval, "positives": pos, "k": k,
           "coarse_queue": k < C.COARSE_QUEUE_K}
    if n_eval == 0:  # L291: zero total weight -> all NA
        return dict(out, TP=NA, precision=NA, recall=NA, lift=NA, ceiling=NA)
    order = queue_order(scores, keys, review_ids) if order is None else order
    take = queue_take(order, k, w)
    tp = int((take * y).sum())
    prec = tp / k
    prev = pos / n_eval
    out.update(TP=tp, precision=prec, recall=tp / pos if pos else NA, lift=prec / prev if prev else NA,
               ceiling=min(k, pos) / k)
    assert tp <= min(k, pos) and 0.0 <= prec <= 1.0  # Appendix B L506
    return out


def average_precision(y, scores, weights=None) -> float:
    """Noninterpolated AP = sum_t (R_t - R_{t-1}) P_t over distinct score thresholds (L232).

    Tied scores form one threshold (standard treatment, L222). Not trapezoidal PR area (L483).
    """
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=np.float64)
    P = float((w * y).sum())
    if P == 0 or w.sum() == 0:
        return NA
    o = np.argsort(-s, kind="mergesort")
    s, tpw, fpw = s[o], np.cumsum((w * y)[o]), np.cumsum((w * (1 - y))[o])
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]  # end of each tie block
    tp, fp = tpw[last], fpw[last]
    denom = tp + fp
    prec = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    rec = tp / P
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def roc_auc(y, scores, weights=None) -> float:
    """Weighted Mann-Whitney AUC with half credit for ties; NA if a class is absent (L234)."""
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=np.float64)
    wp, wn = w * y, w * (1 - y)
    Wp, Wn = wp.sum(), wn.sum()
    if Wp == 0 or Wn == 0:
        return NA
    uniq, inv = np.unique(s, return_inverse=True)
    gp = np.bincount(inv, weights=wp, minlength=len(uniq))
    gn = np.bincount(inv, weights=wn, minlength=len(uniq))
    below = np.cumsum(gn) - gn
    return float(np.sum(gp * (below + 0.5 * gn)) / (Wp * Wn))


def ranking_metrics(y, scores, weights=None) -> dict:
    return {"AP": average_precision(y, scores, weights), "ROC_AUC": roc_auc(y, scores, weights)}


def all_budget_metrics(y, scores, keys, review_ids, weights=None, budgets=C.BUDGETS) -> list[dict]:
    """budget_metrics for several budgets from a single sort (identical results)."""
    order = queue_order(scores, keys, review_ids)
    return [budget_metrics(y, scores, keys, review_ids, b, weights, order=order) for b in budgets]


def boundary_ties(scores, order, k) -> int:
    """Number of rows sharing the k-th score (ties straddling the queue boundary; L212)."""
    if k <= 0 or k > len(order):
        return 0
    s = np.asarray(scores)[order]
    return int((s == s[k - 1]).sum()) if (k < len(s) and s[k] == s[k - 1]) else 0


def queue_sets(order_a, order_b, k) -> tuple[np.ndarray, np.ndarray]:
    a = np.zeros(len(order_a), bool)
    b = np.zeros(len(order_b), bool)
    a[order_a[:k]] = True
    b[order_b[:k]] = True
    return a, b


def turnover(in_first: np.ndarray, in_comp: np.ndarray, y) -> dict:
    """Queue turnover (L216-217): entering = in first not comparator; delta_TP = enter_pos - leave_pos."""
    y = np.asarray(y, bool)
    enter, leave = in_first & ~in_comp, in_comp & ~in_first
    rec = {"k": int(in_first.sum()), "entering": int(enter.sum()), "leaving": int(leave.sum()),
           "entering_pos": int((enter & y).sum()), "leaving_pos": int((leave & y).sum()),
           "delta_TP": int((in_first & y).sum() - (in_comp & y).sum())}
    assert rec["entering_pos"] - rec["leaving_pos"] == rec["delta_TP"]  # L217 / L487
    return rec


def overlap(in_a: np.ndarray, in_b: np.ndarray, y) -> dict:
    """Queue overlap (L215)."""
    y = np.asarray(y, bool)
    both, only_a, only_b = in_a & in_b, in_a & ~in_b, in_b & ~in_a
    return {"overlap": int(both.sum()), "unique_a": int(only_a.sum()), "unique_b": int(only_b.sum()),
            "pos_overlap": int((both & y).sum()), "pos_unique_a": int((only_a & y).sum()),
            "pos_unique_b": int((only_b & y).sum())}


def inspected_per_positive(k: int, tp) -> float:
    return k / tp if tp else NA  # L271


class Ranked:
    """Queue order and tie blocks of one frozen score vector, reused across resampling weights (L289).

    Weights never change the ordering, so each replicate costs O(n) instead of a sort.
    """

    def __init__(self, scores, keys, review_ids):
        self.order = queue_order(scores, keys, review_ids)
        s = np.asarray(scores, np.float64)[self.order]
        self.block_end = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]

    def metrics(self, y, weights=None, budgets=C.BUDGETS) -> dict:
        y = np.asarray(y, np.float64)[self.order]
        w = np.ones(len(y)) if weights is None else np.asarray(weights, np.float64)[self.order]
        wy = w * y
        W, P = w.sum(), wy.sum()
        out = {"AP": NA}
        if P > 0:
            tp, cum = np.cumsum(wy)[self.block_end], np.cumsum(w)[self.block_end]
            out["AP"] = float(np.sum(np.diff(np.r_[0.0, tp / P]) * np.divide(tp, cum, out=np.zeros_like(tp),
                                                                            where=cum > 0)))
        cw = np.cumsum(w)
        before = cw - w
        for b in budgets:
            k = budget_k(b, int(W))
            if W == 0:
                out[("precision", str(b))] = NA
                continue
            take = np.clip(k - before, 0, w)
            out[("precision", str(b))] = float((take * y).sum() / k)
            out[("TP", str(b))] = float((take * y).sum())
        return out
