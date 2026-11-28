"""Hand-computed metric fixtures (Appendix B L482-483)."""
import math

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from ecr import evaluation as E

Y = np.array([1, 0, 1, 0, 0, 1])
S = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
IDS = np.array([f"r{i}" for i in range(6)])
KEYS = E.tie_keys("ds", IDS)


def test_ap_noninterpolated_hand_value():
    # positives at ranks 1,3,6 -> (1/1 + 2/3 + 3/6)/3
    assert E.average_precision(Y, S) == pytest.approx((1 + 2 / 3 + 0.5) / 3, abs=1e-15)


def test_ap_is_not_trapezoidal():
    from sklearn.metrics import auc, precision_recall_curve
    p, r, _ = precision_recall_curve(Y, S)
    assert not math.isclose(E.average_precision(Y, S), auc(r, p))


def test_ap_ties_single_threshold():
    # scores .9 | .8 .8 | .1 with y 1 | 0 1 | 0 -> 0.5*1 + 0.5*(2/3)
    assert E.average_precision([1, 0, 1, 0], [0.9, 0.8, 0.8, 0.1]) == pytest.approx(0.5 + 1 / 3)


def test_ap_matches_sklearn_weighted():
    rng = np.random.default_rng(1)
    y, s = rng.integers(0, 2, 300), rng.integers(0, 20, 300) / 20  # many ties
    w = rng.integers(0, 4, 300)
    assert E.average_precision(y, s, w) == pytest.approx(average_precision_score(y, s, sample_weight=w))


def test_auc_hand_and_ties():
    assert E.roc_auc(Y, S) == pytest.approx(5 / 9)
    assert E.roc_auc([1, 0], [0.5, 0.5]) == 0.5


def test_precision_recall_lift_ceiling():
    m = E.budget_metrics(Y, S, KEYS, IDS, "0.5")
    assert (m["k"], m["TP"]) == (3, 2)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["lift"] == pytest.approx((2 / 3) / 0.5)
    assert m["ceiling"] == 1.0 and m["coarse_queue"]
    m = E.budget_metrics(Y, S, KEYS, IDS, "1")  # k=6 > positives -> ceiling 3/6
    assert m["ceiling"] == 0.5 and m["recall"] == 1.0


def test_undefined_class_handling():
    y0 = np.zeros(6, int)
    m = E.budget_metrics(y0, S, KEYS, IDS, "0.5")
    assert m["TP"] == 0 and m["precision"] == 0.0
    assert math.isnan(m["recall"]) and math.isnan(m["lift"])
    assert math.isnan(E.average_precision(y0, S)) and math.isnan(E.roc_auc(y0, S))
    assert math.isnan(E.roc_auc(np.ones(6), S))


def test_zero_total_weight_all_na():
    m = E.budget_metrics(Y, S, KEYS, IDS, "0.5", weights=np.zeros(6, int))
    assert m["k"] == 0 and all(math.isnan(m[x]) for x in ("TP", "precision", "recall", "lift"))
    assert math.isnan(E.average_precision(Y, S, np.zeros(6)))


def test_budget_k_exact_rational():
    assert E.budget_k("0.10", 70) == 7  # float 0.1*70 = 7.000000000000001 would give 8
    assert E.budget_k("0.001", 359052) == 360
    assert E.budget_k("0.20", 5) == 1


def test_inspected_per_positive():
    assert E.inspected_per_positive(10, 4) == 2.5 and math.isnan(E.inspected_per_positive(10, 0))


def test_nonfinite_scores_rejected():
    with pytest.raises(ValueError):
        E.budget_metrics(Y, np.r_[S[:5], np.nan], KEYS, IDS, "0.5")
