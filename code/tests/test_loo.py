"""Leave-one-out moments vs direct recomputation (L109, Appendix B L474-477)."""
import numpy as np
import pytest

from ecr import features as F


def direct(codes, rating, retained, target_included=False):
    """Brute-force reference per review."""
    n = len(codes)
    out = {k: np.full(n, np.nan) for k in ("count", "n_rated", "mean", "sd")}
    for r in range(n):
        if not retained[r] or codes[r] < 0:
            out["count"][r], out["n_rated"][r] = 0, 0
            continue
        nb = [j for j in range(n) if codes[j] == codes[r] and retained[j] and (target_included or j != r)]
        vals = rating[nb][~np.isnan(rating[nb])]
        out["count"][r], out["n_rated"][r] = len(nb), len(vals)
        if len(vals) >= 1:
            out["mean"][r] = vals.mean()
        if len(vals) >= 2:
            out["sd"][r] = vals.std(ddof=1)
    return out


CASES = {
    # entity 0: only target (zero neighbors); 1: one neighbor; 2: many incl. missing & duplicates; 3: all missing
    "codes": np.array([0, 1, 1, 2, 2, 2, 2, 2, 3, 3, -1]),
    "rating": np.array([4, 5, 2, 3, 3, 3, np.nan, 1, np.nan, np.nan, 4], dtype=float),
}


@pytest.mark.parametrize("target_included", [False, True])
@pytest.mark.parametrize("retained_pattern", ["all", "some"])
def test_moments_match_direct(target_included, retained_pattern):
    codes, rating = CASES["codes"], CASES["rating"]
    ret = np.ones(len(codes), bool) if retained_pattern == "all" else np.array([1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1], bool)
    got = F.entity_moments(codes, 4, rating, ret, target_included)
    ref = direct(codes, rating, ret, target_included)
    for k in ref:
        np.testing.assert_allclose(got[k], ref[k], equal_nan=True, atol=1e-12, err_msg=k)
    assert np.array_equal(got["mean_missing"], np.isnan(ref["mean"]).astype(float))


def test_zero_one_many_and_duplicates():
    g = F.entity_moments(CASES["codes"], 4, CASES["rating"], np.ones(11, bool))
    assert g["count"][0] == 0 and np.isnan(g["mean"][0])          # zero neighbors
    assert g["mean"][1] == 2 and np.isnan(g["sd"][1])              # one neighbor -> SD missing
    assert g["count"][3] == 4 and g["n_rated"][3] == 3             # missing rating counted, not rated
    assert g["sd"][4] == pytest.approx(np.std([3, 3, 1], ddof=1))
    assert g["sd"][7] == 0.0                                       # duplicate values -> exact zero, not negative
    assert g["n_rated"][8] == 0 and np.isnan(g["mean"][8])         # all-missing ratings
    assert g["access"][10] == 0 and g["count"][10] == 0            # missing entity ID


def test_target_rating_removed_only_when_observed():
    g = F.entity_moments(CASES["codes"], 4, CASES["rating"], np.ones(11, bool))
    assert g["count"][6] == 4 and g["n_rated"][6] == 4             # target rating missing -> n_rated unchanged
    assert g["mean"][6] == pytest.approx(np.mean([3, 3, 3, 1]))


def test_random_large_matches_direct():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 15, 300)
    rating = rng.integers(1, 6, 300).astype(float)
    rating[rng.random(300) < 0.2] = np.nan
    ret = rng.random(300) < 0.6
    got, ref = F.entity_moments(codes, 15, rating, ret), direct(codes, rating, ret)
    for k in ref:
        np.testing.assert_allclose(got[k], ref[k], equal_nan=True, atol=1e-10)


def test_neighbor_means_exclude_target_and_neutral():
    codes = np.array([0, 0, 0, 1, 2])
    T = np.arange(15, dtype=np.float32).reshape(5, 3)
    ret = np.array([1, 1, 1, 1, 0], bool)
    P, miss = F.neighbor_means(codes, 3, T, ret)
    np.testing.assert_allclose(P[0], T[[1, 2]].mean(0))
    np.testing.assert_allclose(P[2], T[[0, 1]].mean(0))
    assert miss[3] == 1 and not P[3].any()   # no other neighbor -> zero vector + indicator
    assert miss[4] == 1 and not P[4].any()   # focal incidence masked
    assert miss[0] == 0


def test_build_A_rejects_labels(registry):
    with pytest.raises(ValueError):
        F.build_A(registry)


def test_preprocessor_train_only_and_all_missing_column():
    bundle = {"R": np.array([[1.0, np.nan, 2.0], [np.nan, np.nan, 2.0], [3.0, np.nan, 2.0], [np.nan, 5.0, 4.0]]),
              "A": np.zeros((4, 1))}
    tr = np.array([0, 1, 2])
    med = F.train_medians(bundle, tr)
    assert med["R"][0] == 2.0 and med["R"][1] == 0.0  # all-missing train column -> constant 0 (L337)
    (_, R), = [b for b in F.imputed_blocks("B3", bundle, med) if b[0] == "R"]
    assert R[3, 0] == 2.0 and R[3, 1] == 5.0           # test row imputed with TRAIN median only
    Z = F.standardize(R, tr)
    assert np.isfinite(Z).all() and (Z[tr, 2] == 0).all()  # zero train variance -> scale 1


def test_natural_groups_exclude_target(registry):
    frame = F.context_frame(registry)
    g = F.natural_groups(frame)
    solo = g[frame["user_id"].str.startswith("solo")]
    assert (solo["author_other"] == 0).all() and (solo["author_group"] == "A0").all()
    assert set(g["author_group"]) <= {"A0", "A1_4", "A5p"}
