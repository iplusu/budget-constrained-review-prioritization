"""B5/B6 information match (L110, L164, Appendix B L492-493)."""
import numpy as np
import pytest

from ecr import config as C
from ecr import features as F
from ecr.models import lightgbm as LG
from ecr.models.mlp import mlp_design


@pytest.fixture
def bundle(registry):
    frame = F.context_frame(registry)
    T = np.random.default_rng(0).normal(size=(len(frame), 16)).astype(np.float32)
    return F.raw_bundle(T, F.build_R(frame), F.build_A(frame), F.build_P(frame, T)), frame


def test_identical_raw_TRAP_vectors(bundle):
    b, _ = bundle
    b5, b6 = F.model_inputs("B5", b), F.model_inputs("B6", b)
    assert [n for n, _ in b5] == [n for n, _ in b6] == ["T", "R", "A", "P"]
    for (_, x5), (_, x6) in zip(b5, b6):
        assert x5 is x6  # the very same arrays
    assert F.array_hash(*[x for _, x in b5]) == F.array_hash(*[x for _, x in b6])
    # B4a/B4b likewise, and they differ from B5/B6 by exactly P
    assert [n for n, _ in F.model_inputs("B4b", b)] == ["T", "R", "A"]
    assert C.MODELS["B6"]["inputs"] == C.MODELS["B5"]["inputs"]


def test_learner_scaling_preserves_information(bundle):
    """MLP z-scoring is a per-column affine map of the tree matrix: same information (L493)."""
    b, _ = bundle
    tr = np.arange(0, 300)
    Xt = LG.design_matrix("B6", b, F.train_medians(b, tr)).astype(np.float64)
    Xm = mlp_design("B5", b, tr).astype(np.float64)
    assert Xt.shape == Xm.shape
    for j in range(Xt.shape[1]):
        sd = Xt[tr, j].std()
        expect = (Xt[:, j] - Xt[tr, j].mean()) / (sd if sd > 0 else 1.0)
        np.testing.assert_allclose(Xm[:, j], expect, atol=1e-4)


def test_p_block_layout(bundle):
    b, frame = bundle
    assert b["P"].shape == (len(frame), 2 * 16 + 2)


def test_lightgbm_b4b_b6_same_search_space_cpu(bundle, monkeypatch):
    import lightgbm as lgb
    fitted = []
    original = lgb.LGBMClassifier.fit

    def capture(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        fitted.append(self)
        return result

    monkeypatch.setattr(lgb.LGBMClassifier, "fit", capture)
    b, frame = bundle
    y = (np.random.default_rng(1).random(len(frame)) < 0.3).astype(int)
    tr, va = np.arange(0, 280), np.arange(280, 340)
    one = C.LGBM_SETTINGS[:1]
    out = {}
    for m in ("B4b", "B6"):
        s, log, st, size = LG.fit(m, b, y, tr, va, seed=42, settings=one, n_jobs=1)
        assert np.isfinite(s).all() and len(s) == len(frame) and size["n_trees"] >= 1
        out[m] = st
    assert out["B4b"] == out["B6"]
    for clf in fitted:
        metrics = clf.evals_result_["valid_0"]
        assert list(metrics) == ["average_precision"]
        assert clf.best_iteration_ == int(np.argmax(metrics["average_precision"])) + 1
