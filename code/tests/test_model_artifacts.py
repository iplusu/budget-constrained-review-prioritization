"""Synthetic CPU fixtures only: selected models, input placement and recovery."""
import numpy as np
import pytest
from pathlib import Path

from ecr import features as F, graph as G
from ecr.models import mlp


def test_full_placement_uses_identical_fitted_inputs(registry):
    frame = F.context_frame(registry)
    frame.loc[0, "user_id"] = "synthetic_missing_rating_singleton"
    frame.loc[0, "rating"] = np.nan
    codes = F.Codes.from_frame(frame)
    tr = np.arange(220)
    masks = {k: np.ones(len(frame), bool) for k in F.ENTITY_COLS}
    T = np.random.default_rng(9).normal(size=(len(frame), 8)).astype(np.float32)
    bundle = F.raw_bundle(T, F.build_R(frame), F.build_A(frame, target_included=True), None)
    x = mlp.mlp_design("B4a", bundle, tr)
    # Reproduces scientific finding 2 at the actual model-input boundary.
    sh = G.entity_channels(frame, codes, masks, "SH-Full", x[:, -14:])
    np.testing.assert_array_equal(sh["user"][codes.author], x[:, -14:-7])
    rc = G.build_graph_arrays(frame, codes, x, masks, "RC-Full")
    neutral = x.copy()
    neutral[:, -14:] = 0
    sh = G.build_graph_arrays(frame, codes, neutral, masks, "SH-Full", full_A_proc=x[:, -14:])
    checks = G.representation_checks(frame, codes, masks, sh=sh, rc=rc)
    assert all(checks.values()), checks
    sh["x"]["user"][0, 1] += 1
    assert not G.representation_checks(frame, codes, masks, sh=sh, rc=rc)["author_fitted_tensor_equal"]


def test_rc_loo_design_is_numerically_unchanged(registry):
    frame = F.context_frame(registry)
    T = np.random.default_rng(1).normal(size=(len(frame), 8)).astype(np.float32)
    b = F.raw_bundle(T, F.build_R(frame), F.build_A(frame), None)
    tr = np.arange(220)
    X = np.concatenate([v for _, v in F.imputed_blocks("B4a", b, F.train_medians(b, tr))], axis=1)
    mu, sd = X[tr].mean(0), X[tr].std(0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    expected = ((X - mu) / sd).astype(np.float32)
    np.testing.assert_array_equal(mlp.mlp_design("B4a", b, tr), expected)
    # Persisting fitted moments must not promote the original float32 arithmetic.
    expected_T = ((T - T[tr].mean(0)) / T[tr].std(0)).astype(np.float32)
    actual, state = F.standardize(T, tr, return_state=True)
    np.testing.assert_array_equal(actual, expected_T)
    np.testing.assert_array_equal(F.standardize(T, state=state), expected_T)


def test_b1_selected_round_trip(tmp_path):
    from ecr.models import baselines
    text = np.array(["good meal friendly service", "bad meal awful service"] * 12)
    y = np.arange(len(text)) % 2
    scores, log, st, meta = baselines.fit_b1(text[:16], y[:16], text[16:20], y[16:20], text, 42,
        settings=[{"C": 0.1, "max_features": 100}], checkpoint_dir=tmp_path / "b1")
    assert Path(meta["checkpoint"]).is_file()
    np.testing.assert_array_equal(scores, baselines.predict_saved(meta["checkpoint_manifest"], text,
                                  meta["checkpoint_dependencies"]))


@pytest.mark.parametrize("family", ["B3", "B4b", "B6"])
def test_tree_selected_round_trip(tmp_path, registry, family):
    from ecr.models import lightgbm
    from ecr import config as C
    f = F.context_frame(registry)
    T = np.random.default_rng(4).normal(size=(len(f), 8)).astype(np.float32)
    b = F.raw_bundle(T, F.build_R(f), F.build_A(f), F.build_P(f, T))
    y = np.arange(len(f)) % 2
    scores, log, st, meta = lightgbm.fit(family, b, y, np.arange(240), np.arange(240, 320), 42,
        settings=C.LGBM_SETTINGS[:1], n_jobs=4, checkpoint_dir=tmp_path / family)
    assert Path(meta["checkpoint"]).is_file()
    np.testing.assert_array_equal(scores, lightgbm.predict_saved(meta["checkpoint_manifest"], b,
                                  meta["checkpoint_dependencies"]))


def test_checkpoint_atomic_publication_hashes_and_copy_restore(tmp_path, monkeypatch):
    from ecr.models import checkpoints as CP
    deps = {"scope": "synthetic CPU atomicity fixture"}
    source = tmp_path / "source"
    first = CP.publish(source, "last", deps, lambda p: (p / "model.txt").write_text("epoch1"), "model.txt")
    manifest = Path(first["checkpoint_manifest"])
    before = manifest.read_bytes()
    replace = CP.os.replace
    def interrupted(src, dst):
        if Path(dst) == manifest:
            raise OSError("synthetic commit interruption")
        replace(src, dst)
    monkeypatch.setattr(CP.os, "replace", interrupted)
    with pytest.raises(OSError, match="interruption"):
        CP.publish(source, "last", deps, lambda p: (p / "model.txt").write_text("epoch2"), "model.txt")
    assert manifest.read_bytes() == before
    meta, files = CP.verify(manifest, deps)
    assert files[meta["primary"]].read_text() == "epoch1"
    restored = CP.copy_bundle(manifest, tmp_path / "restored", deps)
    assert CP.verify(restored, deps)[1][meta["primary"]].read_text() == "epoch1"
    with pytest.raises(RuntimeError, match="dependencies"):
        CP.verify(restored, {"scope": "wrong"})
    monkeypatch.setattr(CP.os, "replace", replace)
    with pytest.raises(ValueError, match="incomplete"):
        CP.publish(source, "last", deps, lambda p: (p / "wrong.txt").write_text("incomplete"), "model.txt")
    assert manifest.read_bytes() == before
    Path(first["checkpoint"]).write_text("corruption")
    with pytest.raises(ValueError, match="hash"):
        CP.verify(manifest, deps)
    # Verified restore is independent of the corrupted source.
    assert CP.verify(restored, deps)[1][meta["primary"]].read_text() == "epoch1"
