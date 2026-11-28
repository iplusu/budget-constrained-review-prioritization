"""Registered validation stability; all score vectors below are synthetic CPU fixtures."""
import json

import numpy as np
import pandas as pd
import pytest

from ecr import cli, resampling, selection
from test_fusion import _pop, _scores


@pytest.mark.parametrize("reduced", [False, True])
def test_raw_alpha_alias_stability_is_persisted(tmp_path, monkeypatch, reduced):
    y, ids, keys, rng = _pop(80)
    scores = _scores(y, rng)
    if reduced:
        del scores["B1"], scores["B3"]
    pop = selection.EvalPop(y, keys, ids)
    uc, bc = np.arange(len(y)), np.arange(len(y)) // 4
    raw, freq = resampling.selection_stability(scores, pop, uc, bc, "user", 2, reduced_pool=reduced)
    assert {"fusion", "policy"} <= set(raw.kind)
    assert {"alpha", "alias"} <= set(freq.kind)
    assert set(raw.reduced_pool) == {reduced}
    assert {"alias_B4", "alias_N", "alias_G", "alpha"} <= set(raw)
    alpha = freq[freq.kind == "alpha"]
    assert np.allclose(alpha.groupby("selector").frequency.sum(), 1)
    P = cli.Paths(tmp_path, "yelpchi_hotel", "S1" if reduced else "S0")
    P.seed(42).mkdir(parents=True)
    (P.seed(42) / "selection.json").write_text(json.dumps({"run_ids": {k: k for k in scores}, "reduced_pool": reduced}))
    class Data:
        idx = {"validation": np.arange(len(y))}
        frame = pd.DataFrame({"user_id": uc, "business_id": bc})
        def pop(self, part, weights=None):
            return selection.EvalPop(y, keys, ids, weights)
    monkeypatch.setattr(cli, "_part_scores", lambda P, d, rid, part: scores[rid])
    monkeypatch.setattr(cli, "validate_selection", lambda *args: None)
    cli._stability(P, Data(), [42], 2)
    saved = pd.read_parquet(P.split / "resample/selection_stability_raw.parquet")
    assert set(saved.scheme) == set(cli.C.BOOTSTRAP_SCHEMES)
    assert saved.groupby("scheme").replicate.nunique().eq(2).all()
    assert {"alias_B4", "alias_N", "alias_G", "alpha", "selected_model"} <= set(saved)
    assert set(saved.reduced_pool) == {reduced}
    assert set(saved.dataset_id) == {P.ds}
    summary = pd.read_csv(P.split / "resample/selection_stability.csv")
    assert {"fusion", "policy", "alpha", "alias"} <= set(summary.kind)
