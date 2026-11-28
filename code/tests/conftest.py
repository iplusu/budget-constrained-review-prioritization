import numpy as np
import pandas as pd
import pytest


def make_registry(n=400, n_users=60, n_biz=12, seed=0, dataset_id="yelpchi_hotel", unlabeled=10):
    """Synthetic registry with known structure: singletons, missing ratings, duplicate values."""
    rng = np.random.default_rng(seed)
    users = np.array([f"u{i}" for i in rng.integers(0, n_users, n)])
    users[:20] = [f"solo{i}" for i in range(20)]  # zero-other-review authors
    rating = rng.integers(1, 6, n).astype(float)
    rating[rng.random(n) < 0.1] = np.nan
    label = (rng.random(n) < 0.2).astype(int)
    state = np.where(label == 1, "positive", "negative").astype(object)
    state[-unlabeled:] = "unlabeled"
    return pd.DataFrame({
        "dataset_id": dataset_id, "review_id": [f"r{i:04d}" for i in range(n)], "user_id": users,
        "user_id_raw": users, "business_id": [f"b{i}" for i in rng.integers(0, n_biz, n)],
        "date": pd.Timestamp("2012-01-01") + pd.to_timedelta(rng.integers(0, 900, n), unit="D"),
        "rating": rating, "text": [f"text {i} " * (1 + i % 5) for i in range(n)],
        "text_missing": False, "label_raw": np.where(state == "unlabeled", "", label.astype(str)),
        "label_state": state, "evaluation_eligible": state != "unlabeled", "exclusion_reason": "",
        "context_node": True, "source_file_key": "synthetic"})


@pytest.fixture
def registry():
    return make_registry()
