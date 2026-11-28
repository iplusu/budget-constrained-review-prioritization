"""LightGBM families B3 (R,A), B4b (T,R,A), B6 (T,R,A,P) (L131-150, L164).

B4b and B6 share the search space, effort, loss convention and validation criterion; their inputs
differ only by P. Trees get imputed-but-unscaled inputs from the same raw bundle as the MLPs (L493).
"""
from __future__ import annotations

import json
import time

import numpy as np

from .. import config as C
from ..evaluation import average_precision
from ..features import imputed_blocks, train_medians
from .baselines import class_weight
from . import checkpoints as CP


def design_matrix(model_id: str, bundle: dict, medians: dict) -> np.ndarray:
    """Registered raw blocks, NaN -> train medians, unscaled (trees are scale-invariant; L493)."""
    return np.concatenate([b for _, b in imputed_blocks(model_id, bundle, medians)], axis=1).astype(np.float32)


def fit(model_id: str, bundle: dict, y: np.ndarray, train_idx, val_idx, seed: int,
        settings=C.LGBM_SETTINGS, n_jobs: int = -1, *, checkpoint_dir=None, dependencies=None):
    """Tune over registered settings (tuning seed 42 convention applied by caller), early-stop and select
    by validation AP (L172). Returns (scores for all rows, tuning log, best setting, n_trees)."""
    import lightgbm as lgb

    deps = CP.dependencies(model_id, bundle, y, train_idx, val_idx, seed,
                           {"settings": settings, "fixed": C.LGBM_FIXED}, dependencies)
    CP.prepare(checkpoint_dir, deps)
    t0 = time.perf_counter()
    med = train_medians(bundle, train_idx)
    X = design_matrix(model_id, bundle, med)
    pre_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    w = class_weight(y[train_idx])
    sw = np.where(y[train_idx] == 1, w[1], w[0])  # positive class up-weighted (L173)
    log, best = [], None
    for i, st in enumerate(settings):
        clf = lgb.LGBMClassifier(objective="binary", metric=C.LGBM_FIXED["metric"], n_estimators=C.LGBM_FIXED["n_estimators"],
                                 bagging_freq=C.LGBM_FIXED["bagging_freq"], random_state=seed, n_jobs=n_jobs,
                                 verbose=-1, deterministic=True, force_row_wise=True,
                                 **{k: v for k, v in st.items()})
        clf.fit(X[train_idx], y[train_idx], sample_weight=sw, eval_set=[(X[val_idx], y[val_idx])],
                eval_metric=C.LGBM_FIXED["metric"],
                callbacks=[lgb.early_stopping(C.LGBM_FIXED["early_stopping_rounds"], first_metric_only=True, verbose=False)])
        ap = average_precision(y[val_idx], clf.predict_proba(X[val_idx], num_iteration=clf.best_iteration_)[:, 1])
        log.append({"config_id": f"{model_id}_cfg{i:02d}", **st, "val_AP": ap, "best_iteration": clf.best_iteration_})
        if best is None or ap > best[0]:
            best = (ap, i, clf)
    _, i, clf = best
    for r in log:
        r["selected"] = r["config_id"] == f"{model_id}_cfg{i:02d}"
    train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    scores = clf.predict_proba(X, num_iteration=clf.best_iteration_)[:, 1]
    n_trees = int(clf.best_iteration_ or clf.n_estimators)
    extra = {"n_trees": n_trees, "n_leaves_total": int(
        sum(t["num_leaves"] for t in clf.booster_.dump_model()["tree_info"][:n_trees])),
        "history": clf.evals_result_,
        "timings_s": {"preprocessing": pre_s, "training": train_s, "inference": time.perf_counter() - t0}}
    if checkpoint_dir is not None:
        def save(path):
            clf.booster_.save_model(str(path / "model.txt"), num_iteration=n_trees)
            (path / "preprocessing.json").write_text(json.dumps(CP.jsonable(
                {"model_id": model_id, "medians": med, "setting": settings[i]}), sort_keys=True))
        extra.update(CP.publish(checkpoint_dir, "selected", deps, save, "model.txt"))
    return scores, log, settings[i], extra


def predict_saved(manifest, bundle, expected_dependencies):
    import lightgbm as lgb
    meta, files = CP.verify(manifest, expected_dependencies)
    p = files[meta["primary"]]
    spec = json.loads((p.parent / "preprocessing.json").read_text())
    med = {k: np.asarray(v) for k, v in spec["medians"].items()}
    return lgb.Booster(model_file=str(p)).predict(design_matrix(spec["model_id"], bundle, med))
