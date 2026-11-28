"""B0 random reference and B1 word+char TF-IDF logistic (L119-126)."""
from __future__ import annotations

import json
import time

import numpy as np
from scipy import sparse

from .. import config as C
from ..evaluation import average_precision
from . import checkpoints as CP


def b0_scores(n: int, seed: int) -> np.ndarray:
    """Random ranking reference; expected queue Precision equals prevalence (L122)."""
    return np.random.default_rng(seed).random(n)


def class_weight(y_train) -> dict:
    """w_pos = n_neg/n_pos from verified train labels only (L173, RESOLVE_4)."""
    y = np.asarray(y_train)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    return {0: 1.0, 1: neg / pos}


def fit_b1(text_train, y_train, text_val, y_val, text_all, seed: int, settings=C.TFIDF_SETTINGS,
           *, checkpoint_dir=None, dependencies=None):
    """Vocabulary/IDF fit on train text only (L85); C/max_features chosen by validation AP (L172).

    Returns (scores for text_all, tuning log rows, selected setting).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    deps = CP.dependencies("B1", dict(train=np.asarray(text_train), validation=np.asarray(text_val),
        all=np.asarray(text_all)), np.concatenate([y_train, y_val]), np.arange(len(y_train)),
        np.arange(len(y_train), len(y_train) + len(y_val)), seed, settings, dependencies)
    CP.prepare(checkpoint_dir, deps)
    t0 = time.perf_counter()
    log, best = [], None
    cw = class_weight(y_train)
    for i, st in enumerate(settings):
        wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                             max_features=st["max_features"])
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True,
                             max_features=st["max_features"])
        Xtr = sparse.hstack([wv.fit_transform(text_train), cv.fit_transform(text_train)]).tocsr()
        Xva = sparse.hstack([wv.transform(text_val), cv.transform(text_val)]).tocsr()
        clf = LogisticRegression(C=st["C"], class_weight=cw, max_iter=2000, solver="liblinear", random_state=seed)
        clf.fit(Xtr, y_train)
        ap = average_precision(y_val, clf.decision_function(Xva))
        log.append({"config_id": f"B1_cfg{i:02d}", **st, "val_AP": ap})
        if best is None or ap > best[0]:  # ties -> earliest registered setting
            best = (ap, i, wv, cv, clf)
    _, i, wv, cv, clf = best
    for r in log:
        r["selected"] = r["config_id"] == f"B1_cfg{i:02d}"
    train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    X = sparse.hstack([wv.transform(text_all), cv.transform(text_all)]).tocsr()
    scores = clf.decision_function(X)
    extra = {"timings_s": {"preprocess_and_train": train_s, "inference": time.perf_counter() - t0},
             "trainable_params": int(clf.coef_.size + clf.intercept_.size)}
    if checkpoint_dir is not None:
        def save(path):
            spec = {"setting": settings[i], "seed": seed, "class_weight": cw,
                    "vocabularies": [wv.vocabulary_, cv.vocabulary_]}
            (path / "preprocessing.json").write_text(json.dumps(CP.jsonable(spec), sort_keys=True))
            np.savez(path / "model.npz", word_idf=wv.idf_, char_idf=cv.idf_,
                     coef=clf.coef_, intercept=clf.intercept_, classes=clf.classes_, n_iter=clf.n_iter_)
        extra.update(CP.publish(checkpoint_dir, "selected", deps, save, "model.npz"))
    return scores, log, settings[i], extra


def predict_saved(manifest, texts, expected_dependencies):
    """Restore native sklearn fitted attributes from numeric/JSON state (no pickle)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    meta, files = CP.verify(manifest, expected_dependencies)
    model_path = files[meta["primary"]]
    spec = json.loads((model_path.parent / "preprocessing.json").read_text())
    with np.load(model_path, allow_pickle=False) as data:
        vs = []
        for i, (analyzer, ngram, key) in enumerate((("word", (1, 2), "word_idf"),
                                                   ("char_wb", (3, 5), "char_idf"))):
            v = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, min_df=2, sublinear_tf=True,
                max_features=spec["setting"]["max_features"], vocabulary=spec["vocabularies"][i])
            v.idf_ = data[key]
            vs.append(v)
        clf = LogisticRegression(C=spec["setting"]["C"], solver="liblinear", max_iter=2000,
                                 random_state=spec["seed"])
        clf.coef_, clf.intercept_, clf.classes_, clf.n_iter_ = (data[k] for k in
            ("coef", "intercept", "classes", "n_iter"))
        clf.n_features_in_ = clf.coef_.shape[1]
    return clf.decision_function(sparse.hstack([v.transform(texts) for v in vs]).tocsr())
