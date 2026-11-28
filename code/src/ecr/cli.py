"""Entry points (Appendix B L464): audit, plan, prepare, retention, train, select, evaluate, resample, report.

Usage: python -m ecr <command> ... (see README.md). Each stage reads the previous stage's saved artifacts and
fails on stale dependencies (retention edge hashes, frozen plans, frozen tuning settings).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import uuid
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import evaluation as E
from . import features as F
from . import graph as G
from . import ingestion, labels, plan, reporting, resampling, retention, selection, split


# --- paths & loading ----------------------------------------------------------------
class Paths:
    def __init__(self, out: Path, ds: str | None = None, sp: str | None = None):
        self.out, self.ds, self.sp = Path(out), ds, sp

    @property
    def plan(self): return self.out / "plan"
    @property
    def audit(self): return self.out / self.ds / "audit"
    @property
    def split(self): return self.out / self.ds / self.sp
    def seed(self, s): return self.split / f"seed{s}"
    def run(self, run_id): return self.split / "runs" / f"{run_id}.parquet"


def run_id(model, regime="main", level="CFULL", mask_seed=None, rep="RC-LOO", pathway="full", seed=42) -> str:
    return f"{model}.{regime}.{level}.{retention.mask_id(level, mask_seed)}.{rep}.{pathway}.s{seed}"


def main_run(model, seed): return run_id(model, seed=seed)


class Data:
    """Registry-aligned context frame, partitions and labels for one dataset/split."""

    def __init__(self, P: Paths):
        reg = pd.read_parquet(P.audit / "review_registry.parquet")
        man = pd.read_parquet(P.split / "split_manifest.parquet")
        if not man["review_id"].equals(reg["review_id"]):
            raise RuntimeError("split manifest is stale relative to the registry")
        if (reg.review_id.duplicated().any() or not reg.dataset_id.eq(P.ds).all()
                or not man.dataset_id.eq(P.ds).all() or not man.split_id.eq(P.sp).all()
                or any(not man[c].equals(reg[c]) for c in
                       ("label_state", "evaluation_eligible", "user_id", "business_id"))):
            raise RuntimeError("split/registry identity, labels or eligibility mismatch")
        split.check_split(man, reg)
        keep = reg["context_node"].to_numpy()
        self.ds, self.sp = P.ds, P.sp
        self.frame = F.context_frame(reg)
        self.part = man.loc[keep, "split"].to_numpy()
        state = reg.loc[keep, "label_state"].to_numpy()
        self.y = np.where(state == "positive", 1, np.where(state == "negative", 0, -1))
        self.ids = self.frame["review_id"].to_numpy()
        self.idx = {p: np.flatnonzero(self.part == p) for p in ("train", "validation", "test")}
        for p, ix in self.idx.items():
            assert (self.y[ix] >= 0).all(), f"unlabeled review in {p} (L47)"
        self.codes = F.Codes.from_frame(self.frame)
        self._keys = None

    @property
    def keys(self):
        if self._keys is None:
            self._keys = E.tie_keys(self.ds, self.ids)
        return self._keys

    def pop(self, part, weights=None) -> selection.EvalPop:
        ix = self.idx[part]
        return selection.EvalPop(self.y[ix], self.keys[ix], self.ids[ix], weights)


def masks_for(P: Paths, d: Data, level: str, mask_seed: int | None) -> dict:
    """Recompute the registered mask; fail closed unless `ecr retention` saved passed context checks and
    the exact edge hash of this mask for this dataset/split (L353, L464)."""
    R = P.split / "retention"
    ck, mf = R / "context_checks.json", R / "context_mask_manifest.json"
    if not (ck.exists() and mf.exists()):
        raise SystemExit(f"retention artifacts missing in {R}: run `ecr retention` first (L353)")
    if json.loads(ck.read_text()).get("passed") is not True:
        raise SystemExit(f"{ck}: context checks not passed; context-dependent fits are blocked (L353)")
    key = retention.mask_id(level, mask_seed) if level == "CP" else level
    saved = {r["mask_id"] if r["level"] == "CP" else r["level"]: r["edge_hash"] for r in json.loads(mf.read_text())
             if (r["dataset_id"], r["split_id"]) == (d.ds, d.sp)}
    if key not in saved:
        raise SystemExit(f"retention mask {key} missing from {mf}: rerun `ecr retention` (L353)")
    m = retention.retained_masks(d.frame, d.sp, level, mask_seed)
    if saved[key] != F.array_hash(m["author"], m["business"]):
        raise RuntimeError(f"stale retention mask {key}: edge hash mismatch")
    return m


def t_dependencies(P: Paths, d: Data, seed: int) -> dict:
    """Everything a T cache must be aligned with (L107): full-context rows in canonical order for this
    dataset/split/seed, the frozen plan and the input registry. Recorded in T_manifest.json by B2."""
    return {"dataset_id": d.ds, "split_id": d.sp, "optimization_seed": int(seed), "population": "full_context",
            "shape": [len(d.ids), C.ENCODER["dim"]], "dtype": "float32", "encoder": C.ENCODER,
            "review_order_sha256": C.stable_hash_hex(*d.ids),
            "cohort_membership_sha256": C.stable_hash_hex(*(f"{i}:{p}" for i, p in zip(d.ids, d.part))),
            "analysis_plan_sha256": C.file_sha256(P.plan / "analysis_plan.json"),
            "registry_sha256": C.file_sha256(P.audit / "review_registry.parquet")}


def check_T(T: np.ndarray, n: int) -> None:
    """Shape/dtype/finiteness guard; all-zero rows are allowed (a real feature can be zero)."""
    if T.shape != (n, C.ENCODER["dim"]) or T.dtype != np.float32 or not np.isfinite(T).all():
        raise RuntimeError(f"T cache must be finite float32 ({n}, {C.ENCODER['dim']}); got {T.dtype} {T.shape}")


def load_T(P: Paths, d: Data, seed: int, *, producer=None) -> np.ndarray:
    """The only T read path: reject a missing manifest, a bad array or any stale/forged dependency (L107)."""
    sd = P.seed(seed)
    tp, mp = sd / "T.npy", sd / "T_manifest.json"
    if not (tp.exists() and mp.exists()):
        raise SystemExit(f"T cache missing ({tp} + T_manifest.json); B2 for this split/seed must run first (L107)")
    T, man = np.load(tp), json.loads(mp.read_text())
    check_T(T, len(d.ids))
    bad = [k for k, v in t_dependencies(P, d, seed).items() if man.get(k) != v]
    bad += [] if man.get("T_sha256") == F.array_hash(T) else ["T_sha256"]
    if bad:
        raise RuntimeError(f"T cache {tp} does not match current dependencies: {bad} (L107)")
    # L107/175: a cache cannot authorize its own replacement by rehashing its manifest.
    if producer is not None and (producer.get("feature_hash") != F.array_hash(T)
            or producer.get("T_manifest_sha256") != C.file_sha256(mp)
            or man.get("producer") != {k: producer[k] for k in ("identity", "attempt_id", "checkpoints")}):
        raise RuntimeError("T cache/manifest differs from original producer/checkpoint (L107)")
    return T


def env_info() -> str:
    import subprocess
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
            "pandas": pd.__version__,
            "code_commit": subprocess.check_output(["git", "-C", str(C.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()}
    for mod in ("torch", "torch_geometric", "transformers", "lightgbm", "sklearn"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001 - optional dependency
            pass
    return json.dumps(info, sort_keys=True)


# --- audit -----------------------------------------------------------------------------
def cmd_audit(a):
    frames = ingestion.read_samples() if a.samples else {
        ds: ingestion.read_raw(ds, Path(a.data_root) / C.SOURCES[ds]["path"] if a.data_root else None)
        for ds in a.datasets}
    regs = {}
    for ds in a.datasets:
        P = Paths(a.out, ds)
        reg, excl, audit = labels.build_registry(frames[ds])
        regs[ds] = reg
        reporting.write(reg, P.audit / "review_registry.parquet")
        reporting.write(excl, P.audit / "exclusion_log.csv")
        reporting.write(audit, P.audit / "label_audit.csv")
        prof = ingestion.profile(reg, "full_context") + ingestion.profile(reg[reg.evaluation_eligible], "labeled_eval")
        reporting.write(pd.DataFrame(prof), P.audit / "dataset_profile.csv")
        ng = F.natural_groups(F.context_frame(reg)).assign(label_state=reg.loc[reg.context_node, "label_state"].values)
        ng = ng[ng.label_state != "unlabeled"]
        sup = []
        for col in ("author_group", "business_group"):
            for g, sub in ng.groupby(col):
                npos, nneg = int((sub.label_state == "positive").sum()), int((sub.label_state == "negative").sum())
                sup.append({"dataset_id": ds, "condition": col, "group": g, "n": len(sub), "positives": npos,
                            "negatives": nneg, "support_limited": len(sub) < C.GROUP_MIN_REVIEWS
                            or min(npos, nneg) < C.GROUP_MIN_PER_CLASS})
        reporting.write(pd.DataFrame(sup), P.audit / "natural_group_support.csv")
        n_ok = reg.evaluation_eligible.sum()
        print(f"[audit] {ds}: {len(reg)} reviews, eligible {n_ok}, positives {(reg.label_state == 'positive').sum()}")
    if len(regs) > 1:
        reporting.write(ingestion.overlap_audit(regs), Path(a.out) / "overlap_audit.csv")
    reporting.write_json(ingestion.data_manifest(Path(a.data_root) if a.data_root else C.DATA_ROOT)
                         if not a.samples else {"note": "samples dry-run; not a data manifest of source files"},
                         Path(a.out) / "data_manifest.json")


# --- plan ------------------------------------------------------------------------------
def numeric_precision(model):
    return C.TRAINING["precision"] if model in C.GPU_MODELS else "CPU learner default"


def model_declaration():
    return {"protocol_version": C.PROTOCOL_VERSION, "encoder": C.ENCODER,
            "training": C.TRAINING, "checkpoint_rule": C.TRAINING["checkpoint_rule"],
            "class_weight": C.TRAINING["class_weight"], "graph_tensor_spec": G.GRAPH_SPEC,
            "registered_precision": C.TRAINING["precision"],
            "precision_note": "Registered FP16 retained after complete-context forward/backward and 12-epoch G1/G2 checks; malformed zero-filled pilot context is not used.",
            "models": {m: {**info, "numeric_precision": numeric_precision(m), "candidate_settings": _settings(m)}
                       for m, info in C.MODELS.items()}}


def cmd_plan(a):
    P = Paths(a.out)
    for name, p in plan.write_plans(P.plan, force=a.force).items():
        print(f"[plan] {p}")
    spec = json.loads(json.dumps(model_declaration()))
    p = P.plan / "model_manifest.json"
    if p.exists() and json.loads(p.read_text()) != spec:
        raise RuntimeError("model_manifest.json is frozen with different content; document the revision before training")
    # L175/536: semantic equality must not invalidate byte-bound completed producers.
    if not p.exists() or a.force:
        reporting.write_json(spec, p)
    print(f"[plan] {p}")


# --- prepare -----------------------------------------------------------------------------
def cmd_prepare(a):
    P = Paths(a.out, a.dataset, a.split)
    reg = pd.read_parquet(P.audit / "review_registry.parquet")
    man = split.make_split(reg, a.split)
    checks = split.check_split(man, reg)
    reporting.write(man, P.split / "split_manifest.parquet")
    counts = man.groupby(["split", "label_state"]).size().rename("n").reset_index().to_dict("records")
    reporting.write_json({"dataset_id": a.dataset, "split_id": a.split, "split_seed": C.SPLIT_SEEDS[a.split],
                          "checks": checks, "counts": counts,
                          "membership_sha256": hashlib.sha256("\n".join(man.review_id + ":" + man.split)
                                                              .encode()).hexdigest()},
                         P.split / "cohort_manifest.json")
    d = Data(P)
    reporting.write(F.build_R(d.frame), P.split / "features" / "R.parquet")
    reporting.write(F.natural_groups(d.frame), P.split / "features" / "natural_groups.parquet")
    reporting.write_json(F.feature_manifest("main", "CFULL", C.DETERMINISTIC_MASK_ID, C.ENCODER["dim"]),
                         P.split / "features" / "feature_manifest.json")
    reporting.write_json({
        "fit_population": {"description": "train reviews of this split (imputers, scalers, TF-IDF, B2 encoder)",
                           "n": int(len(d.idx["train"]))},
        "aggregation_population": {"description": "full observed context frame, label-free (A, P, graph)",
                                   "n": int(len(d.frame))},
        "imputation": "train medians per column; all-missing train column -> 0 with indicator kept",
        "scaling": "z-score on train rows for MLP/GNN; none for LightGBM", "dimension_reduction": "none"},
        P.split / "preprocessing_manifest.json")
    print(f"[prepare] {a.dataset}/{a.split}: " + ", ".join(f"{k}={len(v)}" for k, v in d.idx.items()))


# --- retention ----------------------------------------------------------------------------
def cmd_retention(a):
    P = Paths(a.out, a.dataset, a.split)
    d = Data(P)
    R = P.split / "retention"
    R.mkdir(parents=True, exist_ok=True)
    impl = hashlib.sha256(Path(retention.__file__).read_bytes() + Path(F.__file__).read_bytes()).hexdigest()
    cohort = np.isin(d.part, ("train", "validation", "test"))
    main_A = F.build_A(d.frame, codes=d.codes)
    manifest, profiles, tables, checks = [], [], [], {"nesting": {}, "cfull_equals_main": None, "c0_no_access": None}
    for ms in C.MASK_SEEDS:
        vals = {k: retention.incidence_values(a.dataset, a.split, ms, retention.PATHWAY_OF[k], d.ids, d.frame[col])
                for k, col in F.ENTITY_COLS.items()}
        lv = {lvl: retention.retained_masks(d.frame, a.split, lvl, ms, vals) for lvl in C.RETENTION_LEVELS}
        checks["nesting"][f"m{ms}"] = retention.check_nesting(lv)
        A = F.build_A(d.frame, lv["CP"], codes=d.codes)
        A.to_parquet(R / f"A_CP_m{ms}.parquet")
        manifest.append(retention.mask_manifest_row(d.frame, a.split, "CP", ms, lv["CP"], impl))
        profiles.append({"dataset_id": a.dataset, "split_id": a.split,
                         **retention.access_profile(A, "CP", f"m{ms}", cohort)})
        tables.append(retention.incidence_table(d.frame, a.split, "CP", ms, vals, lv["CP"]))
        checks.setdefault("paired_reverse_edges", {})[f"m{ms}"] = retention.check_paired(
            retention.edges_from_incidences(lv["CP"], d.codes))
    for lvl in ("C0", "CFULL"):
        m = retention.retained_masks(d.frame, a.split, lvl)
        A = F.build_A(d.frame, m, codes=d.codes)
        A.to_parquet(R / f"A_{lvl}_{C.DETERMINISTIC_MASK_ID}.parquet")
        manifest.append(retention.mask_manifest_row(d.frame, a.split, lvl, None, m, impl))
        profiles.append({"dataset_id": a.dataset, "split_id": a.split,
                         **retention.access_profile(A, lvl, C.DETERMINISTIC_MASK_ID, cohort)})
        nan = {k: np.full(len(d.frame), np.nan) for k in F.ENTITY_COLS}
        tables.append(retention.incidence_table(d.frame, a.split, lvl, None, nan, m))
        if lvl == "CFULL":
            checks["cfull_equals_main"] = bool(A.equals(main_A))
        else:
            checks["c0_no_access"] = bool((A[["author_count", "business_count", "author_access",
                                              "business_access"]] == 0).all().all())
    checks["cohort_identical_across_levels"] = True  # one frame/partition object feeds every level
    checks["label_blind"] = "mask inputs exclude labels (assert_label_free); permutation test in tests/"
    checks["representation"] = G.representation_checks(d.frame, d.codes)
    ok = (all(checks["nesting"].values()) and checks["cfull_equals_main"] and checks["c0_no_access"]
          and all(checks["paired_reverse_edges"].values()) and all(checks["representation"].values()))
    checks["passed"] = bool(ok)
    reporting.write_json(manifest, R / "context_mask_manifest.json")
    reporting.write(pd.DataFrame(profiles), R / "context_access_profile.csv")
    reporting.write(pd.concat(tables, ignore_index=True), R / "retained_incidences.parquet")
    reporting.write_json(checks, R / "context_checks.json")
    reporting.write_json(checks["representation"], P.split / "representation_checks.json")
    if not ok:
        raise SystemExit("[retention] context checks FAILED (stage fails, L353)")
    for p in profiles:
        print(f"[retention] {p['level']}/{p['mask_id']}: isolated {p['isolated_share']:.4f}")


# --- train ----------------------------------------------------------------------------------
def _frozen_settings_path(P):
    return P.split / "tuning" / "frozen_settings.json"


def _settings(model):
    fam = C.MODELS[model]["family"]
    return {"lightgbm": C.LGBM_SETTINGS, "mlp": C.MLP_SETTINGS, "graphsage": C.GNN_SETTINGS, "hgt": C.GNN_SETTINGS,
            "tfidf_logistic": C.TFIDF_SETTINGS, "deberta": C.DEBERTA_SETTINGS, "random": [{}]}[fam]


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def run_identity(P, rid):
    try:
        m, regime, level, mask, rep, pathway, s = rid.split(".")
        seed = int(s[1:])
        ms = int(mask[1:]) if level == "CP" else None
        if (m not in C.MODELS or regime not in ("main", "tuning", "controlled_retention")
                or level not in C.RETENTION_LEVELS or rep not in G.REPRESENTATIONS
                or pathway not in G.PATHWAY_VARIANTS or (level == "CP" and ms not in C.MASK_SEEDS)
                or rid != run_id(m, regime, level, ms, rep, pathway, seed)):
            raise ValueError(rid)
    except (ValueError, TypeError) as e:
        raise RuntimeError(f"invalid run identity: {rid}") from e
    return dict(dataset_id=P.ds, split_id=P.sp, run_id=rid, model_id=m, seed=seed,
                evaluation_regime=regime, retention_id=level, mask_id=mask, representation=rep, pathway=pathway)


def score_path(P, rid):
    return P.split / "tuning/scores" / f"{rid}.parquet" if ".tuning." in rid else P.run(rid)


def latest_run(P, rid):
    p = P.split / "run_registry.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, keep_default_na=False, float_precision="round_trip")
    df = df[(df.dataset_id == P.ds) & (df.split_id == P.sp) & (df.run_id == rid)]
    return df.iloc[-1].to_dict() if len(df) else None


def score_dependencies(P, d, rid):
    """L175: content-bound inputs, including labels and masks, before any fit/reuse."""
    ident = run_identity(P, rid)
    m, seed = ident["model_id"], ident["seed"]
    a = argparse.Namespace(tune=ident["evaluation_regime"] == "tuning")
    settings = _setting_for(a, P, m)
    files = [P.audit / "review_registry.parquet", P.split / "split_manifest.parquet",
             P.split / "cohort_manifest.json", P.split / "preprocessing_manifest.json",
             *[P.plan / n for n in ("analysis_plan.json", "explanation_plan.json", "context_plan.json",
                                   "model_manifest.json", "run_matrix.csv")]]
    if m not in ("B0", "B2") and not a.tune:
        files.append(score_path(P, run_id(m, "tuning", seed=C.TUNING_SEED)).with_suffix(".manifest.json"))
    if m not in ("B0", "B1", "B2"):
        ms = int(ident["mask_id"][1:]) if ident["retention_id"] == "CP" else None
        masks_for(P, d, ident["retention_id"], ms)
        files += [P.split / "features/R.parquet", P.split / "features/feature_manifest.json",
                  P.split / "retention/context_checks.json", P.split / "retention/context_mask_manifest.json"]
        if not pd.read_parquet(P.split / "features/R.parquet").equals(F.build_R(d.frame)):
            raise RuntimeError("R features are stale relative to registry")
    if m in C.T_DEPENDENT:
        load_T(P, d, seed)  # Never weaken the immutable T contract.
        encoder_run = main_run("B2", seed)
        if _load_scores(P, encoder_run, d) is None:
            raise RuntimeError(f"missing completed encoder producer: {encoder_run}")
        files += [P.seed(seed) / "T.npy", P.seed(seed) / "T_manifest.json",
                  P.run(encoder_run).with_suffix(".manifest.json")]
    source = Path(__file__).parent
    return {"identity": ident, "settings": settings,
            "inputs": {str(p.relative_to(P.out)): C.file_sha256(p) for p in files},
            "source": {str(p.relative_to(source)): C.file_sha256(p) for p in sorted(source.rglob("*.py"))},
            "labels_sha256": F.array_hash(d.y),
            "membership_sha256": _digest(list(zip(d.ids.tolist(), d.part.tolist())))}


def checkpoint_hashes(extra):
    """L175/176: verify ALL native members with dependencies bound by the score producer."""
    from .models import checkpoints as CP
    if not any(extra.get(k) for k in ("checkpoint", "checkpoint_manifest", "checkpoint_dependencies")):
        return {}
    if not all(extra.get(k) for k in ("checkpoint", "checkpoint_manifest", "checkpoint_dependencies")):
        raise RuntimeError("checkpoint requires independent checkpoint_dependencies and native manifest")
    meta, files = CP.verify(extra["checkpoint_manifest"], extra["checkpoint_dependencies"])
    if Path(extra["checkpoint"]).resolve() != files[meta["primary"]].resolve():
        raise RuntimeError("checkpoint primary differs from native manifest")
    out = {k: {"path": str(Path(extra[k]).resolve()), "files": {".": C.file_sha256(extra[k])}}
           for k in ("checkpoint", "checkpoint_manifest")}
    deps = CP.jsonable(extra["checkpoint_dependencies"])
    out["checkpoint_dependencies"] = {"content": deps, "sha256": _digest(deps)}
    return out


def cmd_train(a):
    # One run can have only one producer, including direct CLI calls outside the lane.
    P = Paths(a.out, a.dataset, a.split)
    regime = "tuning" if a.tune else ("main" if a.level == "CFULL" else "controlled_retention")
    rid = run_id(a.model, regime, a.level, a.mask_seed, a.representation, a.pathway, a.seed)
    from .lane import attempt_guard
    approvals = json.loads(os.environ.get("ECR_APPROVED_ATTEMPTS", "[]"))
    approvals += [os.environ.get("ECR_ATTEMPT_ID"), getattr(a, "retry_attempt", None)]
    attempt_guard(P, approvals, run_id=rid)
    lockpath = P.split / "runs" / f".{rid}.lock"
    lockpath.parent.mkdir(parents=True, exist_ok=True)
    with lockpath.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _train_locked(a)


def _train_locked(a):
    C.validate_decisions()  # Appendix A L387 gate
    P = Paths(a.out, a.dataset, a.split)
    if not (P.plan / "analysis_plan.json").exists():
        raise SystemExit("analysis_plan.json missing: run `ecr plan` (registration precedes training, L79)")
    m = a.model
    resume = getattr(a, "resume", False)
    if resume and (m not in C.GPU_MODELS or (a.tune and len(_settings(m)) != 1)):
        raise ValueError("epoch resume supports only a single-setting neural fit, not B0/B1/trees or tuning searches")
    mp = P.plan / "model_manifest.json"
    if not mp.exists() or json.loads(mp.read_text()) != json.loads(json.dumps(model_declaration())):
        raise SystemExit("plan/model_manifest.json must match the implementation before training")
    if a.tune and a.seed != C.TUNING_SEED:
        raise SystemExit(f"tuning uses the single registered tuning seed {C.TUNING_SEED} (CONFIRM_1)")
    if a.tune and (a.level != "CFULL" or a.representation != "RC-LOO" or a.pathway != "full"):
        raise SystemExit("tuning is restricted to the registered full-context main representation (L171)")
    regime = "tuning" if a.tune else ("main" if a.level == "CFULL" else "controlled_retention")
    if regime == "controlled_retention" and m not in C.CONTEXT_MODELS:
        raise SystemExit(f"Stage 12A fits only {C.CONTEXT_MODELS} (L339)")
    rid = run_id(m, regime, a.level, a.mask_seed, a.representation, a.pathway, a.seed)
    t0 = time.time()
    d = Data(P)
    prev = latest_run(P, rid)
    out = score_path(P, rid)
    if prev is not None and prev["status"] in ("completed", "tuning_completed"):
        _load_scores(P, rid, d)
        print(f"[train] {rid}: verified existing completion; no fit")
        return
    if prev is not None and getattr(a, "retry_attempt", None) != prev.get("attempt_id", "legacy"):
        raise RuntimeError(f"{rid}: {prev['status']}; retry requires explicit scoped approval for attempt "
                           f"{prev.get('attempt_id', 'legacy')}")
    if resume and (prev is None or not prev.get("attempt_id")
                   or getattr(a, "retry_attempt", None) != prev["attempt_id"]):
        raise RuntimeError("resume requires explicit scoped approval via --retry-attempt for the previous attempt")
    if out.exists() or out.with_suffix(".manifest.json").exists():
        raise RuntimeError(f"{rid}: unknown/incomplete provenance; preserve existing artifacts, use a new output scope")
    rec = {"run_id": rid, "dataset_id": a.dataset, "split_id": a.split, "seed": a.seed, "model_id": m,
           "evaluation_regime": regime, "retention_id": a.level, "retention_fraction": C.RETENTION_LEVELS[a.level],
           "mask_id": retention.mask_id(a.level, a.mask_seed), "mask_seed": a.mask_seed,
           "representation": a.representation, "pathway": a.pathway, "environment": env_info(),
           "numeric_precision": numeric_precision(m),
           "protocol_version": C.PROTOCOL_VERSION, "data_version": "v1", "checkpoint": "", "feature_hash": "",
           "edge_hash": "", "config_hash": "", "runtime_s": np.nan, "peak_mem_GB": np.nan, "status": "started",
           "failure_reason": "", "trainable_params": np.nan, "best_epoch": np.nan, "val_AP": np.nan,
           "hardware": platform.node(), "attempt_id": os.environ.get("ECR_ATTEMPT_ID") or uuid.uuid4().hex,
           "retry_of": getattr(a, "retry_attempt", None), "phase": "tuning" if a.tune else "final"}
    try:
        deps = score_dependencies(P, d, rid)
        rec["config_hash"] = _digest(deps)
        # Persist the validated binding before fitting; SIGKILL cannot run the finalizer.
        reporting.append_csv(pd.DataFrame([rec]), P.split / "run_registry.csv", "run_registry.csv")
        if resume and prev.get("config_hash") != rec["config_hash"]:
            raise RuntimeError("resume dependencies differ from approved previous attempt")
        if m == "B2":
            existing = [p.name for p in (P.seed(a.seed) / "T.npy", P.seed(a.seed) / "T_manifest.json",
                                        P.seed(a.seed) / "B2_encoder") if p.exists()]
            if existing:
                raise SystemExit(f"B2 artifacts {existing} already exist; a T cache is never overwritten (L107)")
        fit_start = time.perf_counter()
        scores, extra, tune_log, setting = _fit(a, P, d, rec)
        rec["fit_pipeline_s"] = time.perf_counter() - fit_start
        rec["timing_boundary"] = "_fit: feature build + candidate fit + score export; not separated"
        rec.update(extra)
        if deps != score_dependencies(P, Data(P), rid) or setting not in deps["settings"]:
            raise RuntimeError("dependencies or selected configuration changed during fit")
        checkpoints = checkpoint_hashes(extra)
        if m != "B0" and not checkpoints:
            raise RuntimeError("learned score producer requires a verified native checkpoint")
        if np.shape(scores) != (len(d.ids),):
            raise RuntimeError("incomplete score cohort")
        if not np.isfinite(scores).all():
            raise FloatingPointError("non-finite scores")
        reporting.write(pd.DataFrame({"run_id": rid, "dataset_id": a.dataset, "split_id": a.split, "seed": a.seed,
                                      "review_id": d.ids, "partition": d.part, "raw_score": scores,
                                      "evaluation_eligible": d.part != "context",
                                      "evaluation_regime": regime, "retention_id": a.level,
                                      "mask_id": rec["mask_id"], "feature_hash": rec["feature_hash"],
                                      "edge_hash": rec["edge_hash"], "config_hash": rec["config_hash"],
                                      "attempt_id": rec["attempt_id"]}), out, "review_scores.parquet")
        if tune_log and a.tune:
            reporting.append_csv(pd.DataFrame(tune_log).assign(model_id=m, tuning_seed=C.TUNING_SEED, run_id=rid),
                                 P.split / "tuning" / "tuning_log.csv", "tuning_log.csv")
            _freeze_setting(P, m, setting)
        manifest = {"identity": run_identity(P, rid), "dependencies": deps, "config_hash": rec["config_hash"],
                    "attempt_id": rec["attempt_id"], "setting": setting,
                    "score_sha256": C.file_sha256(out), "score_content_sha256": F.array_hash(np.asarray(scores)),
                    "feature_hash": rec["feature_hash"], "edge_hash": rec["edge_hash"], "checkpoints": checkpoints}
        if m == "B2":
            manifest["T_manifest_sha256"] = C.file_sha256(P.seed(a.seed) / "T_manifest.json")
            load_T(P, d, a.seed, producer=manifest)
        mp = out.with_suffix(".manifest.json")
        reporting.write_json(manifest, mp)
        rec["producer_sha256"] = C.file_sha256(mp)
        rec["score_sha256"] = manifest["score_sha256"]
        rec["checkpoint_hashes"] = json.dumps(checkpoints, sort_keys=True)
        rec["status"] = "tuning_completed" if a.tune else "completed"
    except (Exception, SystemExit, KeyboardInterrupt) as e:  # noqa: BLE001 - failures are recorded, never hidden (L174)
        rec.update(status="failed", failure_reason=f"{type(e).__name__}: {e}")
        raise
    finally:
        rec["runtime_s"] = time.time() - t0
        reporting.append_csv(pd.DataFrame([rec]), P.split / "run_registry.csv", "run_registry.csv")
        print(f"[train] {rid}: {rec['status']} val_AP={rec['val_AP']} {rec['failure_reason']}")


def _freeze_setting(P, model, setting):
    p = _frozen_settings_path(P)
    cur = json.loads(p.read_text()) if p.exists() else {}
    if model in cur and cur[model] != setting:
        raise RuntimeError(f"{model} setting already frozen as {cur[model]}")
    cur[model] = setting
    reporting.write_json(cur, p)


def _setting_for(a, P, model):
    if model in ("B0", "B2"):
        return _settings(model)
    if a.tune:
        return _settings(model)
    p = _frozen_settings_path(P)
    frozen = json.loads(p.read_text()) if p.exists() else {}
    if model not in frozen:
        raise SystemExit(f"{model}: no frozen setting; run `ecr train --tune --seed {C.TUNING_SEED}` first (L171)")
    # L170-175: final settings come from a validated completed search, never the frozen file alone.
    if frozen[model] not in _settings(model):
        raise RuntimeError(f"{model}: frozen setting is not registered")
    tuning = _load_scores(P, run_id(model, "tuning", seed=C.TUNING_SEED))
    # The tuning reader uses the registered grid above, so this validation cannot recurse into finals.
    if tuning is None or tuning.attrs["setting"] != frozen[model]:
        raise RuntimeError(f"{model}: frozen setting differs from selected completed tuning producer")
    return [frozen[model]]


def _fit(a, P, d: Data, rec: dict):
    """Build the registered inputs for this run condition and fit. Returns (scores, extra, tuning_log, setting)."""
    m, tr, va = a.model, d.idx["train"], d.idx["validation"]
    settings = _setting_for(a, P, m)
    if m == "B0":
        return _b0(d, a.seed)
    from .models import checkpoints as CP
    checkpoint_dir = P.split / "checkpoints" / rec["run_id"]
    caller_deps = {"dataset_id": d.ds, "split_id": d.sp, "run_id": rec["run_id"],
                   "review_ids": CP.digest(d.ids), "partitions": CP.digest(d.part),
                   "labels": F.array_hash(d.y), "plan": C.file_sha256(P.plan / "analysis_plan.json"),
                   "score_dependencies_sha256": rec["config_hash"]}  # L175/464: exact resume binding
    # The owning launcher may supply its existing NFS root; no background GPU holder.
    backup_root = getattr(a, "checkpoint_backup", None) or os.environ.get("ECR_CHECKPOINT_BACKUP_ROOT")
    backup = Path(backup_root) / d.ds / d.sp / "checkpoints" / rec["run_id"] if backup_root else None
    resume = getattr(a, "resume", False)  # explicit only; never auto-retry a failed fit
    if m == "B1":
        from .models import baselines
        text = d.frame["text"].to_numpy()
        s, log, st, extra = baselines.fit_b1(text[tr], d.y[tr], text[va], d.y[va], text, a.seed, settings,
            checkpoint_dir=checkpoint_dir, dependencies=caller_deps)
        if backup is not None:
            CP.copy_bundle(extra["checkpoint_manifest"], backup, extra["checkpoint_dependencies"])
        return s, {**extra, "val_AP": E.average_precision(d.y[va], s[va])}, log, st
    if m == "B2":
        sd = P.seed(a.seed)
        done = [p.name for p in (sd / "T.npy", sd / "T_manifest.json", sd / "B2_encoder") if p.exists()]
        if done:
            raise SystemExit(f"B2 artifacts {done} already exist in {sd}; a T cache is never overwritten (L107)")
        deps = t_dependencies(P, d, a.seed)  # fixed before the multi-hour fit
        from .models import deberta
        res = deberta.fit_and_encode(d.frame["text"].to_numpy(), d.y, tr, va, a.seed, settings[0], a.device,
            checkpoint_dir=checkpoint_dir, dependencies={**caller_deps, "T": deps}, resume=resume, backup_dir=backup)
        check_T(res["T"], len(d.ids))
        sd.mkdir(parents=True, exist_ok=True)

        np.save(sd / "T.npy", res["T"])
        reporting.write_json({**deps, "T_sha256": F.array_hash(res["T"]), "best_epoch": res["best_epoch"],
                              "history": res["history"], "timings_s": res["timings_s"],
                              "producer": {"identity": run_identity(P, rec["run_id"]),
                                           "attempt_id": rec["attempt_id"], "checkpoints": checkpoint_hashes(res)}},
                             sd / "T_manifest.json")  # written last: no manifest -> incomplete cache
        extra = {k: v for k, v in res.items() if k not in ("scores", "T", "model", "tokenizer")}
        return res["scores"], {**extra, "feature_hash": F.array_hash(res["T"])}, [], settings[0]

    masks = masks_for(P, d, a.level, a.mask_seed)
    A = G.review_A(d.frame, d.codes, masks, a.representation)
    R = pd.read_parquet(P.split / "features" / "R.parquet")
    T = P_ = None
    if m in C.T_DEPENDENT:
        T = load_T(P, d, a.seed)
        if "P" in C.MODELS[m]["inputs"]:
            P_ = F.build_P(d.frame, T, masks, codes=d.codes)
    bundle = F.raw_bundle(T, R, A, P_)
    feat_hash = F.array_hash(*[b for _, b in F.model_inputs(m, bundle)]) if m not in ("G1", "G2") else \
        F.array_hash(bundle["T"], bundle["R"], bundle["A"])
    base = {"feature_hash": feat_hash, "edge_hash": F.array_hash(masks["author"], masks["business"])}
    if C.MODELS[m]["family"] == "lightgbm":
        from .models import lightgbm
        s, log, st, size = lightgbm.fit(m, bundle, d.y, tr, va, a.seed, settings,
            checkpoint_dir=checkpoint_dir, dependencies=caller_deps)
        if backup is not None:
            CP.copy_bundle(size["checkpoint_manifest"], backup, size["checkpoint_dependencies"])
        return s, {**base, **size, "val_AP": E.average_precision(d.y[va], s[va]),
                   "trainable_params": size["n_leaves_total"], "best_epoch": size["n_trees"]}, log, st
    return _fit_torch(a, d, m, bundle, masks, settings, base, checkpoint_dir=checkpoint_dir,
                      dependencies=caller_deps, resume=resume, backup_dir=backup)


def _b0(d, seed):
    from .models import baselines
    s = baselines.b0_scores(len(d.ids), seed)
    return s, {"val_AP": E.average_precision(d.y[d.idx["validation"]], s[d.idx["validation"]])}, [], {}


def _fit_torch(a, d, m, bundle, masks, settings, base, *, checkpoint_dir, dependencies=None,
               resume=False, backup_dir=None):
    from .models import graphsage, hgt, mlp
    tr, va = d.idx["train"], d.idx["validation"]
    results = []
    if resume and len(settings) != 1:
        raise ValueError("resume one explicit setting, not an entire tuning search")
    for i, st in enumerate(settings):
        options = dict(checkpoint_dir=Path(checkpoint_dir) / f"cfg{i:02d}", dependencies=dependencies,
                       resume=resume, backup_dir=Path(backup_dir) / f"cfg{i:02d}" if backup_dir else None)
        if m in ("D0", "B4a", "B5"):
            res = mlp.fit(m, bundle, d.y, tr, va, a.seed, st, a.device, **options)
        else:
            t0 = time.perf_counter()
            x, prep = mlp.mlp_design("B4a", bundle, tr, return_state=True)
            preprocess_s = time.perf_counter() - t0
            nA = bundle["A"].shape[1]
            full_A_proc = x[:, -nA:].copy()
            x[:, -nA:] = G.neutralize_review_A(full_A_proc, a.representation)
            t0 = time.perf_counter()
            arrays = G.build_graph_arrays(d.frame, d.codes, x, masks, a.representation, a.pathway,
                                          full_A_proc=full_A_proc)
            arrays["preprocessing"] = prep
            graph_s = time.perf_counter() - t0
            checks = None
            if a.representation in ("SH-Full", "RC-Full"):
                other_rep = "RC-Full" if a.representation == "SH-Full" else "SH-Full"
                other_x = x.copy()
                other_x[:, -nA:] = G.neutralize_review_A(full_A_proc, other_rep)
                other = G.build_graph_arrays(d.frame, d.codes, other_x, masks, other_rep, a.pathway,
                                             full_A_proc=full_A_proc)
                sh, rc = (arrays, other) if a.representation == "SH-Full" else (other, arrays)
                checks = G.representation_checks(d.frame, d.codes, masks, sh=sh, rc=rc)
                if not all(checks.values()):
                    raise ValueError(f"fitted representation checks failed: {checks}")
            res = (graphsage.fit_g1 if m == "G1" else hgt.fit)(arrays, d.y, tr, va, a.seed, st, a.device, **options)
            res["timings_s"].update(preprocessing=preprocess_s, graph_construction=graph_s)
            if checks is not None:
                res["representation_checks"] = checks
        results.append((res["val_AP"], i, res))
    log = [{"config_id": f"{m}_cfg{i:02d}", **settings[i], "val_AP": ap, "selected": False,
            "checkpoint": r["checkpoint"], "checkpoint_manifest": r["checkpoint_manifest"],
            "history": r["history"], "timings_s": r["timings_s"]} for ap, i, r in results]
    ap, i, res = max(results, key=lambda r: (r[0], -r[1]))  # ties -> earliest registered setting
    log[i]["selected"] = True
    extra = {**base, **{k: v for k, v in res.items() if k != "scores"}}
    return res["scores"], extra, (log if a.tune else []), settings[i]


def _legacy_v13_deps_ok(man, P, d, rid) -> bool:
    """HGT_FIX_20261030 (user-approved variant, 2026-10-30): mixed-root provenance exception.
    Rows produced under the pinned immutable prior v1.3 tree are accepted ONLY if their recorded
    dependency map matches that tree's map exactly (recomputed at runtime from the prior tree).
    Fail-closed: any other mismatch returns False and the caller raises."""
    try:
        cur = score_dependencies(P, d, rid)
        src = Path(C.PRIOR_V13_TREE) / "src" / "ecr"
        if not src.is_dir():
            return False
        prior_source = {str(p.relative_to(src)): C.file_sha256(p) for p in sorted(src.rglob("*.py"))}
        if set(prior_source) != set(cur["source"]):
            return False
        prior = dict(cur)
        prior["source"] = prior_source
        return man.get("dependencies") == prior and man.get("config_hash") == _digest(prior)
    except Exception:
        return False


# --- select ------------------------------------------------------------------------------------
def _load_scores(P, rid, d=None) -> pd.DataFrame | None:
    """Single trust boundary for selection, evaluation, resampling and lane reuse (L175/506).

    Legacy scores lacking a producer manifest require a separate explicit provenance review;
    this reader never upgrades or rewrites them, nor falls back to a historical success.
    """
    p, rec = score_path(P, rid), latest_run(P, rid)
    mp = p.with_suffix(".manifest.json")
    if rec is None:
        if p.exists() or mp.exists():
            raise RuntimeError(f"{rid}: unknown score provenance")
        return None
    expected_status = "tuning_completed" if ".tuning." in rid else "completed"
    if rec["status"] != expected_status:
        raise RuntimeError(f"{rid}: latest status {rec['status']}; reuse blocked; retry requires explicit approval")
    if not p.exists() or not mp.exists():
        raise RuntimeError(f"{rid}: completed but artifact/provenance missing")
    if rec.get("producer_sha256") != C.file_sha256(mp):
        raise RuntimeError(f"{rid}: producer provenance missing or mutated")
    man = json.loads(mp.read_text())
    d = Data(P) if d is None else d
    ident = run_identity(P, rid)
    if man.get("identity") != ident or any(rec.get(k) != v for k, v in ident.items()):
        raise RuntimeError(f"{rid}: producer/registry identity mismatch")
    deps = score_dependencies(P, d, rid)
    if man.get("dependencies") != deps or man.get("config_hash") != _digest(deps):
        # HGT_FIX_20261030: documented user-approved variant (decision_log + _legacy_v13_deps_ok)
        if not _legacy_v13_deps_ok(man, P, d, rid):
            raise RuntimeError(f"{rid}: different configuration or stale dependencies")
    if man.get("setting") not in deps["settings"]:
        raise RuntimeError(f"{rid}: selected setting is not registered for this producer")
    for k in ("config_hash", "attempt_id", "score_sha256", "feature_hash", "edge_hash"):
        if man.get(k) != rec.get(k):
            raise RuntimeError(f"{rid}: registry/producer {k} mismatch")
    if C.file_sha256(p) != man["score_sha256"]:
        raise RuntimeError(f"{rid}: score file mutated")
    cp = man.get("checkpoints", {})
    if ident["model_id"] != "B0" and not cp:
        raise RuntimeError(f"{rid}: learned producer lacks native checkpoint provenance")
    if cp != checkpoint_hashes({k: v.get("path", v.get("content")) for k, v in cp.items()}):
        raise RuntimeError(f"{rid}: checkpoint content changed")
    df = pd.read_parquet(p)
    fixed = {k: v for k, v in ident.items() if k not in ("model_id", "representation", "pathway")}
    fixed.update({k: man[k] for k in ("config_hash", "attempt_id", "feature_hash", "edge_hash")})
    if any(k not in df or not df[k].eq(v).all() for k, v in fixed.items()):
        raise RuntimeError(f"{rid}: score identity/configuration mismatch")
    if (not df.review_id.equals(pd.Series(d.ids, name="review_id"))
            or not np.array_equal(df.partition, d.part)
            or not np.array_equal(df.evaluation_eligible, d.part != "context")):
        raise RuntimeError(f"{rid}: score cohort/partition/eligibility mismatch (L556)")
    scores = df.raw_score.to_numpy()
    if not np.isfinite(scores).all() or F.array_hash(scores) != man["score_content_sha256"]:
        raise RuntimeError(f"{rid}: nonfinite or mutated score content")
    if ident["model_id"] == "B2":
        load_T(P, d, ident["seed"], producer=man)
    df.attrs["binding"] = {k: man[k] for k in ("score_sha256", "score_content_sha256", "attempt_id", "config_hash")}
    df.attrs["setting"] = man["setting"]
    return df


def _part_scores(P, d, rid, part):
    df = _load_scores(P, rid, d)
    return None if df is None else df.raw_score.to_numpy()[d.idx[part]]


def selection_binding(P, d, seed, run_ids):
    # L459/506: bind both the exact validation membership and the complete input score artifacts.
    va = d.idx["validation"]
    binding = {"dataset_id": P.ds, "split_id": P.sp, "seed": seed,
               "validation_membership_sha256": _digest(d.ids[va].tolist()),
               "validation_labels_sha256": F.array_hash(d.y[va]), "scores": {}}
    for m, rid in run_ids.items():
        if rid != main_run(m, seed):
            raise RuntimeError("selection binding contains a non-main or wrong-seed candidate")
        df = _load_scores(P, rid, d)
        if df is None:
            raise RuntimeError(f"selection binding missing score: {rid}")
        binding["scores"][m] = {"run_id": rid, **df.attrs["binding"],
                                "validation_score_sha256": F.array_hash(df.raw_score.to_numpy()[va])}
    return binding


def validate_selection(P, d, sel):
    if (sel.get("dataset_id"), sel.get("split_id")) != (P.ds, P.sp):
        raise RuntimeError("selection identity mismatch")
    if sel.get("selection_sha256") != _digest({k: v for k, v in sel.items() if k != "selection_sha256"}):
        raise RuntimeError("selection binding/payload missing or mutated")
    if sel.get("validation_binding") != selection_binding(P, d, sel["seed"], sel["run_ids"]):
        raise RuntimeError("selection validation binding changed")


def cmd_select(a):
    P = Paths(a.out, a.dataset, a.split)
    d = Data(P)
    val = {m: s for m in ("B1", "B2", "B3", "B4a", "B4b", "B5", "B6", "G1", "G2")
           if (s := _part_scores(P, d, main_run(m, a.seed), "validation")) is not None}
    rec = selection.run_selection(val, d.pop("validation"), reduced_pool=a.reduced_pool)
    rec.update(dataset_id=a.dataset, split_id=a.split, seed=a.seed,
               run_ids={m: main_run(m, a.seed) for m in val}, frozen_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               selection_scope="reduced_pool_sensitivity" if rec["reduced_pool"] else "full_registered_pool")
    rec["validation_binding"] = selection_binding(P, d, a.seed, rec["run_ids"])
    rec["selection_sha256"] = _digest(rec)
    sd = P.seed(a.seed)
    reporting.write_json(rec, sd / "selection.json")
    key = {"dataset_id": a.dataset, "split_id": a.split, "seed": a.seed}
    for name, rows in (("fusion_selection.csv", rec["fusion"]), ("policy_selection.csv", rec["policies"])):
        cols = [c for c in reporting.CONTRACTS[name] if c not in key]
        reporting.write(pd.DataFrame(rows, columns=list(dict.fromkeys(cols + list(rows[0]) if rows else cols)))
                        .assign(**key), sd / name)
    print(f"[select] aliases {rec['aliases']}; reduced_pool={rec['reduced_pool']}")


# --- evaluate ------------------------------------------------------------------------------------
def policy_test_scores(P, d, sel) -> dict[str, np.ndarray]:
    """Frozen selections applied to test (no optimization). Keys: name@objective."""
    validate_selection(P, d, sel)
    val = {m: _part_scores(P, d, rid, "validation") for m, rid in sel["run_ids"].items()}
    test = {m: _part_scores(P, d, rid, "test") for m, rid in sel["run_ids"].items()}
    out = {}
    for f in sel["fusion"]:
        out[f"{f['family']}@{f['objective']}{f['budget']}"] = selection.apply_policy(f, val, test, sel["aliases"])
    for p in sel["policies"]:
        out[f"{p['pool_id']}@{p['objective']}{p['budget']}"] = selection.apply_policy(p, val, test, sel["aliases"])
    return out


def cmd_evaluate(a):
    P = Paths(a.out, a.dataset, a.split)
    d = Data(P)
    sd = P.seed(a.seed)
    if not (sd / "selection.json").exists():
        raise SystemExit("selection.json missing: validation selections must be frozen before test (L459)")
    sel = json.loads((sd / "selection.json").read_text())
    if sel.get("seed") != a.seed:
        raise RuntimeError("selection seed mismatch")
    te = d.idx["test"]
    y, keys, ids = d.y[te], d.keys[te], d.ids[te]
    key = {"dataset_id": a.dataset, "split_id": a.split, "seed": a.seed}
    scored = {}
    for p in sorted((P.split / "runs").glob(f"*.s{a.seed}.parquet")):
        scored[p.stem] = _part_scores(P, d, p.stem, "test")
    scored.update(policy_test_scores(P, d, sel))
    ng = pd.read_parquet(P.split / "features" / "natural_groups.parquet").iloc[te].reset_index(drop=True)
    bm, rm, cm = [], [], []
    for name, s in scored.items():
        rm.append({**key, "run_or_policy": name, "scope": "global_queue", "condition": "all",
                   **E.ranking_metrics(y, s)})
        bm += [{**key, "run_or_policy": name, "scope": "global_queue", "condition": "all", **m}
               for m in E.all_budget_metrics(y, s, keys, ids)]
        if ".main." in name or "@" in name:
            cm += condition_metrics(y, s, keys, ids, ng, {**key, "run_or_policy": name})
    reporting.write(pd.DataFrame(bm), sd / "budget_metrics.csv")
    reporting.write(pd.DataFrame(rm), sd / "ranking_metrics.csv")
    pd.DataFrame(cm).to_csv(sd / "condition_metrics.csv", index=False)
    ov, tv = [], []
    order = {n: E.queue_order(s, keys, ids) for n, s in scored.items()}
    for b in C.BUDGETS:
        k = E.budget_k(b, len(te))
        obj = f"precision{b}"
        for fam, comp in (("F_G", "G"), ("F_N", "N")):
            if comp not in sel["aliases"] or "B2" not in sel["run_ids"]:
                continue
            ia, ib = E.queue_sets(order[main_run("B2", a.seed)], order[main_run(sel["aliases"][comp], a.seed)], k)
            ov.append({**key, "component_a": "B2", "component_b": sel["aliases"][comp], "fusion": fam, "budget": b,
                       **E.overlap(ia, ib, y)})
            fname, sname = f"{fam}@{obj}", f"best_standalone@{obj}"
            if fname in order and sname in order:
                f_in, s_in = E.queue_sets(order[fname], order[sname], k)
                tv.append({**key, "first": fname, "comparator": sname, "budget": b, **E.turnover(f_in, s_in, y)})
    reporting.write(pd.DataFrame(ov, columns=reporting.CONTRACTS["queue_overlap.csv"] + ["fusion"]),
                    sd / "queue_overlap.csv")
    reporting.write(pd.DataFrame(tv, columns=reporting.CONTRACTS["queue_turnover.csv"]), sd / "queue_turnover.csv")
    print(f"[evaluate] {len(scored)} runs/policies on {len(te)} test reviews")


def condition_metrics(y, s, keys, ids, ng, key) -> list[dict]:
    """Natural groups (L297-303): global-queue allocation and within-group diagnostic queues."""
    rows = []
    order = E.queue_order(s, keys, ids)
    for col in ("author_group", "business_group"):
        g = ng[col].to_numpy()
        for b in C.BUDGETS:
            take = E.queue_take(order, E.budget_k(b, len(y))) > 0
            for gid in pd.unique(g):
                m = g == gid
                pos, n = int(y[m].sum()), int(m.sum())
                flag = n < C.GROUP_MIN_REVIEWS or min(pos, n - pos) < C.GROUP_MIN_PER_CLASS
                tp = int((take & m & (y == 1)).sum())
                rows.append({**key, "scope": "global_queue", "condition": f"{col}={gid}", "budget": b,
                             "n_group": n, "group_prevalence": pos / n if n else np.nan, "selected": int((take & m).sum()),
                             "TP": tp, "recall": tp / pos if pos else np.nan, "support_limited": flag})
                wm = E.budget_metrics(y[m], s[m], keys[m], ids[m], b)
                rows.append({**key, "scope": "within_group_queue", "condition": f"{col}={gid}", "budget": b,
                             "n_group": n, "group_prevalence": pos / n if n else np.nan, **wm,
                             "AP": E.average_precision(y[m], s[m]), "support_limited": flag or wm["coarse_queue"]})
    return rows


# --- resample ---------------------------------------------------------------------------------
MODEL_CONTRASTS = [(cid, f, c) for cid, (f, c) in C.CONTRASTS.items()
                   if f in C.MODELS and c in C.MODELS]  # INFO_*, GRAPH_*, ARCH


def contrast_pairs(sel, obj: str, seed: int) -> list[tuple[str, str, str]]:
    """(contrast_id, first_name, comparator_name) for one seed and objective; names index test scores."""
    pairs = [(cid, main_run(f, seed), main_run(c, seed)) for cid, f, c in MODEL_CONTRASTS]
    al = sel["aliases"]
    for g in ("G1", "G2"):
        if "N" in al:
            pairs.append((f"GRAPH_{g}_N", main_run(g, seed), main_run(al["N"], seed)))
        pairs.append((f"GRAPH_{g}_BESTNONGRAPH", main_run(g, seed), f"best_nongraph_standalone@{obj}"))
    pairs += [("FUSION_STANDALONE", f"F_G@{obj}", f"best_standalone@{obj}"),
              ("FUSION_CONTROL", f"F_G@{obj}", f"F_N@{obj}"),
              ("GRAPH_POLICY_PREMIUM", f"graph_policy@{obj}", f"nongraph_policy@{obj}")]
    if obj != "AP":
        pairs.append(("POLICY_SWITCH", f"budget_specific_policy@{obj}", "fixed_policy@mean_lift_fixed"
                      + ",".join(C.FIXED_POLICY_BUDGETS)))
    return pairs


def registered_matrix(P):
    """Frozen matrix, not available successes, defines required seeds/masks/pools (L174/290)."""
    matrix = pd.read_csv(P.plan / "run_matrix.csv")
    try:
        pd.testing.assert_frame_equal(matrix.fillna(""), plan.run_matrix().fillna(""),
                                      check_dtype=False, check_exact=True)
    except AssertionError as e:
        raise RuntimeError("frozen run_matrix semantic mismatch") from e
    rows = matrix[(matrix.dataset_id == P.ds) & (matrix.split_id == P.sp) & matrix.required].copy()
    rows["run_id"] = [run_id(r.model_id, r.evaluation_regime, r.retention_id,
                             None if r.mask_id == C.DETERMINISTIC_MASK_ID else int(r.mask_id[1:]),
                             r.representation, r.pathway, int(r.seed)) for r in rows.itertuples()]
    if rows.empty or rows.run_id.duplicated().any():
        raise RuntimeError("missing/duplicate required matrix runs")
    return rows


def analysis_inputs(P, d):
    rows = registered_matrix(P)
    seeds = sorted(map(int, rows.seed.unique()))
    missing = [s for s in seeds if not (P.seed(s) / "selection.json").exists()]
    if missing:
        raise RuntimeError(f"incomplete registered selection seed set: missing {missing}")
    selections, scores = {}, {}
    for s in seeds:
        sel = json.loads((P.seed(s) / "selection.json").read_text())
        core = rows[(rows.seed == s) & rows.stage.isin(["main", "additional_split"])]
        expected = set(core.model_id) - {"D0", "B0"}
        if sel.get("seed") != s or set(sel.get("run_ids", {})) != expected:
            raise RuntimeError(f"incomplete or wrong registered candidate pool for seed {s}")
        if (P.sp != C.PRIMARY_SPLIT) != bool(sel.get("reduced_pool")):
            raise RuntimeError("additional-split selection must retain reduced-pool scope")
        validate_selection(P, d, sel)
        selections[s] = sel
    for r in rows.itertuples():
        df = _load_scores(P, r.run_id, d)
        if df is None:
            raise RuntimeError(f"incomplete registered scores: {r.run_id}")
        scores[(int(r.seed), r.run_id)] = df.raw_score.to_numpy()[d.idx["test"]]
    return seeds, selections, scores


def comparison_refs(sel, name):
    """Exact policy choice and component runs (L567), never truncated to a family label."""
    if "@" not in name:
        return {"id": name, "runs": [name]}
    family, objective = name.split("@", 1)
    rows = sel["fusion"] if family in selection.FUSION_COMPONENTS else sel["policies"]
    row = next(r for r in rows if r.get("family", r.get("pool_id")) == family
               and r["objective"] + r["budget"] == objective)
    fam = row.get("family", row.get("selected_family"))
    models = (["B2", sel["aliases"][selection.FUSION_COMPONENTS[fam]]]
              if fam in selection.FUSION_COMPONENTS else [row["selected_model"]])
    return {"id": name, "runs": [sel["run_ids"][m] for m in models], "selection": row,
            "selection_sha256": sel["selection_sha256"]}


def context_refs(P, cid, g, c, seeds):
    levels = {"CTX_FULL_NONE": ["CFULL", "C0"], "CTX_PARTIAL_NONE": ["CP", "C0"],
              "CTX_FULL_PARTIAL": ["CFULL", "CP"]}.get(cid, [cid.removeprefix("CTX_GAP_")])
    rows = registered_matrix(P)
    rows = rows[(rows.representation == "RC-LOO") & (rows.pathway == "full") & rows.retention_id.isin(levels)]
    masks = sorted(rows.loc[rows.retention_id == "CP", "mask_id"].unique()) if "CP" in levels else [C.DETERMINISTIC_MASK_ID]
    return {"levels": json.dumps(levels), "seed_ids": json.dumps(seeds), "mask_ids": json.dumps(masks),
            "n_seeds": len(seeds), "n_masks": len(masks), "endpoint_mask_id": C.DETERMINISTIC_MASK_ID,
            "first_runs": json.dumps({s: rows[(rows.seed == s) & (rows.model_id == g)].run_id.tolist() for s in seeds}),
            "comparator_runs": json.dumps({s: rows[(rows.seed == s) & (rows.model_id == c)].run_id.tolist() for s in seeds})}


def cmd_resample(a):
    P = Paths(a.out, a.dataset, a.split)
    d = Data(P)
    te = d.idx["test"]
    y, keys, ids = d.y[te], d.keys[te], d.ids[te]
    seeds, selections, validated = analysis_inputs(P, d)
    objs = ["AP"] + [f"precision{b}" for b in C.BUDGETS]
    metric_key = {o: ("AP" if o == "AP" else ("precision", o[len("precision"):])) for o in objs}
    ranked, specs = {}, []  # specs: (contrast_id, obj, [(first, comp) per seed])
    for s in seeds:
        sel = selections[s]
        scores = {rid: v for (seed, rid), v in validated.items() if seed == s}
        scores.update(policy_test_scores(P, d, sel))
        for n, v in scores.items():
            ranked[(s, n)] = E.Ranked(v, keys, ids)
        for o in objs:
            for cid, f, c in contrast_pairs(sel, o, s):
                specs.append((cid, o, s, f, c))
    by = {}
    for cid, o, s, f, c in specs:
        if (s, f) not in ranked or (s, c) not in ranked:
            raise RuntimeError(f"incomplete registered contrast {cid}: {s}, {f}, {c}")
        by.setdefault((cid, o), []).append((s, f, c))
    ctx = context_specs(P, seeds, validated=set(validated))

    def estimates(w):
        cache = {}

        def met(s, n):
            if (s, n) not in cache:
                cache[(s, n)] = ranked[(s, n)].metrics(y, w)
            return cache[(s, n)]
        out = {}
        for (cid, o), lst in by.items():
            mk = metric_key[o]
            out[(cid, o, "", "")] = float(np.mean([met(s, f)[mk] - met(s, c)[mk] for s, f, c in lst]))
        for (cid, g, c, o), fn in ctx.items():
            out[(cid, o, g, c)] = fn(lambda s, n: met(s, n)[metric_key[o]])
        return out

    point = estimates(None)
    uc, bc = resampling.entity_codes(d.frame["user_id"].to_numpy()[te]), resampling.entity_codes(
        d.frame["business_id"].to_numpy()[te])
    boot_rows = []
    for scheme in C.BOOTSTRAP_SCHEMES:
        for r in range(a.replicates):
            w = resampling.replicate_weights(uc, bc, scheme, r)
            for (cid, o, g, c), v in estimates(w).items():
                valid = bool(np.isfinite(v))
                boot_rows.append({"dataset_id": P.ds, "split_id": P.sp, "seed_ids": json.dumps(seeds),
                                  "scheme": scheme, "replicate": r, "contrast_id": cid, "graph": g, "comparator_ctx": c,
                                  "metric": "AP" if o == "AP" else "precision",
                                  "budget": "" if o == "AP" else o[len("precision"):],
                                  "estimate": v, "valid": valid, "invalid_reason": "" if valid else
                                  ("zero_total_weight" if w.sum() == 0 else "undefined_metric")})
    boot = pd.DataFrame(boot_rows)
    reporting.write(boot, P.split / "resample" / "paired_bootstrap.parquet")
    ivs = {k: resampling.interval(g) for k, g in boot.groupby(["contrast_id", "graph", "comparator_ctx", "metric",
                                                               "budget", "scheme"])}
    summ, ctx_summ = [], []
    for (cid, o, g, c), est in point.items():
        metric, budget = ("AP", "") if o == "AP" else ("precision", o[len("precision"):])
        row = {"dataset_id": a.dataset, "split_id": a.split, "contrast_id": cid, "metric": metric, "budget": budget,
               "mean_difference": est, "seed_ids": json.dumps(seeds), "status": "complete",
               "selection_scope": selections[seeds[0]]["selection_scope"],
               "run_matrix_sha256": C.file_sha256(P.plan / "run_matrix.csv"),
               "scope": "controlled_retention" if cid.startswith("CTX") else "global_queue"}
        for scheme in C.BOOTSTRAP_SCHEMES:
            iv = ivs.get((cid, g, c, metric, budget, scheme), {})
            row.update({f"{scheme}_lo": iv.get("lo", np.nan), f"{scheme}_hi": iv.get("hi", np.nan),
                        f"{scheme}_n_valid": iv.get("n_valid", 0)})
        if o != "AP":
            k = E.budget_k(budget, len(te))
            row.update(k=k, extra_TP=est * k, coarse_queue=k < C.COARSE_QUEUE_K)
        if cid.startswith("CTX"):
            ctx_summ.append({**row, "graph": g, "first": g, "comparator": c, **context_refs(P, cid, g, c, seeds)})
        else:
            lst = by[(cid, o)]
            mk = metric_key[o]
            diffs = [ranked[(s, f)].metrics(y)[mk] - ranked[(s, cc)].metrics(y)[mk] for s, f, cc in lst]
            refs = {s: {"first": comparison_refs(selections[s], f), "comparator": comparison_refs(selections[s], cc)}
                    for s, f, cc in lst}
            summ.append({**row, "first": json.dumps({s: f for s, f, _ in lst}),
                         "comparator": json.dumps({s: cc for s, _, cc in lst}), "run_policy_refs": json.dumps(refs),
                         "first_runs": json.dumps({s: r["first"]["runs"] for s, r in refs.items()}),
                         "comparator_runs": json.dumps({s: r["comparator"]["runs"] for s, r in refs.items()}),
                         "seed_sd": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else np.nan, "n_seeds": len(diffs)})
    reporting.write(pd.DataFrame(summ), P.split / "resample" / "contrast_summary.csv")
    if ctx_summ:
        reporting.write(pd.DataFrame(ctx_summ), P.split / "resample" / "context_contrasts.csv")
    if a.stability_replicates:
        _stability(P, d, seeds, a.stability_replicates)
    print(f"[resample] {len(summ)} contrast cells, {len(ctx_summ)} context cells, {len(boot)} bootstrap rows")


def context_specs(P, seeds, validated=None) -> dict:
    """CTX_FULL_NONE / CTX_PARTIAL_NONE / CTX_FULL_PARTIAL per graph/comparator/metric (L344-345).
    CP: masks averaged within seed, then seeds; endpoints evaluated once per seed (L290)."""
    def rid(m, lvl, ms, s):
        return run_id(m, "main" if lvl == "CFULL" else "controlled_retention", lvl, ms, seed=s)

    rows = registered_matrix(P)
    if sorted(seeds) != sorted(map(int, rows.seed.unique())):
        raise RuntimeError("incomplete registered optimization seed set")
    rows = rows[rows.model_id.isin(C.CONTEXT_MODELS) & (rows.pathway == "full") & (rows.representation == "RC-LOO")]
    for r in rows.itertuples():
        if validated is not None:
            if (int(r.seed), r.run_id) not in validated:
                raise RuntimeError(f"incomplete context scores: {r.run_id}")
        elif _load_scores(P, r.run_id) is None:
            raise RuntimeError(f"incomplete context scores: {r.run_id}")
    masks = sorted(int(m[1:]) for m in rows.loc[rows.retention_id == "CP", "mask_id"].unique())
    out = {}
    objs = ["AP"] + [f"precision{b}" for b in C.BUDGETS]
    for g in ("G1", "G2"):
        for c in ("B5", "B6"):
            ok, okp = seeds, seeds if masks else []

            def gap(met, lvl, s, g=g, c=c):
                if lvl == "CP":
                    return np.mean([met(s, rid(g, "CP", ms, s)) - met(s, rid(c, "CP", ms, s)) for ms in masks])
                return met(s, rid(g, lvl, None, s)) - met(s, rid(c, lvl, None, s))

            for o in objs:
                out[("CTX_FULL_NONE", g, c, o)] = lambda met, ok=ok, gap=gap: float(
                    np.mean([gap(met, "CFULL", s) - gap(met, "C0", s) for s in ok]))
                if okp:
                    out[("CTX_PARTIAL_NONE", g, c, o)] = lambda met, okp=okp, gap=gap: float(
                        np.mean([gap(met, "CP", s) - gap(met, "C0", s) for s in okp]))
                    out[("CTX_FULL_PARTIAL", g, c, o)] = lambda met, okp=okp, gap=gap: float(
                        np.mean([gap(met, "CFULL", s) - gap(met, "CP", s) for s in okp]))
                for lvl, lst in (("CFULL", ok), ("C0", ok), ("CP", okp)):
                    if lst:
                        out[(f"CTX_GAP_{lvl}", g, c, o)] = lambda met, lst=lst, lvl=lvl, gap=gap: float(
                            np.mean([gap(met, lvl, s) for s in lst]))
    return out


def _stability(P, d, seeds, n_rep):
    va = d.idx["validation"]
    uc = resampling.entity_codes(d.frame["user_id"].to_numpy()[va])
    bc = resampling.entity_codes(d.frame["business_id"].to_numpy()[va])
    freqs, replicates = [], []
    for s in seeds:
        sel = json.loads((P.seed(s) / "selection.json").read_text())
        validate_selection(P, d, sel)
        val = {m: _part_scores(P, d, rid, "validation") for m, rid in sel["run_ids"].items()}
        for scheme in C.BOOTSTRAP_SCHEMES:
            raw, fq = resampling.selection_stability(val, d.pop("validation"), uc, bc, scheme, n_rep,
                                                     reduced_pool=sel["reduced_pool"])
            key = dict(dataset_id=P.ds, split_id=P.sp, seed=s)
            freqs.append(fq.assign(**key))
            replicates.append(raw.assign(**key))
    reporting.write(pd.concat(replicates, ignore_index=True), P.split / "resample" / "selection_stability_raw.parquet")
    reporting.write(pd.concat(freqs, ignore_index=True), P.split / "resample" / "selection_stability.csv")



# --- report --------------------------------------------------------------------------------------
def cmd_report(a):
    out = Path(a.out)
    cs = [reporting.read_contrasts(p) for p in sorted(out.glob("*/S*/resample/contrast_summary.csv"))]
    cc = [reporting.read_contrasts(p) for p in sorted(out.glob("*/S*/resample/context_contrasts.csv"))]
    regs = [pd.read_csv(p) for p in sorted(out.glob("*/*/run_registry.csv"))]
    costs = None
    if regs:
        rr = pd.concat(regs, ignore_index=True)
        # Run ids repeat across datasets/splits; the latest attempt alone determines completion (L174, L508).
        latest = rr.drop_duplicates(["dataset_id", "split_id", "run_id"], keep="last")
        costs = latest[latest.status == "completed"].copy()
        if "timing_boundary" not in costs:
            costs["timing_boundary"] = "legacy command wall clock; sub-boundaries unmeasured"
        for col in ("preprocessing_s", "context_summary_s", "graph_construction_s", "train_s", "inference_s"):
            if col not in costs:
                costs[col] = np.nan  # L272: no invented historical measurement.
        reporting.write(costs, out / "report" / "compute_costs.csv")
        latest.groupby(["dataset_id", "split_id", "status"]).size().rename("n").reset_index().to_csv(
            out / "report" / "run_completeness.csv", index=False)
        rm = pd.read_csv(out / "plan" / "run_matrix.csv")
        done = set(map(tuple, latest.loc[latest.status == "completed", ["dataset_id", "split_id", "run_id"]].values))
        rm["completion_status"] = [
            "completed" if (ds, sp, run_id(m, rg, lv, None if mk == C.DETERMINISTIC_MASK_ID else int(mk[1:]), rep, pw, s)) in done
            else "not_run" for ds, sp, m, rg, lv, mk, rep, pw, s in rm[["dataset_id", "split_id", "model_id",
                "evaluation_regime", "retention_id", "mask_id", "representation", "pathway", "seed"]].values]
        rm.to_csv(out / "report" / "run_matrix_status.csv", index=False)
    if not cs:
        raise SystemExit("no contrast_summary.csv found: run resample first")
    allc = pd.concat(cs + cc, ignore_index=True)
    if "graph" in allc:
        allc["first"] = allc["first"].fillna(allc["graph"])
    reporting.write(reporting.cross_dataset_summary(allc), out / "report" / "cross_dataset_summary.csv")
    reporting.write(reporting.graph_value_assessment(allc, costs), out / "report" / "graph_value_assessment.csv")
    print(f"[report] wrote {out / 'report'}")


# --- argument parsing ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ecr", description=__doc__)
    ap.add_argument("--out", default=os.environ.get("ECR_OUT", "outputs"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("audit")
    s.add_argument("--data-root")
    s.add_argument("--samples", action="store_true", help="dry-run on data_samples/samples_raw.tsv")
    s.add_argument("--datasets", nargs="+", default=list(C.DATASET_IDS))
    sub.add_parser("plan").add_argument("--force", action="store_true")
    for name in ("prepare", "retention", "train", "select", "evaluate", "resample"):
        s = sub.add_parser(name)
        s.add_argument("--dataset", required=True, choices=C.DATASET_IDS)
        s.add_argument("--split", default=C.PRIMARY_SPLIT, choices=list(C.SPLIT_SEEDS))
        if name in ("train", "select", "evaluate"):
            s.add_argument("--seed", type=int, required=True)
        if name == "train":
            s.add_argument("--model", required=True, choices=C.MODEL_ORDER)
            s.add_argument("--level", default="CFULL", choices=list(C.RETENTION_LEVELS))
            s.add_argument("--mask-seed", type=int, choices=C.MASK_SEEDS)
            s.add_argument("--representation", default="RC-LOO", choices=G.REPRESENTATIONS)
            s.add_argument("--pathway", default="full", choices=list(G.PATHWAY_VARIANTS))
            s.add_argument("--tune", action="store_true", help="search registered settings at tuning seed 42")
            s.add_argument("--device", default="cuda")
            s.add_argument("--retry-attempt", help="explicit one-attempt approval; never overwrites existing artifacts")
            s.add_argument("--resume", action="store_true",
                           help="resume an unfinished single-setting neural epoch journal; requires --retry-attempt; "
                                "selected-checkpoint finalization recovery is unsupported")
            s.add_argument("--checkpoint-backup", type=Path,
                           help="synchronous native/epoch checkpoint backup root (not lane score-only --backup)")
        if name == "select":
            s.add_argument("--reduced-pool", action="store_true", help="label a reduced-pool sensitivity (L311)")
        if name == "resample":
            s.add_argument("--replicates", type=int, default=C.N_BOOTSTRAP)
            s.add_argument("--stability-replicates", type=int, default=C.N_SELECTION_STABILITY)
    sub.add_parser("report")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if getattr(a, "level", None) == "CP" and a.mask_seed is None:
        raise SystemExit("--level CP requires --mask-seed")
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
