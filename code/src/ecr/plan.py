"""Stage 2 registration: analysis_plan.json, explanation_plan.json, context_plan.json, run_matrix.csv
(L67-79, L177, Appendix C L528-541). Writing is refused if a different frozen plan already exists."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

import pandas as pd

from . import config as C
from .graph import GRAPH_SPEC


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config_hash() -> str:
    return _sha(Path(C.__file__))


def _decisions() -> list[dict]:
    with open(C.DECISION_LOG_PATH, newline="", encoding="utf-8") as f:
        return [{k: r[k] for k in ("decision_id", "status", "resolution_date")} for r in csv.DictReader(f)]


def analysis_plan(freeze_time: str) -> dict:
    return {
        "protocol_version": C.PROTOCOL_VERSION,
        "protocol_sha256": _sha(C.PROTOCOL_PATH),
        "config_sha256": config_hash(),
        "freeze_timestamp": freeze_time,
        "scope": {
            "datasets": list(C.DATASET_IDS),
            "analysis": "each dataset separately; no pooling of raw data, scores or bootstrap draws (L9, L306)",
            "frame": "retrospective transductive; train labels fit, validation selects, test evaluates (L83, L396)",
            "target_population": "reviews with verified source labels (proxy suspicious labels, L49)",
            "nyc_source": "canonical remapped file, real user IDs, all 359,052 rows incl. 95 added (RESOLVE_6)",
            "missing_dates": "epoch-1970 -> missing; blocks time analyses only",
            "missing_entity_ids": "excluded from supervised cohort (none observed in audit)",
            "missing_text": "empty string + text_missing indicator in R; review stays in cohort",
            "prior_exposure": ("Prior ECR paper results on these datasets (<prior-paper-pdf>"
                               ") and earlier step18B2 runs are known to the team; the Phase 1 NYC "
                               "seed-42 smoke used train/validation only. New code and splits do not create "
                               "unseen data (L11, L25). Revision v1.1 dated 2026-10-01."),
        },
        "splits": {"ratios": dict(zip(("train", "validation", "test"), C.SPLIT_RATIOS)),
                   "method": "per-class SHA256(dataset|split_id|split_seed|review_id) order; "
                             "floor(0.70n) train, floor(0.15n) validation, remainder test",
                   "split_seeds": C.SPLIT_SEEDS, "primary": C.PRIMARY_SPLIT, "additional": list(C.ADDITIONAL_SPLITS),
                   "split_seed_status": "IMPLEMENTER_REGISTERED; frozen by this plan before training",
                   "membership": "split_manifest.parquet saved per dataset/split (L81)"},
        "seeds": {"optimization": list(C.OPT_SEEDS), "additional_split_optimization": list(C.ADDITIONAL_SPLIT_SEEDS),
                  "tuning": C.TUNING_SEED, "mask_seeds": list(C.MASK_SEEDS), "bootstrap_base": C.BOOTSTRAP_SEED},
        "models": {m: {**v, "gpu": m in C.GPU_MODELS} for m, v in C.MODELS.items()},
        "aliases": {k: list(v) for k, v in C.ALIASES.items()},
        "alias_rule": "validation AP within dataset/split/seed; ties -> registered model order " + str(C.MODEL_ORDER),
        "tuning": {"max_settings_per_family": C.MAX_SETTINGS_PER_FAMILY, "tuning_seed": C.TUNING_SEED,
                   "convention": "single tuning seed 42; settings frozen before the five-seed runs (CONFIRM_1)",
                   "search_spaces": {"lightgbm(B3,B4b,B6)": C.LGBM_SETTINGS, "lightgbm_fixed": C.LGBM_FIXED,
                                     "mlp(D0,B4a,B5)": C.MLP_SETTINGS, "mlp_structure": C.MLP_STRUCTURE,
                                     "gnn(G1,G2)": C.GNN_SETTINGS, "tfidf(B1)": C.TFIDF_SETTINGS,
                                     "deberta(B2)": C.DEBERTA_SETTINGS}},
        "training": C.TRAINING, "encoder": C.ENCODER, "graph_tensor_spec": GRAPH_SPEC,
        "budgets": {"grid": list(C.BUDGETS), "headline": list(C.HEADLINE_BUDGETS),
                    "fixed_policy": list(C.FIXED_POLICY_BUDGETS), "k_rule": "k = ceil(budget * n_eval), exact rational",
                    "coarse_queue_k_below": C.COARSE_QUEUE_K, "precision_references": list(C.PRECISION_REFERENCES)},
        "fusion": {"alpha_grid": list(C.ALPHA_GRID), "alpha_meaning": "weight on S_T (B2); 1-alpha on S_G or S_N",
                   "transform": "validation ECDF midrank (raw-score fusion = sensitivity)",
                   "endpoints": "alpha 0/1 return raw component scores and queue ordering",
                   "F_G_active_grid": list(C.ALPHA_GRID_ACTIVE)},
        "headline_comparisons": list(C.HEADLINE_CONTRASTS),
        "contrasts": {k: {"first": v[0], "comparator": v[1]} for k, v in C.CONTRASTS.items()},
        "graph_extra_comparators": "each graph also vs N and vs objective-specific best nongraph standalone (L254)",
        "policies": {"order": list(C.POLICY_ORDER), "standalone_pool": list(C.STANDALONE_POOL),
                     "nongraph_standalone_pool": list(C.NONGRAPH_STANDALONE_POOL),
                     "graph_policy_pool": list(C.GRAPH_POLICY_POOL), "nongraph_policy_pool": list(C.NONGRAPH_POLICY_POOL)},
        "tie_rules": {
            "queue": f"descending score, then SHA256(dataset_id{C.HASH_DELIMITER}review_id) hex ascending "
                     f"({C.HASH_ENCODING}), then review_id; never Python hash() (L222)",
            "ap_auc": "standard threshold treatment of tied scores (noninterpolated AP)",
            "alias": "validation AP, then registered model order",
            "alpha": "objective, then validation AP, then proximity to a standalone endpoint, then ascending alpha",
            "policy": "objective, then validation AP, then registered candidate order (F_G_active takes F_G slot)",
            "checkpoint": "max validation AP; ties keep earliest epoch",
            "tuning": "max validation AP; ties keep earliest registered setting",
        },
        "resampling": {"schemes": list(C.BOOTSTRAP_SCHEMES), "replicates": C.N_BOOTSTRAP,
                       "selection_stability_replicates": C.N_SELECTION_STABILITY,
                       "rule": "paired differences on shared replicate weights; seed-average (masks first for CP); "
                               "NA replicates kept and counted; percentile 95% pointwise intervals"},
        "context_groups": {"author": C.AUTHOR_GROUPS, "business": C.BUSINESS_GROUPS,
                           "min_reviews": C.GROUP_MIN_REVIEWS, "min_per_class": C.GROUP_MIN_PER_CLASS,
                           "notes": "chi_hotel author group A0 carries small-group flag (CONFIRM_2)"},
        "resources": {"primary_gpu_host": "gpu-host-1 H100 NVL (45 GB VRAM gate)", "secondary": "gpu-host-2 (dynamic gate)",
                      "data_host": "data-host (read-only raw)", "vram_gate_mib": C.VRAM_GATE_MIB},
        "decision_log": _decisions(),
        "exploratory_changes": [],
    }


def explanation_plan(freeze_time: str) -> dict:
    support = ("cells with k < 50 flagged coarse_queue; natural groups with < 100 evaluation reviews or < 20 per "
               "class flagged support_limited; undefined metrics reported as NA with reason; cells are never "
               "merged or dropped after seeing performance (L239, L298, L303)")
    budgets_ap = ["AP"] + [f"precision@{b}" for b in C.BUDGETS]
    return {"protocol_version": C.PROTOCOL_VERSION, "freeze_timestamp": freeze_time, "explanations": [
        {"explanation_id": "E1", "name": "Access to additional information",
         "contrast_ids": ["INFO_RA", "INFO_P", "INFO_P_TREE"],
         "condition": "full observed context, primary split, all five seeds; matched MLP structure/search/criterion",
         "metrics": budgets_ap,
         "expected_pattern": "positive stepwise gains D0 -> B4a -> B5 (and B4b -> B6 supplementary)",
         "weakening_pattern": "little improvement, reversed effect, or intervals spanning zero",
         "support_rule": support},
        {"explanation_id": "E2", "name": "Processing beyond static summaries",
         "contrast_ids": ["GRAPH_G1_B5", "GRAPH_G2_B5", "GRAPH_G1_B6", "GRAPH_G2_B6", "ARCH",
                          "CTX_FULL_NONE", "CTX_PARTIAL_NONE", "CTX_FULL_PARTIAL", "NATGROUP_A5P_MINUS_A0"],
         "condition": ("full context for GRAPH_*; Stage 12A levels C0/CP(0.25, masks 260101-3)/CFULL for CTX_* "
                       "(primary controlled prediction); author natural groups A5p vs A0 (secondary, observational)"),
         "metrics": budgets_ap,
         "expected_pattern": ("G1/G2 retain an advantage over both B5 and B6; CTX_FULL_NONE = Gap(CFULL) - Gap(C0) "
                              "> 0 for each graph/comparator pair at every budget and AP; no monotone ordering "
                              "imposed on CP; natural-group gap larger for A5p than A0"),
         "weakening_pattern": ("opposite-sign contrast weakens; interval spanning both directions leaves unresolved; "
                               "a larger gap with a negative absolute gap at CFULL is not a useful graph advantage"),
         "support_rule": support},
        {"explanation_id": "E3", "name": "Complementary ranking errors",
         "contrast_ids": ["FUSION_STANDALONE", "FUSION_CONTROL", "POLICY_SWITCH", "GRAPH_POLICY_PREMIUM"],
         "condition": "full-context fusion with validation-frozen components and alpha; same selection opportunities",
         "metrics": budgets_ap,
         "expected_pattern": ("fusion brings in more positives than it removes (entering_pos > leaving_pos) and "
                              "improves on the validation-selected standalone; F_G vs F_N reported without "
                              "attributing a share to relational information"),
         "weakening_pattern": ("entering positives <= leaving positives, negative or zero-spanning intervals; low "
                               "score correlation or large weights alone are not evidence"),
         "support_rule": support},
    ], "references": {"precision_difference": list(C.PRECISION_REFERENCES),
                      "note": "0.02 = two extra source-labeled positives per 100 inspected; not adoption cutoffs"},
       "unsupported_cell_handling": support,
       "evidence_classes": ["supporting pattern", "opposing pattern", "uncertain", "support limited"]}


def context_plan(freeze_time: str) -> dict:
    return {"protocol_version": C.PROTOCOL_VERSION, "confirmation_date": "2026-10-02 (CONFIRM_4)",
            "freeze_timestamp": freeze_time, "levels": C.RETENTION_LEVELS, "mask_seeds": list(C.MASK_SEEDS),
            "incidence_unit": "one review-author or review-business association; forward+reverse edges together",
            "hash_encoding": f"sha256 UTF-8 of dataset|split|mask_seed|pathway|review_id|entity_id; top 53 bits/2^53;"
                             f" retained iff value < p; pathways {list(C.PATHWAYS)}",
            "feature_gating": "A and P recomputed from retained incidences, gated by the focal review's own incidence",
            "frozen_fitting_rule": "full-context hyperparameters and tensor spec frozen; weights and condition "
                                   "preprocessing refit; checkpoint by that level's validation AP; T fixed",
            "model_subset": list(C.CONTEXT_MODELS), "contrasts": list(C.CONTEXT_CONTRASTS),
            "endpoint_reuse": "CFULL reuses main RC-LOO runs on exact dependency hashes; C0/CFULL mask_id=deterministic",
            "support_checks": ["cohort/label-mask equality across levels", "CFULL equals main inputs",
                               "C0 zero incidences, zero access, neutral P", "CP label-blind, reproducible, paired",
                               "hidden-context perturbation leaves focal inputs unchanged"]}


def run_matrix() -> pd.DataFrame:
    """Every registered fit (L177). Status is not_run until a run registry entry exists."""
    rows = []

    def add(stage, ds, split, seed, model, regime="main", level="CFULL", mask_seed=None, rep="RC-LOO",
            pathway="full"):
        mask = f"m{mask_seed}" if mask_seed else C.DETERMINISTIC_MASK_ID
        key = "|".join(map(str, (ds, split, seed, model, regime, level, mask, rep, pathway)))
        deps = [] if model in ("B0", "B1", "B2", "B3") else [f"{ds}|{split}|{seed}|B2|T_cache"]
        rows.append({"run_key": key, "stage": stage, "dataset_id": ds, "split_id": split, "seed": seed,
                     "model_id": model, "evaluation_regime": regime, "retention_id": level, "mask_id": mask,
                     "mask_seed": mask_seed, "representation": rep, "pathway": pathway, "required": True,
                     "dependency_keys": ";".join(deps), "gpu": model in C.GPU_MODELS,
                     "estimated_resources": "NA (measure in smoke)", "completion_status": "not_run"})

    for ds in C.DATASET_IDS:
        P = C.PRIMARY_SPLIT
        for s in C.OPT_SEEDS:
            for m in C.MODEL_ORDER:
                add("main", ds, P, s, m)
            for g in ("G1", "G2"):
                for rep in ("SH-Full", "RC-Full"):
                    add("stage7_representation", ds, P, s, g, rep=rep)
                for pw in ("author_only", "business_only"):
                    add("stage8_pathway", ds, P, s, g, pathway=pw)
            for m in C.CONTEXT_MODELS:
                add("stage12A", ds, P, s, m, "controlled_retention", "C0")
                for ms in C.MASK_SEEDS:
                    add("stage12A", ds, P, s, m, "controlled_retention", "CP", ms)
        for sp in C.ADDITIONAL_SPLITS:
            for s in C.ADDITIONAL_SPLIT_SEEDS:
                for m in ("D0", "B4a", "B4b", "B5", "B6", "B2", "G1", "G2"):
                    add("additional_split", ds, sp, s, m)
                for m in C.CONTEXT_MODELS:
                    add("stage12A_additional", ds, sp, s, m, "controlled_retention", "C0")
    return pd.DataFrame(rows)


def write_plans(out_dir: Path, force: bool = False) -> dict[str, Path]:
    """Write the frozen plans. An existing plan with different content is never silently overwritten."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    docs = {"analysis_plan.json": analysis_plan(stamp), "explanation_plan.json": explanation_plan(stamp),
            "context_plan.json": context_plan(stamp)}
    paths = {}
    for name, doc in docs.items():
        p = out_dir / name
        if p.exists() and not force:
            old = json.loads(p.read_text())
            if _strip(old) != _strip(json.loads(json.dumps(doc, default=str))):
                raise RuntimeError(f"{p} is frozen with different content; record an exploratory change and use --force")
            paths[name] = p
            continue
        p.write_text(json.dumps(doc, indent=1, default=str))
        paths[name] = p
    rm = out_dir / "run_matrix.csv"
    expected = run_matrix()
    if rm.exists() and not force:
        try:
            pd.testing.assert_frame_equal(pd.read_csv(rm).fillna(""), expected.fillna(""),
                                          check_dtype=False, check_exact=True)
        except (AssertionError, ValueError) as e:
            raise RuntimeError(f"{rm}: run_matrix is frozen with different content; use a separate version path") from e
    else:
        expected.to_csv(rm, index=False)
    paths["run_matrix.csv"] = rm
    return paths


def _strip(doc: dict) -> dict:
    return {k: v for k, v in doc.items() if k not in ("freeze_timestamp", "confirmation_date")}
