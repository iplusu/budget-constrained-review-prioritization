"""Registered constants for ECR protocol v1.3 (gradient-clip fix, 2026-10-23).

Every value here is either LOCKED by the protocol, CONFIRMED in
phase1/decision_log.csv (signed 2026-10-02), or explicitly marked
IMPLEMENTER_REGISTERED (an ordinary coding choice the protocol leaves open,
frozen by analysis_plan.json before any training). "L<n>" = line n of
protocol/protocol_v1_1.txt.
"""
from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path

PROTOCOL_VERSION = "v1.3"
REPO_ROOT = Path(__file__).resolve().parents[2]
PRIOR_V13_TREE = os.environ.get("ECR_PRIOR_V13_TREE", "<prior-v1.3-tree>")  # HGT_FIX_20261030: immutable prior tree for mixed-root provenance exception
PROTOCOL_PATH = REPO_ROOT / "protocol" / "protocol_v1_1.txt"
DECISION_LOG_PATH = REPO_ROOT / "phase1" / "decision_log.csv"

# --- datasets (L30: dataset IDs; L9: analysed separately) -------------------
DATASET_IDS = ("yelpnyc", "yelpchi_restaurant", "yelpchi_hotel")
# Raw data lives on the data-host host; ECR_DATA_ROOT points at it. Paths relative to it.
DATA_ROOT = Path(os.environ.get("ECR_DATA_ROOT", "/data/ecr_raw"))
SOURCES = {
    # NYC uses the canonical remapped file (decision RESOLVE_6, audit §4): real
    # user IDs in column real_user; all 359,052 rows incl. the 95 added rows kept.
    "yelpnyc": {"path": "outputs/m1_6_nyc_remap/yelpnyc_canonical.csv.gz",
                "sha256": "06f20abe1601c76f119f8a95f1002af1cbfa06e45d6feb9b1dde758cc6921e6f",
                "rows": 359052, "user_col": "real_user"},
    "yelpchi_restaurant": {"path": "raw/yelpchi_restaurant_reviews.csv",
                           "sha256": "02d9ca693d31c6a3475b0523003207d1733c728f67a192f747596758ff80f61e",
                           "rows": 788469, "user_col": "user_id"},
    "yelpchi_hotel": {"path": "raw/yelpchi_hotel_reviews.csv",
                      "sha256": "14b752f758fbbfd47f3a3fa6e4dcfddfd3d2b8c8ff7e163a3891eeb250928600",
                      "rows": 688328, "user_col": "user_id"},
}
RAW_COLUMNS = ("review_id", "user_id", "product_id", "rating", "timestamp", "text", "label")

# --- labels (L33, L36-47; decision RESOLVE_1: 1=suspicious, 0=normal) -------
LABEL_MAPPING = {1: "positive", 0: "negative"}  # anything else -> unlabeled (L46, L48)
LABEL_MAPPING_EVIDENCE = ("decision_log RESOLVE_1_source_schema_label_mapping (CONFIRMED_SIGNED "
                          "2026-10-02): values only {0,1}; 1=suspicious per prior ECR paper")
# epoch-1970 dates are treated as missing date (CLAUDE.md; L86 missing dates block time analyses only)
MISSING_DATE_SENTINEL_YEAR = 1970

# --- hashing (L222: explicit encoding & delimiter; never Python hash()) -----
HASH_ENCODING = "utf-8"
HASH_DELIMITER = "|"

# --- splits (L81: 70/15/15 stratified, primary + two additional) ------------
SPLIT_RATIOS = (0.70, 0.15, 0.15)
# IMPLEMENTER_REGISTERED split-generation seeds (L81: separate from optimization seeds).
SPLIT_SEEDS = {"S0": 20261001, "S1": 20261002, "S2": 20261003}
PRIMARY_SPLIT = "S0"
ADDITIONAL_SPLITS = ("S1", "S2")

# --- seeds (L87 LOCKED; L310 additional splits; decision CONFIRM_1 tuning) --
OPT_SEEDS = (42, 43, 44, 45, 46)
ADDITIONAL_SPLIT_SEEDS = (42, 43, 44)
TUNING_SEED = 42
MAX_SETTINGS_PER_FAMILY = 12  # L170, CONFIRM_1

# --- budgets (L221 LOCKED; CONFIRM_3 headline & fixed-policy range) ---------
BUDGETS = ("0.001", "0.005", "0.01", "0.02", "0.05", "0.10", "0.20")  # strings -> exact Fraction
HEADLINE_BUDGETS = ("0.001", "0.005", "0.01", "0.02")
FIXED_POLICY_BUDGETS = ("0.005", "0.01", "0.02", "0.05")  # L244
COARSE_QUEUE_K = 50  # L239
PRECISION_REFERENCES = (0.01, 0.02, 0.05)  # L78; 0.02 primary research reference

# --- fusion (L209 LOCKED: 21 values 0..1 step 0.05) ------------------------
ALPHA_GRID = tuple(i / 20 for i in range(21))  # alpha = weight on S_T (B2); 0 -> other component
ALPHA_GRID_ACTIVE = ALPHA_GRID[:-1]  # L243: F_G_active uses 0..0.95

# --- model registry (L114-162) ---------------------------------------------
MODEL_ORDER = ("B0", "B1", "B2", "B3", "B4a", "B4b", "B5", "B6", "G1", "G2", "D0")  # L166 tie order
MODELS = {
    "B0": {"name": "Random ranking reference", "inputs": [], "family": "random", "learner": "none"},
    "B1": {"name": "Word+char TF-IDF logistic", "inputs": ["raw_text"], "family": "tfidf_logistic", "learner": "sklearn"},
    "B2": {"name": "Fine-tuned DeBERTa", "inputs": ["raw_text"], "family": "deberta", "learner": "torch"},
    "B3": {"name": "LightGBM metadata", "inputs": ["R", "A"], "family": "lightgbm", "learner": "lightgbm"},
    "B4a": {"name": "MLP", "inputs": ["T", "R", "A"], "family": "mlp", "learner": "torch"},
    "B4b": {"name": "LightGBM", "inputs": ["T", "R", "A"], "family": "lightgbm", "learner": "lightgbm"},
    "B5": {"name": "MLP + static neighbor summaries", "inputs": ["T", "R", "A", "P"], "family": "mlp", "learner": "torch"},
    "B6": {"name": "LightGBM + static neighbor summaries", "inputs": ["T", "R", "A", "P"], "family": "lightgbm", "learner": "lightgbm"},
    "G1": {"name": "Flat GraphSAGE", "inputs": ["T", "R", "A", "E"], "family": "graphsage", "learner": "torch_geometric"},
    "G2": {"name": "HGT", "inputs": ["T", "R", "A", "E"], "family": "hgt", "learner": "torch_geometric"},
    "D0": {"name": "Text embedding MLP diagnostic", "inputs": ["T"], "family": "mlp", "learner": "torch"},
}
GPU_MODELS = ("B2", "B4a", "B5", "G1", "G2", "D0")
T_DEPENDENT = ("B4a", "B4b", "B5", "B6", "G1", "G2", "D0")  # L107 reuse exact T cache
ALIASES = {"B4": ("B4a", "B4b"), "N": ("B4", "B5", "B6"), "G": ("G1", "G2")}  # L166
CONTEXT_MODELS = ("B5", "B6", "G1", "G2")  # L339 Stage 12A families

# --- policies (L241-245) ---------------------------------------------------
POLICY_ORDER = ("B1", "B2", "B3", "B4", "B5", "B6", "G1", "G2", "F_G", "F_N")  # L245 stable order
STANDALONE_POOL = ("B1", "B2", "B3", "B4", "B5", "B6", "G1", "G2")  # L242
NONGRAPH_STANDALONE_POOL = ("B1", "B2", "B3", "B4", "B5", "B6")
GRAPH_POLICY_POOL = ("G1", "G2", "F_G_active")  # F_G_active takes F_G's tie position (L243)
NONGRAPH_POLICY_POOL = ("B1", "B2", "B3", "B4", "B5", "B6", "F_N")

# --- contrasts (L246-269, L344) -------------------------------------------
CONTRASTS = {
    "INFO_RA": ("B4a", "D0"),
    "INFO_P": ("B5", "B4a"),
    "GRAPH_G1_B5": ("G1", "B5"),
    "GRAPH_G2_B5": ("G2", "B5"),
    "ARCH": ("G2", "G1"),
    "FUSION_STANDALONE": ("F_G", "best_standalone"),
    "FUSION_CONTROL": ("F_G", "F_N"),
    "POLICY_SWITCH": ("budget_specific_policy", "fixed_policy"),
    "INFO_P_TREE": ("B6", "B4b"),
    "GRAPH_G1_B6": ("G1", "B6"),
    "GRAPH_G2_B6": ("G2", "B6"),
    "GRAPH_POLICY_PREMIUM": ("graph_policy", "nongraph_policy"),
}
HEADLINE_CONTRASTS = ("INFO_RA", "INFO_P", "GRAPH_G1_B5", "GRAPH_G2_B5", "ARCH",
                      "FUSION_STANDALONE", "FUSION_CONTROL")  # the 7 original headline comparisons (L249-260)
CONTEXT_CONTRASTS = ("CTX_FULL_NONE", "CTX_PARTIAL_NONE", "CTX_FULL_PARTIAL")  # L344

# --- natural context groups (L297; CONFIRM_2) ------------------------------
AUTHOR_GROUPS = (("A0", 0, 0), ("A1_4", 1, 4), ("A5p", 5, None))
BUSINESS_GROUPS = (("Bz0", 0, 0), ("B1_19", 1, 19), ("B20p", 20, None))
GROUP_MIN_REVIEWS = 100  # L298, CONFIRM_3
GROUP_MIN_PER_CLASS = 20

# --- Stage 12A retention (L320-333; CONFIRM_4) -----------------------------
RETENTION_LEVELS = {"C0": 0.0, "CP": 0.25, "CFULL": 1.0}
MASK_SEEDS = (260101, 260102, 260103)
DETERMINISTIC_MASK_ID = "deterministic"  # L508: full/zero endpoints are not duplicated across masks
PATHWAYS = ("author_review", "review_business")  # incidence pathway types in the hash (L332)

# --- resampling (L289, L293) -----------------------------------------------
N_BOOTSTRAP = 2000
N_SELECTION_STABILITY = 200
BOOTSTRAP_SCHEMES = ("user", "business", "crossed")
BOOTSTRAP_SEED = 20261004  # IMPLEMENTER_REGISTERED base seed for replicate weights

# --- text encoder & training (RESOLVE_3, RESOLVE_4; L107, L172-173) --------
ENCODER = {"model_id": "microsoft/deberta-v3-base", "tokenizer": "DebertaV2Tokenizer (slow)",
           "revision": "main", "max_length": 256, "truncation": "longest_first/right",
           "pooling": "attention-masked mean of last_hidden_state", "dim": 768}
TRAINING = {"optimizer": "AdamW", "batch_size": 16, "precision": "fp16 autocast on GPU",
            "checkpoint_rule": "max validation AP; ties -> earliest epoch",
            "class_weight": "w_pos = n_neg_train / n_pos_train, w_neg = 1 (verified train labels only)",
            "deberta": {"lr": 2e-5, "weight_decay": 0.01, "epochs": 3, "warmup_frac": 0.06,
                        "schedule": "linear warmup + linear decay", "grad_clip": 1.0},
            "mlp": {"max_epochs": 50, "patience": 5, "schedule": "constant"},
            "gnn": {"max_epochs": 100, "patience": 10, "layers": 2, "schedule": "constant",
                    "training": "full-batch on review nodes"}}

# Registered search spaces (L170: <=12 settings/family; CONFIRM_1: 6-8 key params, seed 42).
LGBM_SETTINGS = [
    {"num_leaves": nl, "learning_rate": lr, "min_child_samples": mcs, "feature_fraction": ff,
     "bagging_fraction": 0.8, "lambda_l2": l2}
    for nl, lr, mcs, ff, l2 in [
        (31, 0.05, 20, 0.8, 0.0), (31, 0.05, 50, 0.6, 1.0), (63, 0.05, 20, 0.8, 1.0),
        (63, 0.03, 50, 0.6, 0.0), (127, 0.03, 20, 0.6, 1.0), (127, 0.05, 100, 0.8, 5.0),
        (15, 0.1, 20, 0.8, 0.0), (15, 0.05, 50, 1.0, 1.0), (255, 0.03, 100, 0.6, 5.0),
        (63, 0.1, 100, 1.0, 5.0), (31, 0.03, 100, 1.0, 0.0), (127, 0.1, 50, 0.8, 1.0)]]
LGBM_FIXED = {"n_estimators": 2000, "early_stopping_rounds": 100, "bagging_freq": 1,
              "metric": "average_precision"}
MLP_SETTINGS = [  # same hidden structure for D0/B4a/B5 (L163)
    {"hidden": h, "dropout": d, "lr": lr, "weight_decay": wd}
    for h, d, lr, wd in [
        (256, 0.2, 1e-3, 1e-4), (256, 0.4, 1e-3, 1e-4), (256, 0.2, 3e-4, 1e-4), (256, 0.2, 1e-3, 1e-2),
        (512, 0.2, 1e-3, 1e-4), (512, 0.4, 3e-4, 1e-4), (512, 0.2, 3e-4, 1e-2), (512, 0.4, 1e-3, 1e-2),
        (128, 0.2, 1e-3, 1e-4), (128, 0.4, 3e-4, 1e-4), (128, 0.2, 3e-4, 1e-2), (1024, 0.4, 3e-4, 1e-4)]]
MLP_STRUCTURE = "Linear(d,h)-ReLU-Dropout-Linear(h,h)-ReLU-Dropout-Linear(h,1)"
GNN_SETTINGS = [  # same space for G1/G2; G1 width matched to G2 params (L165)
    {"hidden": h, "dropout": d, "lr": lr, "weight_decay": wd}
    for h, d, lr, wd in [
        (128, 0.2, 1e-3, 1e-4), (128, 0.4, 1e-3, 1e-4), (128, 0.2, 3e-4, 1e-4), (128, 0.2, 1e-3, 1e-2),
        (256, 0.2, 1e-3, 1e-4), (256, 0.4, 3e-4, 1e-4), (256, 0.2, 3e-4, 1e-2), (256, 0.4, 1e-3, 1e-2),
        (64, 0.2, 1e-3, 1e-4), (64, 0.4, 3e-4, 1e-4), (64, 0.2, 3e-4, 1e-2), (192, 0.3, 5e-4, 1e-3)]]
HGT_HEADS = 4
TFIDF_SETTINGS = [{"C": c, "max_features": mf} for c in (0.1, 0.3, 1.0, 3.0) for mf in (200_000, 500_000, 1_000_000)]
DEBERTA_SETTINGS = [{"lr": 2e-5, "epochs": 3}]  # proven smoke recipe; single registered setting

VRAM_GATE_MIB = 35 * 1024  # audit §6 v1.3 revision: 45GB->35GB (user-set, per-process cap 32GiB since v1.2; 3GB margin — thinner than the 8GB default, watch for OOM). Was 45*1024.


def stable_hash_hex(*parts) -> str:
    """SHA256 over parts joined by HASH_DELIMITER, UTF-8 encoded (L222)."""
    return hashlib.sha256(HASH_DELIMITER.join(map(str, parts)).encode(HASH_ENCODING)).hexdigest()


def hash_unit(*parts) -> float:
    """SHA256-derived value in [0,1): top 53 bits / 2**53 (exactly representable, never 1.0) (L332)."""
    d = hashlib.sha256(HASH_DELIMITER.join(map(str, parts)).encode(HASH_ENCODING)).digest()
    return (int.from_bytes(d[:8], "big") >> 11) / float(1 << 53)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:  # read-only (CLAUDE.md constraint 4)
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Appendix A L387: full training must fail while required CONFIRM_DEFAULT/RESOLVE items are open.
RESOLVED_STATUSES = {"CONFIRMED_SIGNED", "RESOLVED_EXECUTED", "LOCKED"}
NON_BLOCKING_STATUSES = {"DEFERRABLE"}  # RESOLVE_5 computing plan: signed as deferrable to the smoke


def validate_decisions(path=DECISION_LOG_PATH) -> list[dict]:
    """Return the decision rows; raise if any required item is unresolved."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    open_items = [r["decision_id"] for r in rows
                  if r["status"] not in RESOLVED_STATUSES | NON_BLOCKING_STATUSES]
    if open_items:
        raise RuntimeError(f"unresolved decision_log items block training: {open_items}")
    return rows
