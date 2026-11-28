"""Graph tensor specification and arrays (L112, L165, L184-198, L336, L341, L444; decision RESOLVE_2).

Torch-free: produces numpy arrays; to_hetero_data() converts lazily when torch_geometric exists.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import features as F
from .retention import edges_from_incidences

REPRESENTATIONS = ("RC-LOO", "RC-Full", "SH-Full")  # Stage 7; RC-LOO is the main model (L111, L192)
PATHWAY_VARIANTS = {"full": ("author", "business"), "author_only": ("author",), "business_only": ("business",)}

GRAPH_SPEC = {
    "node_types": {
        "review": "T (frozen B2, dim 768) | R (train-fitted impute+scale) | A review channels "
                  "(RC-LOO: leave-one-out; RC-Full: target included; SH-Full: neutral zeros)",
        "user": "A author-stat channels (7): SH-Full = entity aggregates over retained incidences; "
                "RC-*: neutral zeros. No entity-ID embeddings, no original degrees (L86, L336)",
        "business": "A business-stat channels (7): same rule as user",
    },
    "edge_types": [["user", "writes", "review"], ["review", "written_by", "user"],
                   ["business", "has", "review"], ["review", "about", "business"]],
    "edge_rule": "both directions of an incidence retained or removed together (L106, L332)",
    "self_loops": "none; explicit per-node-type root/self linear update in every layer",
    "input_projection": "per-node-type Linear(d_type, hidden) (dims differ by type); used by G1 and G2",
    "layers": 2,
    "update": "h' = ReLU(W_root[type] h + MSG(h)) with dropout; MSG = conv output, exactly 0 for a node "
              "with no incoming edges (no dummy neighbors); identical at C0/CP/CFULL (L341)",
    "G1_conv": "GraphSAGE mean aggregation on the homogeneous graph, relation types ignored, root_weight=False",
    "G2_conv": "HGTConv over declared node/edge types, heads=4",
    "readout": "Linear(hidden, 1) on review nodes; loss on labeled train reviews only",
    "capacity_matching": "G1 hidden width = integer width whose trainable parameter count is closest to "
                         "G2's at the registered hidden size (structural rule, never padding, L165)",
    "C0_behavior": "zero edges -> review score from root path on own T/R and neutral A; message "
                   "parameters receive no gradient (reported, L341)",
}


def entity_channels(frame: pd.DataFrame, codes: F.Codes, retained: dict, representation: str,
                    full_A_proc=None) -> dict:
    """Entity-node input arrays; neutral zeros except under SH-Full (L196, L336)."""
    out = {}
    for kind, ntype in (("author", "user"), ("business", "business")):
        cd, ne = codes.of(kind)
        if representation == "SH-Full":
            if full_A_proc is None:
                raise ValueError("SH-Full requires train-review fitted full A channels")
            # Move the SAME fitted RC-Full values; never fit a second scaler on entity rows.
            j = 0 if kind == "author" else len(F.A_STATS)
            ok = retained[kind] & (cd >= 0)
            x = np.zeros((ne, len(F.A_STATS)), np.float32)
            x[cd[ok]] = full_A_proc[ok, j:j + len(F.A_STATS)]
        else:
            x = np.zeros((ne, len(F.A_STATS)), np.float32)
        out[ntype] = x
    return out


def review_A(frame, codes, retained, representation) -> pd.DataFrame:
    """Raw review-attached A for a representation; SH-Full keeps the columns but they are neutralized
    after preprocessing (see neutralize_review_A)."""
    return F.build_A(frame, retained, target_included=(representation in ("RC-Full", "SH-Full")), codes=codes)


def neutralize_review_A(A_proc: np.ndarray, representation: str) -> np.ndarray:
    return np.zeros_like(A_proc) if representation == "SH-Full" else A_proc


def build_graph_arrays(frame, codes, x_review: np.ndarray, retained: dict, representation: str = "RC-LOO",
                       pathway: str = "full", full_A_proc=None) -> dict:
    """Assemble node inputs and paired edges. Edges use only retained incidences of the active pathways;
    A/P inputs are not changed by pathway ablation (L202)."""
    edge_ret = {k: (retained[k] if k in PATHWAY_VARIANTS[pathway] else np.zeros_like(retained[k]))
                for k in ("author", "business")}
    ents = entity_channels(frame, codes, retained, representation, full_A_proc)
    return {"x": {"review": np.asarray(x_review, np.float32), **ents},
            "edges": {rel: e.astype(np.int64) for rel, e in edges_from_incidences(edge_ret, codes).items()},
            "representation": representation, "pathway": pathway}


def representation_checks(frame: pd.DataFrame, codes: F.Codes, retained: dict | None = None,
                          *, sh=None, rc=None) -> dict:
    """representation_checks.json (L196, Appendix B L478-479)."""
    n = len(frame)
    retained = retained or {k: np.ones(n, bool) for k in ("author", "business")}
    loo = F.build_A(frame, retained, target_included=False, codes=codes)
    full = F.build_A(frame, retained, target_included=True, codes=codes)
    res = {}
    rating = frame["rating"].to_numpy(float)
    obs = ~np.isnan(rating)
    for kind in ("author", "business"):
        cd, ne = codes.of(kind)
        ent = F.entity_level_moments(cd, ne, rating, retained[kind])
        ok = retained[kind] & (cd >= 0)
        copied = ent.iloc[cd[ok]].reset_index(drop=True)
        raw_rc = full.loc[ok, [f"{kind}_{s}" for s in ("count", "n_rated", "mean", "sd")]].reset_index(drop=True)
        res[f"{kind}_SH_equals_RCFull"] = bool(all(
            np.allclose(copied[s], raw_rc[f"{kind}_{s}"], equal_nan=True) for s in ("count", "n_rated", "mean", "sd")))
        res[f"{kind}_RCFull_minus_RCLOO_is_target_only"] = bool(
            np.array_equal(full[f"{kind}_count"][ok] - loo[f"{kind}_count"][ok], np.ones(ok.sum()))
            and np.array_equal(full[f"{kind}_n_rated"][ok] - loo[f"{kind}_n_rated"][ok], obs[ok].astype(float)))
    if (sh is None) != (rc is None):
        raise ValueError("both SH-Full and RC-Full model inputs are required")
    if sh is not None:
        for j, (kind, node) in enumerate((("author", "user"), ("business", "business"))):
            cd, _ = codes.of(kind)
            ok = retained[kind] & (cd >= 0)
            start = rc["x"]["review"].shape[1] - 2 * len(F.A_STATS) + j * len(F.A_STATS)
            res[f"{kind}_fitted_tensor_equal"] = bool(np.array_equal(
                sh["x"][node][cd[ok]], rc["x"]["review"][ok, start:start + len(F.A_STATS)]))
        res["neutral_channels"] = bool(not sh["x"]["review"][:, -14:].any()
                                       and not rc["x"]["user"].any() and not rc["x"]["business"].any())
        res["other_review_channels_equal"] = bool(np.array_equal(
            sh["x"]["review"][:, :-14], rc["x"]["review"][:, :-14]))
        res["topology_identical_across_representations"] = bool(sh["edges"].keys() == rc["edges"].keys()
            and all(np.array_equal(sh["edges"][r], rc["edges"][r]) for r in sh["edges"]))
    return res


def to_hetero_data(arrays: dict, y=None, masks: dict | None = None):
    """Convert to torch_geometric HeteroData (GPU host only)."""
    import torch
    from torch_geometric.data import HeteroData
    d = HeteroData()
    for t, x in arrays["x"].items():
        d[t].x = torch.from_numpy(x)
    for rel, e in arrays["edges"].items():
        d[tuple(rel)].edge_index = torch.from_numpy(e)
    if y is not None:
        d["review"].y = torch.from_numpy(np.asarray(y, np.float32))
    for k, m in (masks or {}).items():
        d["review"][f"{k}_mask"] = torch.from_numpy(np.asarray(m, bool))
    return d
