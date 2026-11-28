"""Validation-only selection: aliases (L166), fusion (L208-213), policies (L240-245).

Everything here consumes validation rows only and emits frozen records; the test evaluator
applies records without optimization (L463).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import config as C
from . import evaluation as E

AP = "AP"
MEAN_LIFT = "mean_lift"
FUSION_COMPONENTS = {"F_G": "G", "F_N": "N", "F_G_active": "G"}


def _num(x) -> float:
    return -math.inf if x is None or (isinstance(x, float) and math.isnan(x)) else x


# --- aliases (L166) -------------------------------------------------------------
def resolve_aliases(val_ap: dict[str, float]) -> dict[str, str]:
    """B4 = best of B4a/B4b, N = best of B4/B5/B6, G = best of G1/G2 by validation AP; ties by
    registered model order. Returns alias -> underlying model ID (only for available candidates)."""
    def best(cands, ap):
        c = [m for m in cands if m in ap]
        return min(c, key=lambda m: (-_num(ap[m]), cands.index(m))) if c else None

    out = {"B4": best(C.ALIASES["B4"], val_ap), "G": best(C.ALIASES["G"], val_ap)}
    n_ap = {m: val_ap[m] for m in ("B5", "B6") if m in val_ap}
    if out["B4"]:
        n_ap["B4"] = val_ap[out["B4"]]
    n = best(C.ALIASES["N"], n_ap)
    out["N"] = out["B4"] if n == "B4" else n
    return {k: v for k, v in out.items() if v}


# --- ECDF midrank transform (L211) -------------------------------------------------
@dataclass(frozen=True)
class ECDF:
    """Frozen (weighted) validation distribution: F(s) = (W[<s] + 0.5 W[=s]) / W."""
    sorted_scores: np.ndarray
    cum_weights: np.ndarray

    @classmethod
    def fit(cls, val_scores, weights=None) -> "ECDF":
        s = np.asarray(val_scores, np.float64)
        w = np.ones(len(s)) if weights is None else np.asarray(weights, np.float64)
        o = np.argsort(s, kind="mergesort")
        return cls(s[o], np.r_[0.0, np.cumsum(w[o])])

    def __call__(self, x) -> np.ndarray:
        x = np.asarray(x, np.float64)
        lo = self.cum_weights[np.searchsorted(self.sorted_scores, x, "left")]
        hi = self.cum_weights[np.searchsorted(self.sorted_scores, x, "right")]
        return (lo + 0.5 * (hi - lo)) / self.cum_weights[-1]


def fuse(alpha: float, s_T, s_X, ecdf_T: ECDF | None, ecdf_X: ECDF | None) -> np.ndarray:
    """alpha = weight on S_T (B2). Endpoints return the component's raw scores (L212)."""
    if alpha == 0.0:
        return np.asarray(s_X, np.float64)
    if alpha == 1.0:
        return np.asarray(s_T, np.float64)
    return alpha * ecdf_T(s_T) + (1.0 - alpha) * ecdf_X(s_X)


# --- objectives -----------------------------------------------------------------
@dataclass
class EvalPop:
    """Evaluation population with stable queue keys and optional integer weights."""
    y: np.ndarray
    keys: np.ndarray
    ids: np.ndarray
    weights: np.ndarray | None = None

    def summary(self, s, budgets=C.BUDGETS) -> dict:
        """AP, Precision at each budget, and mean Lift over the fixed-policy budgets (L244)."""
        bs = list(dict.fromkeys(list(budgets) + list(C.FIXED_POLICY_BUDGETS)))
        bm = {m["budget"]: m for m in E.all_budget_metrics(self.y, s, self.keys, self.ids, self.weights, bs)}
        out = {AP: E.average_precision(self.y, s, self.weights),
               MEAN_LIFT: float(np.mean([bm[b]["lift"] for b in C.FIXED_POLICY_BUDGETS]))}
        out.update({("precision", b): bm[b]["precision"] for b in bs})
        return out


def obj_label(obj) -> tuple[str, str]:
    if obj == AP:
        return "AP", ""
    if obj == MEAN_LIFT:
        return "mean_lift_fixed", ",".join(C.FIXED_POLICY_BUDGETS)
    return "precision", str(obj[1])


def alpha_table(pop: EvalPop, s_T, s_X, grid=C.ALPHA_GRID, budgets=C.BUDGETS) -> list[tuple[float, dict]]:
    """Validation summaries for every alpha; ECDFs fit on the (weighted) validation set (L211, L293)."""
    eT, eX = ECDF.fit(s_T, pop.weights), ECDF.fit(s_X, pop.weights)
    return [(a, pop.summary(fuse(a, s_T, s_X, eT, eX), budgets)) for a in grid]


def choose_alpha(table, obj) -> tuple[float, dict]:
    """Primary objective, then validation AP, then proximity to a standalone endpoint, then
    ascending alpha (L213)."""
    return min(table, key=lambda r: (-_num(r[1][obj]), -_num(r[1][AP]), min(r[0], 1 - r[0]), r[0]))


# --- full selection for one dataset/split/seed ---------------------------------------
def run_selection(val_scores: dict[str, np.ndarray], pop: EvalPop, budgets=C.BUDGETS,
                  reduced_pool: bool = False) -> dict:
    """Freeze aliases, fusion alphas, best standalones and policies from validation only.

    val_scores maps underlying model IDs (B1,B2,B3,B4a,B4b,B5,B6,G1,G2) to validation scores aligned with
    pop. Missing candidates raise unless reduced_pool=True, which labels the record a reduced-pool
    sensitivity (L311). Component identities are fixed by validation AP before alpha (L208-209).
    """
    required = ("B1", "B2", "B3", "B4a", "B4b", "B5", "B6", "G1", "G2")
    missing = [m for m in required if m not in val_scores]
    if missing and not reduced_pool:
        raise ValueError(f"missing candidate scores {missing}; failed runs must be explicit (L174, L556)")
    summ = {m: pop.summary(s, budgets) for m, s in val_scores.items()}
    aliases = resolve_aliases({m: v[AP] for m, v in summ.items()})
    fam_summary = {f: summ[aliases.get(f, f)] for f in C.STANDALONE_POOL if aliases.get(f, f) in summ}
    objectives = [AP] + [("precision", str(b)) for b in budgets]

    tables = {}
    for fam, comp in FUSION_COMPONENTS.items():
        if "B2" in val_scores and comp in aliases:
            grid = C.ALPHA_GRID_ACTIVE if fam == "F_G_active" else C.ALPHA_GRID  # L243
            tables[fam] = alpha_table(pop, val_scores["B2"], val_scores[aliases[comp]], grid, budgets)
    fusion, chosen = [], {}
    for fam, table in tables.items():
        for obj in objectives + [MEAN_LIFT]:
            a, m = choose_alpha(table, obj)
            chosen[(fam, obj)] = (a, m)
            name, budget = obj_label(obj)
            fusion.append({"family": fam, "objective": name, "budget": budget, "component_T": "B2",
                           "component_X": aliases[FUSION_COMPONENTS[fam]], "transform": "validation_ecdf_midrank",
                           "alpha": a, "val_value": m[obj], "val_AP": m[AP],
                           "tie_rule": "objective>val_AP>endpoint_proximity>ascending_alpha"})

    policies = []

    def pick(pool_id, pool, obj):
        cands = []
        for fam in pool:
            if fam in FUSION_COMPONENTS and (fam, obj) in chosen:
                a, m = chosen[(fam, obj)]
                cands.append((fam, m[obj], m[AP], a))
            elif fam in fam_summary:
                cands.append((fam, fam_summary[fam][obj], fam_summary[fam][AP], None))
        if not cands:
            return
        rank = {f: C.POLICY_ORDER.index("F_G" if f == "F_G_active" else f) for f, *_ in cands}
        f, v, ap, a = min(cands, key=lambda c: (-_num(c[1]), -_num(c[2]), rank[c[0]]))  # L245
        name, budget = obj_label(obj)
        policies.append({"pool_id": pool_id, "objective": name, "budget": budget, "selected_family": f,
                         "selected_model": underlying(f, aliases), "alpha": a, "val_value": v, "val_AP": ap,
                         "candidates": [c[0] for c in cands], "tie_rule": "objective>val_AP>registered_order"})

    for obj in objectives:  # L242
        pick("best_standalone", C.STANDALONE_POOL, obj)
        pick("best_nongraph_standalone", C.NONGRAPH_STANDALONE_POOL, obj)
        pick("graph_policy", C.GRAPH_POLICY_POOL, obj)
        pick("nongraph_policy", C.NONGRAPH_POLICY_POOL, obj)
        if obj != AP:
            pick("budget_specific_policy", C.POLICY_ORDER, obj)  # L244
    pick("fixed_policy", C.POLICY_ORDER, MEAN_LIFT)
    return {"aliases": aliases, "val_AP": {m: v[AP] for m, v in summ.items()}, "fusion": fusion,
            "policies": policies, "reduced_pool": bool(missing), "missing_candidates": missing}


def underlying(fam: str, aliases: dict) -> str:
    if fam in FUSION_COMPONENTS:
        return f"B2+{aliases[FUSION_COMPONENTS[fam]]}"
    return aliases.get(fam, fam)


def apply_policy(rec: dict, val_scores: dict, test_scores: dict, aliases: dict) -> np.ndarray:
    """Score a frozen record on test with the frozen (unweighted) validation ECDFs (L211)."""
    fam = rec.get("selected_family", rec.get("family"))
    if fam in FUSION_COMPONENTS:
        x = aliases[FUSION_COMPONENTS[fam]]
        eT, eX = ECDF.fit(val_scores["B2"]), ECDF.fit(val_scores[x])
        return fuse(rec["alpha"], test_scores["B2"], test_scores[x], eT, eX)
    return np.asarray(test_scores[underlying(fam, aliases)], np.float64)
