"""Stage 11 cluster reweighting (L275-294) with frozen scores; graphs are never rebuilt (L289)."""
from __future__ import annotations

from collections import Counter
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from . import config as C
from .selection import EvalPop, run_selection


def entity_codes(ids) -> np.ndarray:
    """Codes over sorted unique IDs, so weights do not depend on row order."""
    return pd.factorize(pd.Series(ids, dtype=object), sort=True)[0]


def replicate_weights(user_codes: np.ndarray, biz_codes: np.ndarray, scheme: str, replicate: int,
                      population: str = "test", base_seed: int = C.BOOTSTRAP_SEED) -> np.ndarray:
    """Integer review weights for one replicate (L280-288).

    user / business: sample the observed entities with replacement; each review gets its entity's
    multiplicity. crossed: independent user and business multiplicities, multiplied. The generator is
    keyed by (seed, scheme, population, replicate) so the same weights are reused across models, seeds,
    budgets, groups and retention levels/masks (L289).
    """
    pop_tag = {"test": 0, "validation": 1}[population]
    rng = np.random.default_rng([base_seed, C.BOOTSTRAP_SCHEMES.index(scheme), pop_tag, replicate])

    def mult(codes):
        n = int(codes.max()) + 1 if len(codes) else 0
        return np.bincount(rng.integers(0, n, n), minlength=n)[codes] if n else np.zeros(0, np.int64)

    if scheme == "user":
        return mult(user_codes)
    if scheme == "business":
        return mult(biz_codes)
    mu = mult(user_codes)
    return mu * mult(biz_codes)


MetricFn = Callable[[np.ndarray, np.ndarray | None], float]


def paired_estimate(metric: MetricFn, first, comp, weights=None) -> float:
    """Seed-averaged paired difference (L290). first/comp: per-seed score arrays, or per-seed lists
    of per-mask arrays (CP): masks are averaged within a seed first, then seeds."""
    diffs = []
    for f, c in zip(first, comp):
        if isinstance(f, (list, tuple)):
            d = np.mean([metric(fm, weights) - metric(cm, weights) for fm, cm in zip(f, c)])
        else:
            d = metric(f, weights) - metric(c, weights)
        diffs.append(d)
    return float(np.mean(diffs))  # NaN propagates: replicate invalid, never silently dropped


def gap_change(metric: MetricFn, g_full, c_full, g_none, c_none, weights=None) -> float:
    """CTX_FULL_NONE = Gap(CFULL) - Gap(C0) on the same replicate weights (L344-345)."""
    return paired_estimate(metric, g_full, c_full, weights) - paired_estimate(metric, g_none, c_none, weights)


def bootstrap(stat: Callable[[np.ndarray | None], float], user_codes, biz_codes, scheme: str,
              n_rep: int = C.N_BOOTSTRAP, population: str = "test") -> pd.DataFrame:
    """Evaluate stat(weights) on every replicate; NA results are kept and flagged (L291)."""
    rows = []
    for r in range(n_rep):
        w = replicate_weights(user_codes, biz_codes, scheme, r, population)
        est = stat(w)
        valid = bool(np.isfinite(est))
        rows.append({"scheme": scheme, "replicate": r, "estimate": est, "valid": valid,
                     "invalid_reason": "" if valid else ("zero_total_weight" if w.sum() == 0
                                                         else "undefined_metric")})
    return pd.DataFrame(rows)


def interval(boot: pd.DataFrame, level: float = 0.95) -> dict:
    v = boot.loc[boot["valid"], "estimate"].to_numpy()
    lo, hi = (np.quantile(v, [(1 - level) / 2, 1 - (1 - level) / 2]) if len(v) else (np.nan, np.nan))
    return {"scheme": boot["scheme"].iat[0], "lo": float(lo), "hi": float(hi), "n_valid": int(len(v)),
            "invalid_rate": float(1 - len(v) / len(boot)) if len(boot) else np.nan}


def seed_sd(metric: MetricFn, first: Sequence, comp: Sequence) -> float:
    """Optimization variability: sample SD across seeds of the unweighted paired difference (L276)."""
    d = [metric(f, None) - metric(c, None) for f, c in zip(first, comp)]
    return float(np.std(d, ddof=1)) if len(d) > 1 else np.nan


def selection_stability(val_scores: dict, pop: EvalPop, user_codes, biz_codes, scheme: str,
                        n_rep: int = C.N_SELECTION_STABILITY, reduced_pool: bool = False
                        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repeat alias, alpha and policy selection on reweighted validation (L293)."""
    if n_rep <= 0:
        raise ValueError("selection stability requires positive replicate count")
    rows = []
    for r in range(n_rep):
        w = replicate_weights(user_codes, biz_codes, scheme, r, population="validation")
        rec = run_selection(val_scores, EvalPop(pop.y, pop.keys, pop.ids, w), reduced_pool=reduced_pool)
        base = {"scheme": scheme, "replicate": r, "reduced_pool": rec["reduced_pool"],
                **{f"alias_{k}": v for k, v in rec["aliases"].items()}}
        for f in rec["fusion"]:
            rows.append({**base, "kind": "fusion", "selector": f"{f['family']}|{f['objective']}|{f['budget']}",
                         "selected": f["family"], "selected_model": f"{f['component_T']}+{f['component_X']}",
                         "alpha": f["alpha"]})
        for p in rec["policies"]:
            rows.append({**base, "kind": "policy", "selector": f"{p['pool_id']}|{p['objective']}|{p['budget']}",
                         "selected": p["selected_family"], "selected_model": p["selected_model"], "alpha": p["alpha"]})
    df = pd.DataFrame(rows)
    freq = (df.groupby(["scheme", "kind", "selector", "selected"]).size().rename("count").reset_index())
    freq["frequency"] = freq["count"] / n_rep
    alpha = df.groupby(["scheme", "kind", "selector", "selected", "alpha"], dropna=False).size().rename("count").reset_index()
    alpha["kind"], alpha["frequency"] = "alpha", alpha["count"] / n_rep
    aliases = pd.DataFrame([{"scheme": scheme, "kind": "alias", "selector": k, "selected": m,
                             "count": n, "frequency": n / n_rep}
                            for k, values in alias_frequencies(df).items() for m, n in values.items()])
    freq = pd.concat([freq, alpha, aliases], ignore_index=True).assign(reduced_pool=bool(rec["reduced_pool"]))
    return df, freq


def alias_frequencies(df: pd.DataFrame) -> dict:
    return {c: dict(Counter(df.drop_duplicates("replicate")[c])) for c in df.columns if c.startswith("alias_")}
