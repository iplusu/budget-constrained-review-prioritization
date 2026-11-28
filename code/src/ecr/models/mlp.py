"""MLP family D0 (T), B4a (T,R,A), B5 (T,R,A,P) with one shared structure and search scope (L163).

Torch is imported lazily so the design-matrix helpers are usable (and tested) CPU-only.
Also hosts the shared validation-AP early-stopping loop used by the graph models (L172).
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np

from .. import config as C
from ..evaluation import average_precision
from ..features import imputed_blocks, standardize, train_medians
from .baselines import class_weight
from . import checkpoints as CP

MLP_BATCH = 1024  # IMPLEMENTER_REGISTERED minibatch for vector MLPs (batch 16 is the DeBERTa setting)


def mlp_design(model_id: str, bundle: dict, train_idx=None, *, state=None, return_state=False):
    """Same raw blocks as trees; save/reuse the existing train-only imputer and scaler."""
    med = train_medians(bundle, train_idx) if state is None else {
        k: np.asarray(v) for k, v in state["medians"].items()}
    X = np.concatenate([b for _, b in imputed_blocks(model_id, bundle, med)], axis=1)
    X, scale = standardize(X, train_idx, state=None if state is None else state["scaler"], return_state=True)
    state = {"medians": {k: v.tolist() for k, v in med.items()}, "scaler": scale}
    return (X, state) if return_state else X


def seed_everything(seed: int) -> None:
    import random

    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_mlp(d_in: int, hidden: int, dropout: float):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def early_stopping_fit(model, train_epoch, predict, y_val, val_idx, max_epochs: int, patience: int,
                       *, optimizer=None, scheduler=None, scaler=None, generator=None,
                       checkpoint_dir=None, dependencies=None, resume=False, backup_dir=None,
                       on_epoch=None, metadata=None, validation_predict=None) -> dict:
    """AP selection (L172), separate last-epoch recovery and selected best (L175-176).

    on_epoch runs after local publication AND optional durable CPU synchronization.
    No automatic restart; the caller must explicitly request resume with exact dependencies.
    """
    import torch
    if checkpoint_dir is not None and (optimizer is None or not dependencies):
        raise ValueError("optimizer and exact dependencies required for epoch checkpoints")
    if backup_dir is not None and checkpoint_dir is None:
        raise ValueError("backup requires checkpoint_dir")
    CP.prepare(checkpoint_dir, dependencies, resume)
    best_ap, best_state, best_ep, bad, hist = -math.inf, None, 0, 0, []
    start, metadata = 1, metadata if metadata is not None else {}
    if resume:
        saved = CP.load_torch(Path(checkpoint_dir) / "last.json", dependencies)
        if saved["loop"] != {"max_epochs": max_epochs, "patience": patience}:
            raise ValueError("checkpoint loop dependencies differ")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(saved["scheduler"])
        if scaler is not None:
            scaler.load_state_dict(saved["scaler"])
        CP.restore_rng(saved["rng"], generator)
        best_ap, best_ep, best_state = saved["best_ap"], saved["best_epoch"], saved["best_state"]
        bad, hist, start = saved["bad"], saved["history"], saved["epoch"] + 1
        metadata.update(saved["metadata"])
    for ep in range(start, max_epochs + 1):
        if bad >= patience:
            break
        t0 = time.time()
        loss = float(train_epoch(ep))
        ap = float(average_precision(y_val, validation_predict() if validation_predict else predict()[val_idx]))
        if not (np.isfinite(loss) and np.isfinite(ap)):
            raise FloatingPointError("non-finite loss/validation AP; no successful checkpoint")
        hist.append({"epoch": ep, "loss": loss, "val_AP": ap, "seconds": time.time() - t0,
                     "peak_mem_GB": torch.cuda.max_memory_allocated() / 1e9
                     if next(model.parameters()).is_cuda else None})
        if ap > best_ap:
            best_ap, best_ep, bad = ap, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if checkpoint_dir is not None:
            saved = dict(model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict() if scheduler else None,
                scaler=scaler.state_dict() if scaler is not None else None, rng=CP.rng_state(generator),
                epoch=ep, best_ap=best_ap, best_epoch=best_ep, best_state=best_state, bad=bad,
                history=hist, metadata=metadata, loop={"max_epochs": max_epochs, "patience": patience})
            artifact = CP.publish(checkpoint_dir, "last", dependencies,
                lambda p: torch.save(saved, p / "state.pt"), "state.pt", {"epoch": ep})
            if backup_dir is not None:
                CP.copy_bundle(artifact["checkpoint_manifest"], backup_dir, dependencies)
            if on_epoch is not None:
                on_epoch(ep, artifact["checkpoint_manifest"])
    if best_state is None:
        raise ValueError("no finite validation-selected epoch")
    model.load_state_dict(best_state)
    t0 = time.perf_counter()
    scores = predict()
    if not np.isfinite(scores).all():
        raise FloatingPointError("non-finite selected-model scores")
    result = {"val_AP": best_ap, "best_epoch": best_ep, "history": hist, "scores": scores,
              "timings_s": {"training_and_validation": sum(r["seconds"] for r in hist),
                            "inference": time.perf_counter() - t0}, **metadata}
    if checkpoint_dir is not None:
        result.update(CP.publish(checkpoint_dir, "selected", dependencies,
            lambda p: torch.save(dict(model=best_state, metadata=metadata, best_epoch=best_ep,
                                      val_AP=best_ap, history=hist), p / "model.pt"), "model.pt"))
        result["resume_checkpoint_manifest"] = str(Path(checkpoint_dir) / "last.json")
        if backup_dir is not None:
            CP.copy_bundle(result["checkpoint_manifest"], backup_dir, dependencies)
    return result


def fit(model_id: str, bundle: dict, y: np.ndarray, train_idx, val_idx, seed: int, setting: dict,
        device: str = "cuda", *, checkpoint_dir=None, dependencies=None, resume=False,
        backup_dir=None, on_epoch=None) -> dict:
    """Train one MLP setting; returns scores for all rows plus run metadata (GPU host)."""
    import torch
    import torch.nn as nn

    deps = CP.dependencies(model_id, bundle, y, train_idx, val_idx, seed,
                           {"setting": setting, "batch_size": MLP_BATCH, "device": device}, dependencies)
    CP.prepare(checkpoint_dir, deps, resume)
    seed_everything(seed)
    t0 = time.perf_counter()
    design, prep = mlp_design(model_id, bundle, train_idx, return_state=True)
    X = torch.from_numpy(design)
    pre_s = time.perf_counter() - t0
    model = build_mlp(X.shape[1], setting["hidden"], setting["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=setting["lr"], weight_decay=setting["weight_decay"])
    w = class_weight(y[train_idx])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(w[1], device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    yt = torch.from_numpy(y.astype(np.float32))
    g = torch.Generator().manual_seed(seed)
    tr = torch.as_tensor(train_idx)

    def train_epoch(_):
        model.train()
        tot = 0.0
        for b in tr[torch.randperm(len(tr), generator=g)].split(MLP_BATCH):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                loss = loss_fn(model(X[b].to(device)).squeeze(-1), yt[b].to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # ponytail: fp16+pos_weight BCE can explode (confirmed pos_weight~94 on restaurant); standard fix, ceiling=max_norm tuned if still non-finite
            scaler.step(opt)
            scaler.update()
            tot += float(loss) * len(b)
        return tot / len(tr)

    @torch.no_grad()
    def predict():
        model.eval()
        out = [model(xb.to(device)).squeeze(-1).float().cpu() for xb in X.split(8192)]
        return torch.cat(out).numpy().astype(np.float64)

    tcfg = C.TRAINING["mlp"]
    metadata = dict(model_id=model_id, input_dim=int(X.shape[1]), preprocessing=prep, setting=dict(setting))
    res = early_stopping_fit(model, train_epoch, predict, y[val_idx], val_idx, tcfg["max_epochs"], tcfg["patience"],
        optimizer=opt, scaler=scaler, generator=g, checkpoint_dir=checkpoint_dir, dependencies=deps,
        resume=resume, backup_dir=backup_dir, on_epoch=on_epoch, metadata=metadata)
    res["timings_s"]["preprocessing"] = pre_s
    res.update(input_dim=int(X.shape[1]), trainable_params=n_params(model), setting=copy.deepcopy(setting))
    return res


def predict_saved(manifest, bundle, expected_dependencies, device="cpu"):
    import torch
    saved = CP.load_torch(manifest, expected_dependencies)
    meta = saved["metadata"]
    X = torch.from_numpy(mlp_design(meta["model_id"], bundle, state=meta["preprocessing"]))
    st = meta["setting"]
    model = build_mlp(meta["input_dim"], st["hidden"], st["dropout"]).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    with torch.no_grad():
        return torch.cat([model(b.to(device)).squeeze(-1).float().cpu() for b in X.split(8192)]).numpy().astype(np.float64)
