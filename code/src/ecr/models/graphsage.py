"""G1 flat GraphSAGE and the shared zero-edge-capable graph network (L151-165, L341; graph.GRAPH_SPEC).

Layer update: h'_t = Dropout(ReLU(W_root[t] h_t + MSG_t(h))). MSG is multiplied by an in-degree>0 mask,
so a node with no incoming edges gets exactly 0 message and is scored from its own features through the
root path. The same architecture is used at C0, CP and CFULL; no dummy neighbors (L341).
GPU host only (torch + torch_geometric imported lazily).
"""
from __future__ import annotations

import numpy as np

from .. import config as C
from .baselines import class_weight
from .mlp import early_stopping_fit, n_params, seed_everything
from . import checkpoints as CP

NODE_TYPES = ("review", "user", "business")


def _nn():
    import torch
    import torch.nn as nn
    return torch, nn


def make_graph_net(kind: str, in_dims: dict, hidden: int, dropout: float, metadata=None):
    torch, nn = _nn()

    class GraphNet(nn.Module):
        def __init__(self):
            super().__init__()
            L = C.TRAINING["gnn"]["layers"]
            self.kind, self.dropout = kind, dropout
            self.proj = nn.ModuleDict({t: nn.Linear(in_dims[t], hidden) for t in NODE_TYPES})
            self.root = nn.ModuleList([nn.ModuleDict({t: nn.Linear(hidden, hidden) for t in NODE_TYPES})
                                       for _ in range(L)])
            if kind == "sage":
                from torch_geometric.nn import SAGEConv
                # bias=False: an empty neighborhood contributes exactly 0
                self.convs = nn.ModuleList([SAGEConv(hidden, hidden, aggr="mean", root_weight=False, bias=False)
                                            for _ in range(L)])
            else:
                from torch_geometric.nn import HGTConv
                self.convs = nn.ModuleList([HGTConv(hidden, hidden, metadata, heads=C.HGT_HEADS) for _ in range(L)])
            self.readout = nn.Linear(hidden, 1)

        def messages(self, layer, h, edges, has_in):
            if self.kind == "sage":  # relation types ignored: one homogeneous graph (L165)
                offs, start = {}, 0
                for t in NODE_TYPES:
                    offs[t], start = start, start + h[t].shape[0]
                x = torch.cat([h[t] for t in NODE_TYPES])
                ei = [e + torch.tensor([[offs[s]], [offs[d]]], device=e.device) for (s, _, d), e in edges.items()]
                ei = torch.cat(ei, 1) if ei else torch.empty(2, 0, dtype=torch.long, device=x.device)
                out = self.convs[layer](x, ei)
                msg = {t: out[offs[t]:offs[t] + h[t].shape[0]] for t in NODE_TYPES}
            else:
                # ponytail: HGT attention logits (q*d*k*d elementwise product, fp16 under autocast) overflow
                # fp16 max 65504 once unnormalized embeddings grow (~epoch 10-12, seed-dependent; confirmed
                # max|q|~1.2e3 -> product 8.5e5 -> inf -> softmax inf-inf -> NaN). fp32 message pass is the
                # standard attention fix; shared proj/root/readout keep G1-identical fp16. No scope/structure change.
                with torch.autocast("cuda", enabled=False):
                    msg = self.convs[layer]({t: h[t].float() for t in NODE_TYPES}, edges)
            return {t: (msg[t] if msg.get(t) is not None else torch.zeros_like(h[t])) * has_in[t]
                    for t in NODE_TYPES}

        def forward(self, x, edges):
            has_in = {t: torch.zeros(x[t].shape[0], 1, device=x[t].device) for t in NODE_TYPES}
            for (_, _, d), e in edges.items():
                if e.numel():
                    has_in[d][e[1]] = 1.0
            h = {t: self.proj[t](x[t]) for t in NODE_TYPES}
            for layer in range(len(self.convs)):
                m = self.messages(layer, h, edges, has_in)
                h = {t: nn.functional.dropout(torch.relu(self.root[layer][t](h[t]) + m[t]), self.dropout,
                                              self.training) for t in NODE_TYPES}
            return self.readout(h["review"]).squeeze(-1)

    return GraphNet()


def metadata_of(arrays: dict):
    return (list(NODE_TYPES), [tuple(r) for r in arrays["edges"]])


def match_g1_width(in_dims: dict, g2_hidden: int, metadata) -> tuple[int, int, int]:
    """Structural width-matching rule (L165): G1 width whose trainable count is closest to G2's
    (ties -> smaller width; count is monotone in width, so bisect). Returns (width, g1_params, g2_params)."""
    g2 = n_params(make_graph_net("hgt", in_dims, g2_hidden, 0.0, metadata))
    count = lambda w: n_params(make_graph_net("sage", in_dims, w, 0.0))  # noqa: E731
    lo, hi = 1, 16 * g2_hidden
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (mid + 1, hi) if count(mid) < g2 else (lo, mid)
    best = min([w for w in (lo - 1, lo) if w >= 1], key=lambda w: (abs(count(w) - g2), w))
    return best, count(best), g2


def inactive_parameters(model) -> list[str]:
    """Parameters without gradient after a backward pass (message parameters at C0, L341)."""
    return [n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum().item()]


def fit(kind: str, arrays: dict, y: np.ndarray, train_idx, val_idx, seed: int, setting: dict,
        device: str = "cuda", hidden: int | None = None, *, checkpoint_dir=None, dependencies=None,
        resume=False, backup_dir=None, on_epoch=None, width_match=None) -> dict:
    """Full-batch training on review nodes (labels of train reviews only); val-AP checkpointing."""
    torch, nn = _nn()
    deps = CP.dependencies(kind, arrays, y, train_idx, val_idx, seed,
        {"setting": setting, "hidden": hidden or setting["hidden"], "device": device}, dependencies)
    CP.prepare(checkpoint_dir, deps, resume)
    seed_everything(seed)
    x = {t: torch.from_numpy(arrays["x"][t]).to(device) for t in NODE_TYPES}
    edges = {tuple(r): torch.from_numpy(e).to(device) for r, e in arrays["edges"].items()}
    in_dims = {t: x[t].shape[1] for t in NODE_TYPES}
    model = make_graph_net(kind, in_dims, hidden or setting["hidden"], setting["dropout"],
                           metadata_of(arrays)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=setting["lr"], weight_decay=setting["weight_decay"])
    w = class_weight(y[train_idx])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(w[1], device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    tr = torch.as_tensor(train_idx, device=device)
    yt = torch.from_numpy(y.astype(np.float32)).to(device)
    inactive = []

    def train_epoch(ep):
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            loss = loss_fn(model(x, edges)[tr].float(), yt[tr])
        scaler.scale(loss).backward()
        if ep == 1:
            inactive.extend(inactive_parameters(model))
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # ponytail: same fp16+pos_weight BCE fix as mlp.py
        scaler.step(opt)
        scaler.update()
        return float(loss)

    @torch.no_grad()
    def predict():
        model.eval()
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            s = model(x, edges).float().cpu().numpy().astype(np.float64)
        if not np.isfinite(s).all():
            raise FloatingPointError("non-finite graph scores; failed run must be reported, not replaced")
        return s

    g = C.TRAINING["gnn"]
    metadata = dict(kind=kind, in_dims=in_dims, hidden=hidden or setting["hidden"], setting=dict(setting),
                    graph_metadata=metadata_of(arrays), inactive_params_epoch1=inactive,
                    preprocessing=arrays.get("preprocessing"), input_space="prepared_graph_tensors")
    if width_match is not None:
        metadata["width_match"] = width_match
    res = early_stopping_fit(model, train_epoch, predict, y[val_idx], val_idx, g["max_epochs"], g["patience"],
        optimizer=opt, scaler=scaler, checkpoint_dir=checkpoint_dir, dependencies=deps, resume=resume,
        backup_dir=backup_dir, on_epoch=on_epoch, metadata=metadata)
    res.update(trainable_params=n_params(model), setting=dict(setting),
               hidden=hidden or setting["hidden"], peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9
               if device.startswith("cuda") else None)
    return res


def fit_g1(arrays: dict, y, train_idx, val_idx, seed: int, setting: dict, device: str = "cuda", **checkpoint) -> dict:
    """G1 at the width matched to G2's trainable parameters for the same registered setting."""
    in_dims = {t: arrays["x"][t].shape[1] for t in NODE_TYPES}
    width, p1, p2 = match_g1_width(in_dims, setting["hidden"], metadata_of(arrays))
    return fit("sage", arrays, y, train_idx, val_idx, seed, setting, device, hidden=width,
               width_match={"g1_width": width, "g1_params": p1, "g2_params": p2}, **checkpoint)


def predict_saved(manifest, arrays, expected_dependencies, device="cpu"):
    torch, _ = _nn()
    saved = CP.load_torch(manifest, expected_dependencies)
    meta = saved["metadata"]
    model = make_graph_net(meta["kind"], meta["in_dims"], meta["hidden"], meta["setting"]["dropout"],
                           meta["graph_metadata"]).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    x = {t: torch.from_numpy(arrays["x"][t]).to(device) for t in NODE_TYPES}
    edges = {tuple(r): torch.from_numpy(e).to(device) for r, e in arrays["edges"].items()}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
        return model(x, edges).float().cpu().numpy().astype(np.float64)
