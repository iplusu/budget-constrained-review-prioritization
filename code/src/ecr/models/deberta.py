"""B2 fine-tuned DeBERTa-v3 and the common frozen text embedding T (L107, L127-130).

Recipe follows phase1/reference_smoke.py (slow DebertaV2Tokenizer, pre-tokenize, pad_sequence,
class-weighted CE, FP16 autocast, val-AP checkpointing), with two corrections: one AdamW optimizer for
the whole run (the smoke re-created it each epoch) and a GradScaler for FP16. GPU host only.
"""
from __future__ import annotations

import math
import subprocess
import time

import numpy as np

from .. import config as C
from .baselines import class_weight
from .mlp import seed_everything, early_stopping_fit
from . import checkpoints as CP


def free_vram_mib() -> int:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"])
    return int(out.decode().split("\n")[0].strip())


def vram_gate() -> None:
    free = free_vram_mib()
    if free < C.VRAM_GATE_MIB:
        raise RuntimeError(f"VRAM gate: {free} MiB free < {C.VRAM_GATE_MIB} MiB")


def tokenize(texts, tok) -> list[list[int]]:
    enc = C.ENCODER
    return tok(list(texts), truncation=True, padding=False, max_length=enc["max_length"])["input_ids"]


def _batch(ids, sel, device, pad_id):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    seqs = [torch.as_tensor(ids[i], dtype=torch.long) for i in sel]
    inp = pad_sequence(seqs, batch_first=True, padding_value=pad_id)
    lens = torch.tensor([len(s) for s in seqs])
    att = (torch.arange(inp.shape[1])[None, :] < lens[:, None]).long()
    return {"input_ids": inp.to(device), "attention_mask": att.to(device)}


def fit_and_encode(texts_all, y: np.ndarray, train_idx, val_idx, seed: int, setting: dict | None = None,
                   device: str = "cuda", *, checkpoint_dir=None, dependencies=None, resume=False,
                   backup_dir=None, on_epoch=None) -> dict:
    """Fine-tune on train labels, select epoch by validation AP, freeze, then return B2 scores and the
    pooled T embedding for every context review (registered order)."""
    from transformers import AutoModelForSequenceClassification, DebertaV2Tokenizer

    if device.startswith("cuda"):
        vram_gate()
    seed_everything(seed)
    st = setting or C.DEBERTA_SETTINGS[0]
    cfg = {**C.TRAINING["deberta"], **st}
    tok = DebertaV2Tokenizer.from_pretrained(C.ENCODER["model_id"], revision=C.ENCODER["revision"])
    t0 = time.time()
    ids = tokenize(texts_all, tok)
    t_tok = time.time() - t0
    print(f"[B2] tokenized {len(ids)} complete-context rows in {t_tok:.1f}s", flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        C.ENCODER["model_id"], revision=C.ENCODER["revision"], num_labels=2).to(device)
    deps = {"caller": dependencies or {}, "encoder": C.ENCODER, "raw_text": CP.digest(np.asarray(texts_all)),
            "vocabulary": CP.digest(tok.get_vocab())}
    res = fit_tokenized(model, ids, y, train_idx, val_idx, seed, cfg, device, tok.pad_token_id,
        checkpoint_dir=checkpoint_dir, dependencies=deps, resume=resume, backup_dir=backup_dir, on_epoch=on_epoch)
    t0 = time.perf_counter()
    T = extract_T(model.deberta, ids, device, tok.pad_token_id)
    res["timings_s"].update(tokenize=t_tok, encode=time.perf_counter() - t0)
    res.update(T=T, model=model, tokenizer=tok)
    if checkpoint_dir is not None:
        from pathlib import Path
        def save(path):
            model.save_pretrained(path, safe_serialization=True)
            tok.save_pretrained(path)
        res.update(CP.publish(Path(checkpoint_dir) / "pretrained", "selected", res["checkpoint_dependencies"],
                              save, "model.safetensors"))
        if backup_dir is not None:
            CP.copy_bundle(res["checkpoint_manifest"], Path(backup_dir) / "pretrained", res["checkpoint_dependencies"])
    return res


def logits_for(model, ids, rows, device, pad, batch):
    """Keep validation-only batches separate from complete-context export (L172)."""
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(rows), batch):
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                lo = model(**_batch(ids, rows[s:s + batch], device, pad)).logits.float()
            out.append((lo[:, 1] - lo[:, 0]).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def fit_tokenized(model, ids, y, train_idx, val_idx, seed, cfg, device, pad, *, checkpoint_dir=None,
                  dependencies=None, resume=False, backup_dir=None, on_epoch=None):
    """Registered B2 loop; caller seeds BEFORE model construction, as in fit_and_encode.

    Tiny CPU DeBERTa fixtures do not qualify the registered FP16 GPU execution.
    """
    import torch
    import torch.nn as nn
    from transformers import get_linear_schedule_with_warmup
    bs = C.TRAINING["batch_size"]
    deps = CP.dependencies("B2", ids, y, train_idx, val_idx, seed,
        {"config": cfg, "model_config": model.config.to_dict(), "pad": pad, "device": device,
         "initial_weights": CP.digest({k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})},
        dependencies)
    CP.prepare(checkpoint_dir, deps, resume)
    w = class_weight(y[train_idx])
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([w[0], w[1]], dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * math.ceil(len(train_idx) / bs)
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_frac"] * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    rng = np.random.default_rng(seed)

    def train_epoch(ep):
        print(f"[B2] epoch {ep}/{cfg['epochs']} start; {len(train_idx)} train rows", flush=True)
        model.train()
        order = rng.permutation(train_idx)
        total = 0.0
        for s in range(0, len(order), bs):
            sel = order[s:s + bs]
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                loss = loss_fn(model(**_batch(ids, sel, device, pad)).logits.float(),
                               torch.as_tensor(y[sel], device=device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += float(loss.detach()) * len(sel)
        return total / len(order)

    res = early_stopping_fit(model, train_epoch,
        lambda: logits_for(model, ids, np.arange(len(ids)), device, pad, bs * 4),
        y[val_idx], val_idx, cfg["epochs"], cfg["epochs"], optimizer=opt, scheduler=sched, scaler=scaler,
        generator=rng, checkpoint_dir=checkpoint_dir, dependencies=deps, resume=resume,
        backup_dir=backup_dir, on_epoch=on_epoch,
        metadata={"model_config": model.config.to_dict(), "pad": pad, "batch": bs * 4},
        validation_predict=lambda: logits_for(model, ids, np.asarray(val_idx), device, pad, bs * 4))
    res.update(trainable_params=int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
               peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9 if device.startswith("cuda") else None)
    return res


def predict_saved(manifest, ids, expected_dependencies, device="cpu"):
    from transformers import DebertaV2Config, DebertaV2ForSequenceClassification
    info, files = CP.verify(manifest, expected_dependencies)
    primary = files[info["primary"]]
    if primary.suffix == ".safetensors":
        if primary.name != "model.safetensors" or primary.parent / "config.json" not in files.values():
            raise ValueError("native DeBERTa bundle missing verified config/weights")
        model = DebertaV2ForSequenceClassification.from_pretrained(primary.parent,
            local_files_only=True, use_safetensors=True).to(device)
        return logits_for(model, ids, np.arange(len(ids)), device, expected_dependencies["setting"]["pad"],
                          expected_dependencies["training"]["batch_size"] * 4)
    saved = CP.load_torch(manifest, expected_dependencies)
    meta = saved["metadata"]
    model = DebertaV2ForSequenceClassification(DebertaV2Config(**meta["model_config"])).to(device)
    model.load_state_dict(saved["model"])
    return logits_for(model, ids, np.arange(len(ids)), device, meta["pad"], meta["batch"])


def extract_T(encoder, ids, device, pad, batch: int = 64) -> np.ndarray:
    """Attention-masked mean pool of the frozen encoder's last hidden state (registered pooling)."""
    import torch
    out = []
    with torch.no_grad():
        for s in range(0, len(ids), batch):
            x = _batch(ids, list(range(s, min(s + batch, len(ids)))), device, pad)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                h = encoder(**x, return_dict=True).last_hidden_state
            m = x["attention_mask"].unsqueeze(-1).float()
            out.append(((h.float() * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy())
    T = np.concatenate(out).astype(np.float32)
    assert T.shape[1] == C.ENCODER["dim"] and np.isfinite(T).all()
    return T
