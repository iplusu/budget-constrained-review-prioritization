"""G2 HGT over the declared node/edge types (L155-158). Shares GraphNet, inputs, depth and readout with
G1 so only message passing differs (L165). GPU host only."""
from __future__ import annotations

import numpy as np

from . import graphsage


def fit(arrays: dict, y: np.ndarray, train_idx, val_idx, seed: int, setting: dict, device: str = "cuda", **checkpoint) -> dict:
    return graphsage.fit("hgt", arrays, y, train_idx, val_idx, seed, setting, device, **checkpoint)
