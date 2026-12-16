"""Sample-weighted aggregation of global-path CPU model states."""
from __future__ import annotations
import math
from typing import Dict, List, Sequence
import torch

def fedavg(states: List[Dict[str, torch.Tensor]], weights: Sequence[float],
           keys: Sequence[str]) -> Dict[str, torch.Tensor]:
    """Weighted average of the given keys across client states.

    Weights (n_c) are normalized here. Floating tensors are averaged; any
    non-float tensor (none in this model, but guarded) takes the first client's
    value. Returns CPU tensors detached from any graph.
    """
    if not states or len(states) != len(weights):
        raise ValueError("Expected matching nonempty states and weights")
    if any(not math.isfinite(float(x)) or float(x) <= 0 for x in weights):
        raise ValueError("Client weights must be positive and finite")
    w = torch.tensor([float(x) for x in weights], dtype=torch.float64)
    w = w / w.sum()
    out: Dict[str, torch.Tensor] = {}
    for k in keys:
        t0 = states[0][k]
        if not torch.is_floating_point(t0):
            out[k] = t0.clone()
            continue
        acc = torch.zeros_like(t0, dtype=torch.float64)
        for wi, st in zip(w, states):
            acc += wi * st[k].to(torch.float64)
        out[k] = acc.to(t0.dtype)
    return out
