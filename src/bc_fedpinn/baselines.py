"""Aggregation rules: sample-weighted FedAvg, Krum, Coordinate-wise Median, and Trimmed-Mean."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch


def federate_average(
    states: Sequence[Dict[str, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, torch.Tensor]:
    """Sample-weighted Federated Averaging over accepted state dictionaries."""
    if not states:
        raise ValueError("Cannot aggregate an empty list of state dictionaries.")
    raw_w = [1.0] * len(states) if weights is None else [float(w) for w in weights]
    total_w = sum(raw_w)
    norm_w = [w / total_w for w in raw_w]

    agg: Dict[str, torch.Tensor] = {}
    for key in states[0]:
        stacked = torch.stack([s[key].float() * w for s, w in zip(states, norm_w)])
        agg[key] = stacked.sum(dim=0).to(states[0][key].dtype)
    return agg


def agg_coord_median(
    states: Sequence[Dict[str, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, torch.Tensor]:
    """Coordinate-wise median aggregation (Yin et al., ICML 2018)."""
    return {
        k: torch.stack([s[k].float() for s in states]).median(dim=0).values.to(states[0][k].dtype)
        for k in states[0]
    }


def make_trimmed_mean(beta: float = 0.2) -> Callable:
    """Coordinate-wise beta-trimmed mean aggregator (Yin et al., ICML 2018)."""

    def _agg(states: Sequence[Dict[str, torch.Tensor]], weights: Optional[Sequence[float]] = None) -> Dict[str, torch.Tensor]:
        n = len(states)
        trim = int(np.floor(beta * n))
        out: Dict[str, torch.Tensor] = {}
        for k in states[0]:
            sorted_stk, _ = torch.sort(torch.stack([s[k].float() for s in states]), dim=0)
            kept = sorted_stk[trim : n - trim] if n - 2 * trim > 0 else sorted_stk
            out[k] = kept.mean(dim=0).to(states[0][k].dtype)
        return out

    return _agg


def make_krum(f_byz: int = 1) -> Callable:
    """Single-selection Krum pairwise Euclidean aggregator (Blanchard et al., NeurIPS 2017)."""

    def _agg(states: Sequence[Dict[str, torch.Tensor]], weights: Optional[Sequence[float]] = None) -> Dict[str, torch.Tensor]:
        n = len(states)
        flat_vecs = [torch.cat([s[k].float().flatten() for k in states[0]]) for s in states]
        neighbors = max(1, n - f_byz - 2)
        scores: List[float] = []
        for i in range(n):
            dists = sorted(((flat_vecs[i] - flat_vecs[j]) ** 2).sum().item() for j in range(n) if j != i)
            scores.append(sum(dists[:neighbors]))
        winner = int(np.argmin(scores))
        return {k: v.clone() for k, v in states[winner].items()}

    return _agg
