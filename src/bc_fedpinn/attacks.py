"""Adversarial threat models: sign-flip, label-flip, trigger backdoor, and adaptive reflection."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def sign_flip_hook(local_state: Dict[str, torch.Tensor], global_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Reflect local update across global anchor: w_adv = 2 * w_global - w_local."""
    return {k: (2.0 * global_state[k] - v if k in global_state else v) for k, v in local_state.items()}


def free_rider_hook(local_state: Dict[str, torch.Tensor], global_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Return unmodified global weights."""
    return {k: v.clone() for k, v in global_state.items()}


class LabelFlipLoader:
    """Swap or randomize SBP and DBP supervision targets without mutating caller batches."""

    def __init__(self, base_loader, mode: str = "swap", seed: int = 0):
        self.base = base_loader
        self.mode = mode
        self.dataset = base_loader.dataset
        self._rng = np.random.default_rng(seed)

    def __iter__(self):
        for raw_batch in self.base:
            batch = dict(raw_batch)
            if self.mode == "swap":
                batch["sbp"], batch["dbp"] = raw_batch["dbp"].clone(), raw_batch["sbp"].clone()
            else:
                bsz = raw_batch["sbp"].shape[0]
                batch["sbp"] = torch.from_numpy(self._rng.uniform(60.0, 180.0, bsz).astype("float32"))
                batch["dbp"] = torch.from_numpy(self._rng.uniform(40.0, 110.0, bsz).astype("float32"))
            yield batch

    def __len__(self) -> int:
        return len(self.base)


def stamp_ppg_trigger(ppg: torch.Tensor, amp: float = 5.0, width: int = 40) -> torch.Tensor:
    out = ppg.clone()
    out[..., :width] += amp
    return out


class BackdoorLoader:
    """Stamp early-window PPG pulse trigger and relabel targets to hypertensive values."""

    def __init__(self, base_loader, trig_amp: float = 5.0, trig_width: int = 40, target_sbp: float = 180.0, target_dbp: float = 110.0):
        self.base = base_loader
        self.dataset = base_loader.dataset
        self.amp = trig_amp
        self.width = trig_width
        self.target_sbp = target_sbp
        self.target_dbp = target_dbp

    def __iter__(self):
        for raw_batch in self.base:
            batch = dict(raw_batch)
            batch["ppg"] = stamp_ppg_trigger(raw_batch["ppg"], self.amp, self.width)
            batch["sbp"] = torch.full_like(raw_batch["sbp"], self.target_sbp)
            batch["dbp"] = torch.full_like(raw_batch["dbp"], self.target_dbp)
            yield batch

    def __len__(self) -> int:
        return len(self.base)


class AdaptiveAttackerLoader:
    """Physics-aware target reflection around batch mean: y_tilde = (1 - 2s)*y + 2s*mean(y)."""

    def __init__(self, base_loader, strength: float = 1.0):
        self.base = base_loader
        self.dataset = base_loader.dataset
        self.strength = float(strength)

    def __iter__(self):
        for raw_batch in self.base:
            batch = dict(raw_batch)
            for key in ("sbp", "dbp"):
                mean_val = raw_batch[key].mean()
                batch[key] = raw_batch[key] * (1.0 - 2.0 * self.strength) + 2.0 * self.strength * mean_val
            yield batch

    def __len__(self) -> int:
        return len(self.base)


def build_byzantine_site_loaders(
    site_pieces: Sequence[Dict[str, np.ndarray]],
    attacker_indices: Sequence[int],
    attack_type: str,
    batch_size: int,
    ppg_stats: Tuple[float, float],
    ecg_stats: Tuple[float, float],
    seed: int = 0,
    adaptive_strength: float = 1.0,
) -> Tuple[Dict[str, object], Dict[str, Callable]]:
    """Construct site DataLoaders and post-training hooks for honest and Byzantine hospitals."""
    from .data_loader import build_torch_dataset_and_loader

    loaders: Dict[str, object] = {}
    hooks: Dict[str, Callable] = {}
    atk_set = set(attacker_indices)

    for idx, piece in enumerate(site_pieces):
        site_id = f"Site-{idx + 1}"
        _, base_loader = build_torch_dataset_and_loader(
            piece, batch_size=batch_size, shuffle=True, ppg_stats=ppg_stats, ecg_stats=ecg_stats
        )
        if idx not in atk_set or attack_type == "none":
            loaders[site_id] = base_loader
        elif attack_type == "sign_flip":
            loaders[site_id] = base_loader
            hooks[site_id] = sign_flip_hook
        elif attack_type == "label_flip":
            loaders[site_id] = LabelFlipLoader(base_loader, mode="swap", seed=seed + idx)
        elif attack_type == "backdoor":
            loaders[site_id] = BackdoorLoader(base_loader)
        elif attack_type == "adaptive":
            loaders[site_id] = AdaptiveAttackerLoader(base_loader, strength=adaptive_strength)
        elif attack_type == "free_rider":
            loaders[site_id] = base_loader
            hooks[site_id] = free_rider_hook
        else:
            raise ValueError(f"Unsupported attack_type: '{attack_type}'")
    return loaders, hooks
