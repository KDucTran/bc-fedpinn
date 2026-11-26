"""Typed configuration, physiological constants, and deterministic RNG seeding."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
import yaml

SAMPLING_RATE_HZ: int = 125
SEGMENT_LEN_SAMPLES: int = 1250
DT: float = 1.0 / SAMPLING_RATE_HZ

SBP_MIN: float = 70.0
SBP_MAX: float = 200.0
DBP_MIN: float = 40.0
DBP_MAX: float = 130.0


def set_deterministic_seed(seed: int = 0, deterministic_cudnn: bool = False) -> np.random.Generator:
    """Pin Python, NumPy, and (if installed) PyTorch RNG states."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_cudnn:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    return np.random.default_rng(seed)


@dataclass(frozen=True)
class LossWeightsConfig:
    lam_data: float = 1.0
    lam_sbp: float = 0.5
    lam_phys: float = 0.01
    lam_bc: float = 0.05
    lam_physio: float = 0.1
    lam_peak: float = 0.0
    fedprox_mu: float = 1e-3


@dataclass(frozen=True)
class DataConfig:
    train_mat: str = "data/VitalDB_Train_Subset.mat"
    ref_mat: str = "data/VitalDB_AAMI_Test_Subset.mat"
    n_sites: int = 5
    segs_per_site: int = 3000
    max_ref_segments: int = 512
    normalization_mode: str = "site1"


@dataclass(frozen=True)
class TrainingConfig:
    rounds: int = 8
    local_epochs: int = 2
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-5
    use_onecycle: bool = False
    use_amp: bool = False
    loss_weights: LossWeightsConfig = field(default_factory=LossWeightsConfig)


@dataclass(frozen=True)
class GateConfig:
    k_mad: float = 3.0
    window_mode: str = "accepted_only"
    window_rounds: int = 5
    window_size: int = 5
    phys_floor: float = 10.0
    mae_floor: float = 10.0
    static_phys_cap: float = 2500.0
    static_mae_cap: float = 100.0


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_name: str = "regime_a_pinn_compact"
    architecture: str = "pinn_compact"
    hidden_dim: int = 64
    segment_len: int = 1250
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    seeds: List[int] = field(default_factory=lambda: list(range(10)))
    output_dir: str = "results/runs/default"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        lw = LossWeightsConfig(**raw.get("training", {}).get("loss_weights", {}))
        tr_dict = {k: v for k, v in raw.get("training", {}).items() if k != "loss_weights"}
        ev = raw.get("evaluation", {})
        return cls(
            experiment_name=raw.get("experiment_name", "bc_fedpinn"),
            architecture=raw.get("architecture", "pinn_compact"),
            hidden_dim=int(raw.get("hidden_dim", 64)),
            segment_len=int(raw.get("segment_len", 1250)),
            data=DataConfig(**raw.get("data", {})),
            training=TrainingConfig(**tr_dict, loss_weights=lw),
            gate=GateConfig(**raw.get("gate", {})),
            seeds=list(ev.get("seeds", ev.get("diagnostic_seeds", [0]))),
            output_dir=str(ev.get("output_dir", "results/runs/default")),
        )
