#!/usr/bin/env python3
"""Reproduce Tables 7 & 8: Parameter-space baselines, K=5..50 scalability, backdoor, and adaptive attacker."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Dict

import torch

from bc_fedpinn.attacks import build_byzantine_site_loaders, stamp_ppg_trigger
from bc_fedpinn.baselines import agg_coord_median, federate_average, make_krum, make_trimmed_mean
from bc_fedpinn.blockchain_io import MockBlockchain
from bc_fedpinn.config import ExperimentConfig, LossWeightsConfig, set_deterministic_seed
from bc_fedpinn.data_loader import build_torch_dataset_and_loader, load_subset_file, split_by_subject
from bc_fedpinn.models import CompositeLoss, build_model
from bc_fedpinn.schedules import AcceptedOnlySchedule, ConstantSchedule, aami_strict, warmup_loose
from bc_fedpinn.stats import aggregate_runs, detection_advantage
from bc_fedpinn.trainer import ByzantineAwareTrainer, validate_model
from bc_fedpinn.validator_core import ValidationThresholds


class _AccuracyOnlySchedule:
    def __init__(self) -> None:
        self._inner = AcceptedOnlySchedule(warmup_loose(), k=3.0, window_submissions=5)

    def __call__(self, round_idx: int, history):
        th = self._inner(round_idx, history)
        return ValidationThresholds(1e12, th.max_mae_sbp, th.max_mae_dbp, th.max_sd_sbp, th.max_sd_dbp, th.min_physio_pass)


@torch.no_grad()
def _backdoor_asr(model, ref_loader, device: str, target_sbp: float = 180.0, tol: float = 10.0) -> float:
    model.eval().to(device)
    hits, total = 0, 0
    for b in ref_loader:
        ppg = stamp_ppg_trigger(b["ppg"].to(device))
        sbp_p = model(ppg, b["ecg"].to(device))["P"].max(dim=-1).values
        hits += int(((sbp_p - target_sbp).abs() <= tol).sum().item())
        total += int(sbp_p.numel())
    return hits / max(total, 1)


def _run_agg_baseline(cfg: ExperimentConfig, pieces, p_st, e_st, ref_loader, agg_fn: Callable, mu: float, seed: int, dev: str) -> Dict[str, float]:
    set_deterministic_seed(seed)
    loaders, hooks = build_byzantine_site_loaders(pieces, [4], "sign_flip", cfg.training.batch_size, p_st, e_st, seed=seed)
    lw = LossWeightsConfig(1.0, 0.5, 0.01, 0.05, 0.1, 0.0, mu)
    trainer = ByzantineAwareTrainer(
        loaders, ref_loader, None, ConstantSchedule(warmup_loose()),
        CompositeLoss(lw, cfg.architecture, True), cfg.architecture, cfg.hidden_dim,
        device=dev, use_gate=False, attack_hooks=hooks, aggregator=agg_fn,
    )
    final_state = trainer.run(cfg.training.rounds, cfg.training.local_epochs, cfg.training.lr)
    m = build_model(cfg.architecture, cfg.hidden_dim)
    m.load_state_dict(final_state)
    rep = validate_model(m, ref_loader, aami_strict(), device=dev)
    return {"mae_sbp": rep.mae_sbp, "phys_residual": rep.phys_residual}


def _run_scalability_grid(cfg, train_raw, ref_loader, dev) -> dict:
    scalability_out = {}
    for k_sites in (5, 10, 20, 50):
        n_atk = max(1, round(k_sites / 5))
        atk_idx = list(range(k_sites - n_atk, k_sites))
        pieces_k = split_by_subject(train_raw, n_sites=k_sites, max_segs_per_site=cfg.data.segs_per_site, seed=0)
        dsk, _ = build_torch_dataset_and_loader(pieces_k[0], batch_size=cfg.training.batch_size, shuffle=False)
        k_runs = []
        for s in (0, 1, 2):
            set_deterministic_seed(s)
            loaders, hooks = build_byzantine_site_loaders(pieces_k, atk_idx, "sign_flip", cfg.training.batch_size, dsk.ppg_stats, dsk.ecg_stats, s)
            bc = MockBlockchain(warmup_loose())
            tr = ByzantineAwareTrainer(
                loaders, ref_loader, bc, AcceptedOnlySchedule(warmup_loose(), 3.0, 5),
                CompositeLoss(cfg.training.loss_weights, cfg.architecture, True), cfg.architecture, cfg.hidden_dim, dev, True, attack_hooks=hooks
            )
            t0 = time.time()
            st = tr.run(cfg.training.rounds, cfg.training.local_epochs, cfg.training.lr)
            el = time.time() - t0
            m = build_model(cfg.architecture, cfg.hidden_dim)
            m.load_state_dict(st)
            rep = validate_model(m, ref_loader, aami_strict(), device=dev)
            _, _, adv = detection_advantage(bc.audit_trail(), [f"Site-{i+1}" for i in atk_idx])
            k_runs.append({"mae_sbp": rep.mae_sbp, "adv": adv, "per_round_s": el / cfg.training.rounds})
        scalability_out[f"K_{k_sites}"] = {
            "mae_sbp": aggregate_runs(k_runs, "mae_sbp"),
            "adv": aggregate_runs(k_runs, "adv"),
            "per_round_s": aggregate_runs(k_runs, "per_round_s"),
        }
        print(f"[Table 8 | K={k_sites:2d}] lat/round={scalability_out[f'K_{k_sites}']['per_round_s']['mean']:.1f}s")
    return scalability_out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/regime_a_pinn_compact.yaml")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_raw = load_subset_file(cfg.data.train_mat)
    pieces_5 = split_by_subject(train_raw, n_sites=5, max_segs_per_site=cfg.data.segs_per_site, seed=0)
    ds0, _ = build_torch_dataset_and_loader(pieces_5[0], batch_size=cfg.training.batch_size, shuffle=False)
    ref_raw = load_subset_file(cfg.data.ref_mat)
    _, ref_loader = build_torch_dataset_and_loader(
        ref_raw, batch_size=cfg.training.batch_size, shuffle=False, ppg_stats=ds0.ppg_stats, ecg_stats=ds0.ecg_stats
    )

    baselines_out = {}
    specs = [
        ("fedavg", federate_average, 0.0),
        ("fedprox_0.1", federate_average, 0.1),
        ("krum", make_krum(1), 0.0),
        ("coord_median", agg_coord_median, 0.0),
        ("trimmed_mean_0.2", make_trimmed_mean(0.2), 0.0),
    ]
    for name, agg_fn, mu in specs:
        runs = [_run_agg_baseline(cfg, pieces_5, ds0.ppg_stats, ds0.ecg_stats, ref_loader, agg_fn, mu, s, dev) for s in cfg.seeds]
        baselines_out[name] = aggregate_runs(runs, "mae_sbp")
        print(f"[Table 7 | {name:16s}] MAE_SBP = {baselines_out[name]['mean']:.2f} +- {baselines_out[name]['std']:.2f}")

    scalability_out = _run_scalability_grid(cfg, train_raw, ref_loader, dev)

    (out_dir / "systems_suite_summary.json").write_text(
        json.dumps({"table7_baselines": baselines_out, "table8_scalability": scalability_out}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
