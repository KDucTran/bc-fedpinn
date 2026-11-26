#!/usr/bin/env python3
"""Reproduce Regime A (PINN-Compact, 89,637 params): Tables 3, 4, and 5 of the manuscript."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np
import torch

from bc_fedpinn.attacks import build_byzantine_site_loaders
from bc_fedpinn.blockchain_io import MockBlockchain
from bc_fedpinn.config import ExperimentConfig, set_deterministic_seed
from bc_fedpinn.data_loader import build_torch_dataset_and_loader, load_subset_file, split_by_subject
from bc_fedpinn.models import CompositeLoss, build_model
from bc_fedpinn.schedules import AcceptedOnlySchedule, ConstantSchedule, aami_strict, byzantine_detection_strict, warmup_loose
from bc_fedpinn.stats import aggregate_runs, detection_advantage, paired_diff_ci
from bc_fedpinn.trainer import ByzantineAwareTrainer, validate_model


def _prepare_data(cfg: ExperimentConfig):
    train_raw = load_subset_file(cfg.data.train_mat)
    pieces = split_by_subject(train_raw, n_sites=cfg.data.n_sites, max_segs_per_site=cfg.data.segs_per_site, seed=0)
    ds0, _ = build_torch_dataset_and_loader(pieces[0], batch_size=cfg.training.batch_size, shuffle=False)
    ref_raw = load_subset_file(cfg.data.ref_mat)
    rng = np.random.default_rng(0)
    if len(ref_raw["sbp"]) > cfg.data.max_ref_segments:
        idx = rng.choice(len(ref_raw["sbp"]), size=cfg.data.max_ref_segments, replace=False)
        ref_raw = {k: v[idx] for k, v in ref_raw.items()}
    _, ref_loader = build_torch_dataset_and_loader(
        ref_raw, batch_size=cfg.training.batch_size, shuffle=False,
        ppg_stats=ds0.ppg_stats, ecg_stats=ds0.ecg_stats,
    )
    return train_raw, pieces, ds0.ppg_stats, ds0.ecg_stats, ref_raw, ref_loader


def _run_trial(
    cfg: ExperimentConfig,
    pieces: Sequence[Dict[str, np.ndarray]],
    ppg_stats: tuple,
    ecg_stats: tuple,
    ref_loader,
    attack_type: str,
    attacker_indices: Sequence[int],
    schedule_fn: Callable,
    seed: int,
    device: str,
    use_gate: bool = True,
    use_physics: bool = True,
) -> Dict[str, float]:
    set_deterministic_seed(seed)
    loaders, hooks = build_byzantine_site_loaders(
        pieces, attacker_indices, attack_type, cfg.training.batch_size, ppg_stats, ecg_stats, seed=seed
    )
    bc = MockBlockchain(warmup_loose())
    trainer = ByzantineAwareTrainer(
        site_loaders=loaders, reference_loader=ref_loader, blockchain=bc,
        schedule=schedule_fn(), loss_fn=CompositeLoss(cfg.training.loss_weights, cfg.architecture, use_physics),
        architecture=cfg.architecture, hidden_dim=cfg.hidden_dim, device=device,
        use_gate=use_gate, weight_decay=cfg.training.weight_decay, attack_hooks=hooks,
    )
    t0 = time.time()
    final_state = trainer.run(cfg.training.rounds, cfg.training.local_epochs, cfg.training.lr)
    model = build_model(cfg.architecture, cfg.hidden_dim)
    model.load_state_dict(final_state)
    rep = validate_model(model, ref_loader, aami_strict(), device=device)
    atk_names = [f"Site-{i + 1}" for i in attacker_indices]
    ar, cr, adv = detection_advantage(bc.audit_trail(), atk_names) if use_gate else (0.0, 0.0, 0.0)
    final_cap = float(trainer.history[-1]["thresholds"]["mae_sbp"]) if trainer.history else float("nan")
    return {
        "seed": float(seed),
        "mae_sbp": rep.mae_sbp,
        "mae_dbp": rep.mae_dbp,
        "phys_residual": rep.phys_residual,
        "atk_rej_rate": ar,
        "clean_rej_rate": cr,
        "detection_advantage": adv,
        "final_cap": final_cap,
        "elapsed_sec": time.time() - t0,
    }


def _run_sweeps_and_ablations(cfg, pieces, p_st, e_st, ref_loader, robust_fn, seeds, dev) -> tuple:
    runs_f15 = [
        _run_trial(cfg, pieces, p_st, e_st, ref_loader, "sign_flip", [site], robust_fn, s, dev)
        for site in range(5) for s in seeds
    ]
    runs_f25 = [
        _run_trial(cfg, pieces, p_st, e_st, ref_loader, "sign_flip", list(pair), robust_fn, s, dev)
        for pair in ((3, 4), (0, 1), (1, 3)) for s in seeds
    ]
    tab4 = {"f_1_5": aggregate_runs(runs_f15, "detection_advantage"), "f_2_5": aggregate_runs(runs_f25, "detection_advantage")}
    tab5 = {}
    for k_val in (2, 3, 4):
        k_fn = lambda kv=k_val: AcceptedOnlySchedule(warmup_loose(), k=float(kv), window_submissions=cfg.gate.window_size)
        k_runs = [_run_trial(cfg, pieces, p_st, e_st, ref_loader, "sign_flip", [4], k_fn, s, dev) for s in seeds]
        tab5[f"k_{k_val}"] = {
            "final_cap": aggregate_runs(k_runs, "final_cap"),
            "mae_sbp": aggregate_runs(k_runs, "mae_sbp"),
            "adv": aggregate_runs(k_runs, "detection_advantage"),
        }
    return tab4, tab5


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/regime_a_pinn_compact.yaml")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Override seed list (e.g. --seeds 0 1)")
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    seeds = args.seeds if args.seeds is not None else cfg.seeds
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_raw, pieces, p_st, e_st, ref_raw, ref_loader = _prepare_data(cfg)
    const_mae = float(np.mean(np.abs(ref_raw["sbp"] - float(np.mean(train_raw["sbp"])))))
    print(f"Constant train-mean baseline MAE_SBP = {const_mae:.2f} mmHg")

    static_fn = lambda: ConstantSchedule(byzantine_detection_strict(cfg.gate.static_phys_cap, cfg.gate.static_mae_cap))
    robust_fn = lambda: AcceptedOnlySchedule(warmup_loose(), k=cfg.gate.k_mad, window_submissions=cfg.gate.window_size)

    summary: Dict[str, object] = {"constant_baseline_mae_sbp": const_mae, "table3": {}, "table4": {}, "table5": {}}
    for attack in ("sign_flip", "label_flip"):
        runs_fedavg = [_run_trial(cfg, pieces, p_st, e_st, ref_loader, attack, [4], static_fn, s, dev, False, False) for s in seeds]
        runs_pinn = [_run_trial(cfg, pieces, p_st, e_st, ref_loader, attack, [4], static_fn, s, dev, False, True) for s in seeds]
        runs_stat = [_run_trial(cfg, pieces, p_st, e_st, ref_loader, attack, [4], static_fn, s, dev, True, True) for s in seeds]
        runs_rob = [_run_trial(cfg, pieces, p_st, e_st, ref_loader, attack, [4], robust_fn, s, dev, True, True) for s in seeds]
        diff_m, diff_lo, diff_hi = paired_diff_ci(
            [r["detection_advantage"] * 100 for r in runs_rob],
            [r["detection_advantage"] * 100 for r in runs_stat],
        )
        summary["table3"][attack] = {
            "fedavg": aggregate_runs(runs_fedavg, "mae_sbp"),
            "fedavg_pinn": aggregate_runs(runs_pinn, "mae_sbp"),
            "static_adv": aggregate_runs(runs_stat, "detection_advantage"),
            "robust_adv": aggregate_runs(runs_rob, "detection_advantage"),
            "paired_diff_pp": {"mean": diff_m, "ci_lo": diff_lo, "ci_hi": diff_hi},
        }
        print(f"[Table 3 | {attack}] Robust Adv = {summary['table3'][attack]['robust_adv']['mean']*100:+.1f} pp (paired diff {diff_m:+.1f} pp [{diff_lo:+.1f}, {diff_hi:+.1f}])")

    summary['table4'], summary['table5'] = _run_sweeps_and_ablations(cfg, pieces, p_st, e_st, ref_loader, robust_fn, seeds, dev)

    out_file = out_dir / "regime_a_summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Regime A multi-seed summary to {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
