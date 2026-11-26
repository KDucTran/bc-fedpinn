#!/usr/bin/env python3
"""Reproduce Regime B (PINN-DualHead, 293,767 params): Table 6 & Window-Breakdown Diagnostic."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Dict

import numpy as np
import torch

from bc_fedpinn.attacks import build_byzantine_site_loaders
from bc_fedpinn.blockchain_io import MockBlockchain
from bc_fedpinn.config import ExperimentConfig, set_deterministic_seed
from bc_fedpinn.data_loader import build_torch_dataset_and_loader, load_subset_file, pooled_signal_stats, split_by_subject
from bc_fedpinn.models import CompositeLoss, build_model
from bc_fedpinn.schedules import AcceptedOnlySchedule, AllSubmissionsSchedule, ConstantSchedule, aami_strict, byzantine_detection_strict, warmup_loose
from bc_fedpinn.stats import aggregate_runs, detection_advantage
from bc_fedpinn.trainer import ByzantineAwareTrainer, validate_model


def _run_dualhead_condition(
    cfg: ExperimentConfig,
    pieces,
    p_st: tuple,
    e_st: tuple,
    ref_loader,
    attack: str,
    sched_fn: Callable,
    rounds: int,
    seed: int,
    device: str,
) -> Dict[str, object]:
    set_deterministic_seed(seed)
    loaders, hooks = build_byzantine_site_loaders(
        pieces, [4], attack, cfg.training.batch_size, p_st, e_st, seed=seed
    )
    bc = MockBlockchain(warmup_loose())
    trainer = ByzantineAwareTrainer(
        site_loaders=loaders, reference_loader=ref_loader, blockchain=bc,
        schedule=sched_fn(), loss_fn=CompositeLoss(cfg.training.loss_weights, cfg.architecture, True),
        architecture=cfg.architecture, hidden_dim=cfg.hidden_dim, device=device,
        use_gate=True, use_onecycle=cfg.training.use_onecycle, use_amp=cfg.training.use_amp,
        weight_decay=cfg.training.weight_decay, attack_hooks=hooks,
    )
    t0 = time.time()
    final_state = trainer.run(rounds, cfg.training.local_epochs, cfg.training.lr)
    model = build_model(cfg.architecture, cfg.hidden_dim)
    model.load_state_dict(final_state)
    rep = validate_model(model, ref_loader, aami_strict(), device=device, use_amp=cfg.training.use_amp)
    ar, cr, adv = detection_advantage(bc.audit_trail(), ["Site-5"])
    return {
        "seed": seed,
        "mae_sbp": rep.mae_sbp,
        "mae_dbp": rep.mae_dbp,
        "phys_residual": rep.phys_residual,
        "atk_rej_rate": ar,
        "clean_rej_rate": cr,
        "detection_advantage": adv,
        "thresholds_per_round": [
            {"round": r["round"], "phys_cap": r["thresholds"]["phys"], "mae_cap": r["thresholds"]["mae_sbp"]}  # type: ignore[index]
            for r in trainer.history
        ],
        "elapsed_sec": time.time() - t0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/regime_b_pinn_dualhead.yaml")
    parser.add_argument("--mode", default="all_submissions", choices=["all_submissions", "accepted_only_diagnostic"])
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    rounds = args.rounds or cfg.training.rounds
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_raw = load_subset_file(cfg.data.train_mat)
    pieces = split_by_subject(train_raw, n_sites=cfg.data.n_sites, max_segs_per_site=cfg.data.segs_per_site, seed=0)
    p_st, e_st = pooled_signal_stats(pieces, 0), pooled_signal_stats(pieces, 1)
    ref_raw = load_subset_file(cfg.data.ref_mat)
    _, ref_loader = build_torch_dataset_and_loader(
        ref_raw, batch_size=cfg.training.batch_size, shuffle=False, ppg_stats=p_st, ecg_stats=e_st
    )

    static_fn = lambda: ConstantSchedule(byzantine_detection_strict(cfg.gate.static_phys_cap, cfg.gate.static_mae_cap))
    if args.mode == "all_submissions":
        rob_fn = lambda: AllSubmissionsSchedule(warmup_loose(), cfg.gate.k_mad, cfg.gate.k_mad, cfg.gate.window_rounds)
        out = {}
        for attack in ("sign_flip", "label_flip"):
            out[f"constant_{attack}"] = _run_dualhead_condition(cfg, pieces, p_st, e_st, ref_loader, attack, static_fn, rounds, 0, dev)
            out[f"robust_{attack}"] = _run_dualhead_condition(cfg, pieces, p_st, e_st, ref_loader, attack, rob_fn, rounds, 0, dev)
            r = out[f"robust_{attack}"]
            print(f"[{rounds}r All-Submissions | {attack}] MAE_SBP={r['mae_sbp']:.2f} Adv={float(r['detection_advantage'])*100:+.1f} pp")
        (out_dir / f"regime_b_{rounds}r_all_submissions.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    else:
        acc_fn = lambda: AcceptedOnlySchedule(warmup_loose(), k=cfg.gate.k_mad, window_submissions=cfg.gate.window_size)
        diag = {}
        for attack in ("sign_flip", "label_flip"):
            runs = [_run_dualhead_condition(cfg, pieces, p_st, e_st, ref_loader, attack, acc_fn, 20, s, dev) for s in cfg.seeds]
            diag[attack] = {
                "mae_sbp": aggregate_runs(runs, "mae_sbp"),
                "adv": aggregate_runs(runs, "detection_advantage"),
            }
            print(f"[20r Accepted-Only W=5 | {attack}] Mean Adv={diag[attack]['adv']['mean']*100:+.1f} pp")
        (out_dir / "regime_b_accepted_only_diagnostic.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
