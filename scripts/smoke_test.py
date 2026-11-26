#!/usr/bin/env python3
"""Fast end-to-end synthetic smoke test verifying both PINN-Compact and PINN-DualHead pipelines."""
from __future__ import annotations

import argparse
import sys

from bc_fedpinn.config import LossWeightsConfig, set_deterministic_seed
from bc_fedpinn.data_loader import generate_synthetic_pulsedb, pooled_signal_stats, split_by_subject
from bc_fedpinn.schedules import AcceptedOnlySchedule, AllSubmissionsSchedule, warmup_loose
from bc_fedpinn.stats import detection_advantage
from bc_fedpinn.validator_core import ValidationThresholds


def _run_arch_smoke(arch: str, rounds: int, n_sites: int, seed: int, device: str) -> None:
    from bc_fedpinn.attacks import build_byzantine_site_loaders
    from bc_fedpinn.blockchain_io import MockBlockchain
    from bc_fedpinn.data_loader import build_torch_dataset_and_loader
    from bc_fedpinn.models import CompositeLoss, build_model
    from bc_fedpinn.trainer import ByzantineAwareTrainer, validate_model

    set_deterministic_seed(seed)
    synth_train = generate_synthetic_pulsedb(n_subjects=n_sites * 6, segs_per_subject=6, seed=seed)
    synth_ref = generate_synthetic_pulsedb(n_subjects=10, segs_per_subject=4, seed=seed + 99)
    pieces = split_by_subject(synth_train, n_sites=n_sites, seed=seed)
    p_stats = pooled_signal_stats(pieces, channel=0)
    e_stats = pooled_signal_stats(pieces, channel=1)
    _, ref_loader = build_torch_dataset_and_loader(
        synth_ref, batch_size=16, shuffle=False, ppg_stats=p_stats, ecg_stats=e_stats
    )
    loaders, hooks = build_byzantine_site_loaders(
        pieces, attacker_indices=[n_sites - 1], attack_type="sign_flip",
        batch_size=16, ppg_stats=p_stats, ecg_stats=e_stats, seed=seed,
    )
    sched = (
        AcceptedOnlySchedule(warmup_loose(), k=3.0, window_submissions=n_sites)
        if arch == "pinn_compact"
        else AllSubmissionsSchedule(warmup_loose(), k_phys=3.0, k_mae=3.0, window_rounds=3)
    )
    lw = LossWeightsConfig() if arch == "pinn_compact" else LossWeightsConfig(0.15, 4.0, 0.005, 0.01, 0.05, 0.50, 5e-5)
    bc = MockBlockchain(warmup_loose())
    model_probe = build_model(arch)
    n_params = sum(p.numel() for p in model_probe.parameters())

    trainer = ByzantineAwareTrainer(
        site_loaders=loaders, reference_loader=ref_loader, blockchain=bc,
        schedule=sched, loss_fn=CompositeLoss(lw, architecture=arch, use_physics=True),
        architecture=arch, device=device, use_gate=True,
        use_onecycle=(arch == "pinn_dualhead"), attack_hooks=hooks,
    )
    final_state = trainer.run(rounds=rounds, local_epochs=1, lr=1e-3, verbose=False)
    model_probe.load_state_dict(final_state)
    rep = validate_model(model_probe, ref_loader, ValidationThresholds(5, 5, 5, 8, 8, 0.98), device=device)
    ar, cr, adv = detection_advantage(bc.audit_trail(), [f"Site-{n_sites}"])
    print(
        f"[OK] {arch:12s} | params={n_params:7,d} | MAE_SBP={rep.mae_sbp:6.2f} mmHg | "
        f"Phys={rep.phys_residual:8.2f} | AtkRej={ar*100:5.1f}% | CleanRej={cr*100:5.1f}% | Adv={adv*100:+5.1f} pp"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--sites", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    try:
        import torch
    except ImportError:
        print("PyTorch is not installed in this environment. Install requirements.txt to run neural smoke tests.")
        return 0

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"Running BC-FedPINN synthetic smoke test on device='{dev}'...")
    _run_arch_smoke("pinn_compact", args.rounds, args.sites, args.seed, dev)
    _run_arch_smoke("pinn_dualhead", args.rounds, args.sites, args.seed, dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
