"""Local client optimizer, reference-cohort validator, and synchronous BC-FedPINN trainer."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from .baselines import federate_average
from .blockchain_io import MockBlockchain
from .config import DBP_MAX, DBP_MIN, SBP_MAX, SBP_MIN
from .models import CompositeLoss, build_model, loss_physics
from .validator_core import ValidationReport, ValidationThresholds, evaluate_gate_predicates


@torch.no_grad()
def validate_model(
    model: nn.Module,
    reference_loader,
    thresholds: ValidationThresholds,
    device: str = "cpu",
    use_amp: Optional[bool] = None,
) -> ValidationReport:
    """Evaluate candidate weights on fixed reference cohort D_ref in fp32 residual precision."""
    dev = torch.device(device)
    model.eval().to(dev)
    amp_flag = (dev.type == "cuda" and torch.cuda.is_available()) if use_amp is None else use_amp

    phys_list, sbp_errs, dbp_errs, physio_oks = [], [], [], []
    for batch in reference_loader:
        ppg = batch["ppg"].to(dev, non_blocking=True)
        ecg = batch["ecg"].to(dev, non_blocking=True)
        sbp_t = batch["sbp"].to(dev, non_blocking=True)
        dbp_t = batch["dbp"].to(dev, non_blocking=True)

        with torch.amp.autocast(device_type=dev.type, enabled=amp_flag):
            out = model(ppg, ecg)

        p_wave, q_wave = out["P"].float(), out["Q"].float()
        phys_list.append(loss_physics(p_wave, q_wave, out["Rc"].float(), out["Rp"].float(), out["C"].float()).item())
        sbp_p = out["sbp"].float() if "sbp" in out else p_wave.max(dim=-1).values
        dbp_p = out["dbp"].float() if "dbp" in out else p_wave.min(dim=-1).values

        sbp_errs.append((sbp_p - sbp_t).detach().cpu().numpy())
        dbp_errs.append((dbp_p - dbp_t).detach().cpu().numpy())
        ok = (sbp_p >= SBP_MIN) & (sbp_p <= SBP_MAX) & (dbp_p >= DBP_MIN) & (dbp_p <= DBP_MAX)
        physio_oks.append(ok.detach().cpu().numpy())

    phys = float(np.mean(phys_list))
    s_err = np.concatenate(sbp_errs)
    d_err = np.concatenate(dbp_errs)
    mae_s, mae_d = float(np.mean(np.abs(s_err))), float(np.mean(np.abs(d_err)))
    sd_s, sd_d = float(np.std(s_err)), float(np.std(d_err))
    p_pass = float(np.mean(np.concatenate(physio_oks)))

    accepted, code, reason = evaluate_gate_predicates(phys, mae_s, mae_d, sd_s, sd_d, p_pass, thresholds)
    return ValidationReport(accepted, phys, mae_s, mae_d, sd_s, sd_d, p_pass, reason, code)


def train_local_site(
    model: nn.Module,
    loader,
    loss_fn: CompositeLoss,
    global_state: Optional[Dict[str, torch.Tensor]],
    epochs: int = 2,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    device: str = "cpu",
    use_onecycle: bool = False,
    use_amp: bool = False,
) -> Dict[str, torch.Tensor]:
    """Execute local hospital optimization and return CPU state_dict."""
    dev = torch.device(device)
    model = model.to(dev).train()
    betas = (0.9, 0.99) if use_onecycle else (0.9, 0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas)
    scheduler = (
        torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, epochs=max(epochs, 1), steps_per_epoch=max(len(loader), 1),
            pct_start=0.25, div_factor=10.0, final_div_factor=30.0,
        )
        if use_onecycle
        else None
    )
    anchor_dev = {k: v.to(dev, non_blocking=True) for k, v in global_state.items()} if global_state else None
    amp_active = bool(use_amp and dev.type == "cuda" and torch.cuda.is_available())
    scaler = torch.amp.GradScaler("cuda", enabled=amp_active)

    for _ in range(epochs):
        for raw_b in loader:
            b = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in raw_b.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, enabled=amp_active):
                out = model(b["ppg"], b["ecg"])
            out_fp32 = {k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()}
            loss, _ = loss_fn(model, b, out_fp32, anchor_dev)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scheduler is not None and ((not amp_active) or scaler.get_scale() >= old_scale):
                scheduler.step()

    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


class ByzantineAwareTrainer:
    """Unified synchronous federated orchestrator supporting gated and baseline aggregators."""

    def __init__(
        self,
        site_loaders: Dict[str, object],
        reference_loader,
        blockchain: Optional[MockBlockchain],
        schedule: Callable,
        loss_fn: CompositeLoss,
        architecture: str = "pinn_compact",
        hidden_dim: Optional[int] = None,
        device: str = "cpu",
        use_gate: bool = True,
        use_onecycle: bool = False,
        use_amp: bool = False,
        weight_decay: float = 1e-5,
        attack_hooks: Optional[Dict[str, Callable]] = None,
        aggregator: Callable = federate_average,
    ):
        self.sites = site_loaders
        self.ref_loader = reference_loader
        self.bc = blockchain
        self.schedule = schedule
        self.loss_fn = loss_fn
        self.arch = architecture
        self.hidden_dim = hidden_dim
        self.device = device
        self.use_gate = use_gate
        self.use_onecycle = use_onecycle
        self.use_amp = use_amp
        self.weight_decay = weight_decay
        self.attack_hooks = attack_hooks or {}
        self.aggregator = aggregator
        self.global_model = build_model(architecture, hidden_dim).to(device)
        self.history: List[Dict[str, object]] = []

    def _run_single_site(
        self,
        site_id: str,
        loader,
        global_state: Dict[str, torch.Tensor],
        th: ValidationThresholds,
        local_epochs: int,
        lr: float,
    ) -> tuple:
        local_model = build_model(self.arch, self.hidden_dim)
        local_model.load_state_dict(global_state)
        local_state = train_local_site(
            local_model, loader, self.loss_fn, global_state,
            epochs=local_epochs, lr=lr, weight_decay=self.weight_decay,
            device=self.device, use_onecycle=self.use_onecycle, use_amp=self.use_amp,
        )
        if site_id in self.attack_hooks:
            local_state = self.attack_hooks[site_id](local_state, global_state)
        local_model.load_state_dict(local_state)
        report = validate_model(local_model, self.ref_loader, th, device=self.device, use_amp=self.use_amp)
        cid = self.bc.validate_and_store(site_id, local_state, report) if (self.use_gate and self.bc) else "ungated"
        accepted = (cid is not None) if (self.use_gate and self.bc) else True
        return local_state, report, accepted, cid

    def run(self, rounds: int, local_epochs: int = 2, lr: float = 1e-3, verbose: bool = False) -> Dict[str, torch.Tensor]:
        for r in range(rounds):
            th = self.schedule(r, self.history)
            if self.use_gate and self.bc is not None:
                self.bc.thresholds = th
                self.bc.set_round(r)

            global_state = {k: v.detach().cpu() for k, v in self.global_model.state_dict().items()}
            acc_states: List[Dict[str, torch.Tensor]] = []
            acc_weights: List[float] = []
            sites_log: Dict[str, Dict[str, object]] = {}

            for site_id, loader in self.sites.items():
                l_state, rep, accepted, cid = self._run_single_site(site_id, loader, global_state, th, local_epochs, lr)
                if accepted:
                    acc_states.append(l_state)
                    acc_weights.append(float(len(loader.dataset)))
                sites_log[site_id] = {
                    "accepted": accepted,
                    "cid": cid,
                    "mae_sbp": rep.mae_sbp,
                    "mae_dbp": rep.mae_dbp,
                    "sd_sbp": rep.sd_sbp,
                    "sd_dbp": rep.sd_dbp,
                    "phys_residual": rep.phys_residual,
                    "reason": rep.reject_reason,
                }
                if verbose:
                    print(f"  [R{r:02d} {site_id}] {'ACC' if accepted else 'REJ'} MAE={rep.mae_sbp:.2f} Phys={rep.phys_residual:.2f}")

            if acc_states:
                self.global_model.load_state_dict(self.aggregator(acc_states, acc_weights))
            self.history.append({
                "round": r,
                "thresholds": {"mae_sbp": th.max_mae_sbp, "mae_dbp": th.max_mae_dbp, "phys": th.max_phys_residual},
                "sites": sites_log,
            })

        return {k: v.detach().cpu() for k, v in self.global_model.state_dict().items()}
