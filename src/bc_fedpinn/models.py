"""PINN-Compact (89,637 params) and PINN-DualHead (293,767 params) Windkessel PINN architectures."""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DBP_MAX, DBP_MIN, DT, SBP_MAX, SBP_MIN, SEGMENT_LEN_SAMPLES, LossWeightsConfig


def _logit(p: float) -> float:
    clamped = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(clamped / (1.0 - clamped))


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 7, stride: int = 1):
        super().__init__()
        groups = 8 if c_out % 8 == 0 else 1
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size=k, stride=stride, padding=k // 2),
            nn.GroupNorm(groups, c_out),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class WindkesselPINNCompact(nn.Module):
    """Regime A Compact Waveform PINN (PINN-Compact): 89,637 exact trainable parameters."""

    def __init__(self, hidden_dim: int = 64, segment_len: int = SEGMENT_LEN_SAMPLES):
        super().__init__()
        self.segment_len = segment_len
        self.encoder = nn.Sequential(
            ConvBlock(2, 32, k=7, stride=2),
            ConvBlock(32, 64, k=5, stride=2),
            ConvBlock(64, hidden_dim, k=5, stride=2),
            ConvBlock(hidden_dim, hidden_dim, k=3, stride=1),
        )
        self.param_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 3),
        )
        self.dec_P = nn.Sequential(
            nn.ConvTranspose1d(hidden_dim, 32, kernel_size=8, stride=8),
            ConvBlock(32, 32, k=5),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        self.dec_Q = nn.Sequential(
            nn.ConvTranspose1d(hidden_dim, 32, kernel_size=8, stride=8),
            ConvBlock(32, 32, k=5),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        nn.init.constant_(self.dec_P[-1].bias, 90.0)
        nn.init.constant_(self.dec_Q[-1].bias, 0.0)

    def forward(self, ppg: torch.Tensor, ecg: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.encoder(torch.stack([ppg, ecg], dim=1))
        params = self.param_head(z)
        rc = params[:, 0].exp().clamp(min=1e-3, max=1.0)
        rp = params[:, 1].exp().clamp(min=0.1, max=5.0)
        comp = params[:, 2].exp().clamp(min=0.5, max=4.0)
        p_wave = self.dec_P(z).squeeze(1)
        q_wave = self.dec_Q(z).squeeze(1)
        if p_wave.shape[1] != self.segment_len:
            p_wave = F.interpolate(p_wave.unsqueeze(1), size=self.segment_len, mode="linear", align_corners=False).squeeze(1)
            q_wave = F.interpolate(q_wave.unsqueeze(1), size=self.segment_len, mode="linear", align_corners=False).squeeze(1)
        return {"P": p_wave, "Q": q_wave, "Rc": rc, "Rp": rp, "C": comp}


class WindkesselPINNDualHead(nn.Module):
    """Regime B Dual-Head Clinical PINN (PINN-DualHead): 293,767 exact trainable parameters."""

    def __init__(self, hidden_dim: int = 96, segment_len: int = SEGMENT_LEN_SAMPLES):
        super().__init__()
        self.segment_len = segment_len
        self.encoder = nn.Sequential(
            ConvBlock(2, 32, k=9, stride=2),
            ConvBlock(32, 64, k=7, stride=2),
            ConvBlock(64, hidden_dim, k=5, stride=2),
            ConvBlock(hidden_dim, hidden_dim, k=3, stride=1),
            ConvBlock(hidden_dim, hidden_dim, k=3, stride=1),
        )
        self.param_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )
        self.bp_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, 128),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        self.dec_P = nn.Sequential(
            nn.ConvTranspose1d(hidden_dim, 64, kernel_size=8, stride=8),
            ConvBlock(64, 64, k=5),
            nn.Conv1d(64, 1, kernel_size=1),
        )
        self.dec_Q = nn.Sequential(
            nn.ConvTranspose1d(hidden_dim, 64, kernel_size=8, stride=8),
            ConvBlock(64, 64, k=5),
            nn.Conv1d(64, 1, kernel_size=1),
        )
        nn.init.constant_(self.dec_P[-1].bias, 90.0)
        nn.init.constant_(self.dec_Q[-1].bias, 0.0)
        nn.init.constant_(self.bp_head[-1].bias[0], _logit((62.9 - 40.0) / 90.0))
        nn.init.constant_(self.bp_head[-1].bias[1], _logit(((115.6 - 62.9) - 15.0) / 85.0))

    def forward(self, ppg: torch.Tensor, ecg: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.encoder(torch.stack([ppg, ecg], dim=1))
        params = self.param_head(z)
        rc = params[:, 0].exp().clamp(min=1e-3, max=1.0)
        rp = params[:, 1].exp().clamp(min=0.1, max=5.0)
        comp = params[:, 2].exp().clamp(min=0.5, max=4.0)
        p_wave = self.dec_P(z).squeeze(1)
        q_wave = self.dec_Q(z).squeeze(1)
        if p_wave.shape[1] != self.segment_len:
            p_wave = F.interpolate(p_wave.unsqueeze(1), size=self.segment_len, mode="linear", align_corners=False).squeeze(1)
            q_wave = F.interpolate(q_wave.unsqueeze(1), size=self.segment_len, mode="linear", align_corners=False).squeeze(1)
        pooled = torch.cat([z.mean(dim=-1), z.amax(dim=-1), z.std(dim=-1, unbiased=False)], dim=1)
        raw = self.bp_head(pooled)
        dbp = 40.0 + 90.0 * torch.sigmoid(raw[:, 0])
        sbp = dbp + 15.0 + 85.0 * torch.sigmoid(raw[:, 1])
        return {"P": p_wave, "Q": q_wave, "Rc": rc, "Rp": rp, "C": comp, "sbp": sbp, "dbp": dbp}


def build_model(architecture: str = "pinn_compact", hidden_dim: Optional[int] = None, segment_len: int = SEGMENT_LEN_SAMPLES) -> nn.Module:
    if architecture == "pinn_compact":
        return WindkesselPINNCompact(hidden_dim=hidden_dim or 64, segment_len=segment_len)
    if architecture == "pinn_dualhead":
        return WindkesselPINNDualHead(hidden_dim=hidden_dim or 96, segment_len=segment_len)
    raise ValueError(f"Unknown architecture '{architecture}'. Choose 'pinn_compact' or 'pinn_dualhead'.")


def central_diff(x: torch.Tensor, dt: float = DT) -> torch.Tensor:
    return (x[..., 2:] - x[..., :-2]) / (2.0 * dt)


def soft_peak(x: torch.Tensor, tau: float = 4.0) -> torch.Tensor:
    return (torch.softmax(x / tau, dim=-1) * x).sum(dim=-1)


def soft_trough(x: torch.Tensor, tau: float = 4.0) -> torch.Tensor:
    return (torch.softmax(-x / tau, dim=-1) * x).sum(dim=-1)


def loss_physics(p_wave: torch.Tensor, q_wave: torch.Tensor, rc: torch.Tensor, rp: torch.Tensor, comp: torch.Tensor) -> torch.Tensor:
    dp = central_diff(p_wave)
    dq = central_diff(q_wave)
    p_mid, q_mid = p_wave[..., 1:-1], q_wave[..., 1:-1]
    rc_e, rp_e, c_e = rc.unsqueeze(-1), rp.unsqueeze(-1), comp.unsqueeze(-1)
    rhs = rc_e * dq - p_mid / (rp_e * c_e) + q_mid * (rp_e + rc_e) / (rp_e * c_e)
    return ((dp - rhs) ** 2).mean()


def loss_periodic_bc(p_wave: torch.Tensor, q_wave: torch.Tensor) -> torch.Tensor:
    return ((p_wave[..., 0] - p_wave[..., -1]) ** 2).mean() + 1e-3 * ((q_wave[..., 0] - q_wave[..., -1]) ** 2).mean()


def loss_physio_bounds(sbp: torch.Tensor, dbp: torch.Tensor) -> torch.Tensor:
    return (
        F.relu(sbp - SBP_MAX) ** 2
        + F.relu(SBP_MIN - sbp) ** 2
        + F.relu(dbp - DBP_MAX) ** 2
        + F.relu(DBP_MIN - dbp) ** 2
    ).mean()


def loss_fedprox(model: nn.Module, global_state: Optional[Dict[str, torch.Tensor]], mu: float) -> torch.Tensor:
    dev = next(model.parameters()).device
    if mu <= 0.0 or global_state is None:
        return torch.zeros((), device=dev)
    sq = torch.zeros((), device=dev)
    for name, param in model.named_parameters():
        if name in global_state:
            anchor = global_state[name].to(dev)
            if anchor.shape == param.shape:
                sq = sq + ((param - anchor) ** 2).sum()
    return 0.5 * mu * sq


class CompositeLoss:
    """Unified physics-informed loss supporting both PINN-Compact and PINN-DualHead."""

    def __init__(self, weights: LossWeightsConfig, architecture: str = "pinn_compact", use_physics: bool = True):
        self.w = weights
        self.arch = architecture
        self.use_physics = use_physics

    def __call__(
        self,
        model: nn.Module,
        batch: Dict[str, torch.Tensor],
        out: Dict[str, torch.Tensor],
        global_state: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        p_wave, q_wave = out["P"], out["Q"]
        if self.arch == "pinn_dualhead":
            l_data = F.smooth_l1_loss(p_wave, batch["abp"], beta=8.0)
            sbp_p, dbp_p = out["sbp"], out["dbp"]
            l_sbp = F.smooth_l1_loss(sbp_p, batch["sbp"], beta=5.0) + F.smooth_l1_loss(dbp_p, batch["dbp"], beta=5.0)
            l_peak = F.smooth_l1_loss(soft_peak(p_wave), batch["sbp"], beta=8.0) + F.smooth_l1_loss(soft_trough(p_wave), batch["dbp"], beta=8.0)
        else:
            l_data = F.mse_loss(p_wave, batch["abp"])
            sbp_p, dbp_p = p_wave.max(dim=-1).values, p_wave.min(dim=-1).values
            l_sbp = F.l1_loss(sbp_p, batch["sbp"]) + F.l1_loss(dbp_p, batch["dbp"])
            l_peak = torch.zeros_like(l_data)

        l_phys = loss_physics(p_wave, q_wave, out["Rc"], out["Rp"], out["C"])
        l_bc = loss_periodic_bc(p_wave, q_wave)
        l_phy = loss_physio_bounds(sbp_p, dbp_p)
        l_prox = loss_fedprox(model, global_state, self.w.fedprox_mu)

        w_phys = self.w.lam_phys if self.use_physics else 0.0
        w_bc = self.w.lam_bc if self.use_physics else 0.0
        w_peak = self.w.lam_peak if self.use_physics else 0.0
        total = (
            self.w.lam_data * l_data
            + self.w.lam_sbp * l_sbp
            + w_phys * l_phys
            + w_bc * l_bc
            + self.w.lam_physio * l_phy
            + w_peak * l_peak
            + l_prox
        )
        return total, {
            "data": float(l_data.item()),
            "sbp_dbp": float(l_sbp.item()),
            "physics": float(l_phys.item()),
            "bc": float(l_bc.item()),
            "physio": float(l_phy.item()),
            "peak": float(l_peak.item()),
            "fedprox": float(l_prox.item()),
            "total": float(total.item()),
        }
