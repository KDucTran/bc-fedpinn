"""Threshold calibration schedules: Static, Linear, Adaptive Curriculum, and MAD Windows."""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

from .stats import hampel_mad_cap
from .validator_core import ValidationThresholds


def aami_strict() -> ValidationThresholds:
    """Clinical ANSI/AAMI/ISO 81060-2 target tolerances."""
    return ValidationThresholds(5.0, 5.0, 5.0, 8.0, 8.0, 0.98)


def warmup_loose() -> ValidationThresholds:
    """Permissive Round-0 bootstrap tolerances."""
    return ValidationThresholds(1e6, 100.0, 100.0, 100.0, 100.0, 0.0)


def byzantine_detection_strict(phys_cap: float = 2500.0, mae_cap: float = 100.0) -> ValidationThresholds:
    """Static Byzantine baseline schedule."""
    return ValidationThresholds(phys_cap, mae_cap, mae_cap, mae_cap, mae_cap, 0.0)


class ConstantSchedule:
    """Fixed thresholds across all federated rounds."""

    def __init__(self, thresholds: ValidationThresholds):
        self._th = thresholds

    def __call__(self, round_idx: int, history: List[Dict[str, object]]) -> ValidationThresholds:
        return self._th


class LinearSchedule:
    """Linearly interpolate thresholds from loose to strict over n_rounds."""

    def __init__(self, loose: ValidationThresholds, strict: ValidationThresholds, n_rounds: int):
        self.loose = loose
        self.strict = strict
        self.denom = max(1, n_rounds - 1)

    def __call__(self, round_idx: int, history: List[Dict[str, object]]) -> ValidationThresholds:
        alpha = min(round_idx / self.denom, 1.0)
        lerp = lambda a, b: a * (1.0 - alpha) + b * alpha
        return ValidationThresholds(
            max_phys_residual=lerp(self.loose.max_phys_residual, self.strict.max_phys_residual),
            max_mae_sbp=lerp(self.loose.max_mae_sbp, self.strict.max_mae_sbp),
            max_mae_dbp=lerp(self.loose.max_mae_dbp, self.strict.max_mae_dbp),
            max_sd_sbp=lerp(self.loose.max_sd_sbp, self.strict.max_sd_sbp),
            max_sd_dbp=lerp(self.loose.max_sd_dbp, self.strict.max_sd_dbp),
            min_physio_pass=lerp(self.loose.min_physio_pass, self.strict.min_physio_pass),
        )


class AdaptiveSchedule:
    """Halve remaining gap toward strict tolerances after `tighten_every` unanimous rounds."""

    def __init__(self, loose: ValidationThresholds, strict: ValidationThresholds, tighten_every: int = 2):
        self.loose = loose
        self.strict = strict
        self.tighten_every = tighten_every
        self._current = replace(loose)
        self._consec_pass = 0

    def __call__(self, round_idx: int, history: List[Dict[str, object]]) -> ValidationThresholds:
        if not history:
            return self._current
        sites_dict = history[-1]["sites"]
        assert isinstance(sites_dict, dict)
        all_pass = all(bool(s["accepted"]) for s in sites_dict.values())
        self._consec_pass = self._consec_pass + 1 if all_pass else 0
        if self._consec_pass >= self.tighten_every:
            self._consec_pass = 0
            half = lambda c, t: c + 0.5 * (t - c)
            self._current = ValidationThresholds(
                max_phys_residual=half(self._current.max_phys_residual, self.strict.max_phys_residual),
                max_mae_sbp=half(self._current.max_mae_sbp, self.strict.max_mae_sbp),
                max_mae_dbp=half(self._current.max_mae_dbp, self.strict.max_mae_dbp),
                max_sd_sbp=half(self._current.max_sd_sbp, self.strict.max_sd_sbp),
                max_sd_dbp=half(self._current.max_sd_dbp, self.strict.max_sd_dbp),
                min_physio_pass=half(self._current.min_physio_pass, self.strict.min_physio_pass),
            )
        return self._current


class AllSubmissionsSchedule:
    """All-submissions sliding window (RobustCalibratedSchedule, W_r * K records).

    Preserves adversarial share f = a / K < 1/2 unconditionally (Proposition 1(i)).
    """

    def __init__(
        self,
        warmup: ValidationThresholds,
        k_phys: float = 3.0,
        k_mae: float = 3.0,
        window_rounds: int = 5,
        mae_floor: float = 10.0,
        phys_floor: float = 10.0,
    ):
        self.warmup = warmup
        self.k_phys = k_phys
        self.k_mae = k_mae
        self.window_rounds = window_rounds
        self.mae_floor = mae_floor
        self.phys_floor = phys_floor
        self.last_phys_cap = float("nan")
        self.last_mae_cap = float("nan")

    def __call__(self, round_idx: int, history: List[Dict[str, object]]) -> ValidationThresholds:
        if not history:
            return self.warmup
        recent_rounds = history[-self.window_rounds :]
        phys_vals: List[float] = []
        mae_vals: List[float] = []
        for r in recent_rounds:
            sites_dict = r["sites"]
            assert isinstance(sites_dict, dict)
            for m in sites_dict.values():
                phys_vals.append(float(m["phys_residual"]))
                mae_vals.extend((float(m["mae_sbp"]), float(m["mae_dbp"])))
        pc = hampel_mad_cap(phys_vals, k=self.k_phys, floor=self.phys_floor)
        mc = hampel_mad_cap(mae_vals, k=self.k_mae, floor=self.mae_floor)
        self.last_phys_cap, self.last_mae_cap = pc, mc
        return ValidationThresholds(pc, mc, mc, mc * 1.5, mc * 1.5, 0.0)


class AcceptedOnlySchedule:
    """Accepted-only FIFO submission buffer (AcceptedOnlySchedule, capacity W).

    Matches Regime A (PINN-Compact) and exposes the W = K lock-in boundary on PINN-DualHead
    analyzed in Proposition 1(ii) when deduplicate_by_site=False. Setting
    deduplicate_by_site=True provides the production safeguard recommended in Section 5.
    """

    def __init__(
        self,
        warmup: ValidationThresholds,
        k: float = 3.0,
        window_submissions: int = 5,
        mae_floor: float = 10.0,
        phys_floor: float = 10.0,
        deduplicate_by_site: bool = False,
    ):
        self.warmup = warmup
        self.k = k
        self.W = window_submissions
        self.mae_floor = mae_floor
        self.phys_floor = phys_floor
        self.deduplicate_by_site = deduplicate_by_site
        self.last_phys_cap = float("nan")
        self.last_mae_cap = float("nan")

    def _collect_recent_accepted(self, history: List[Dict[str, object]]) -> List[Dict[str, float]]:
        if not self.deduplicate_by_site:
            accepted = [
                m
                for r in history
                for m in r["sites"].values()  # type: ignore[union-attr]
                if m.get("accepted", False)
            ]
            return accepted[-self.W :]
        latest_by_site: Dict[str, Dict[str, float]] = {}
        for r in history:
            for site_id, m in r["sites"].items():  # type: ignore[union-attr]
                if m.get("accepted", False):
                    latest_by_site[site_id] = m
        return list(latest_by_site.values())[-self.W :]

    def __call__(self, round_idx: int, history: List[Dict[str, object]]) -> ValidationThresholds:
        if not history:
            return self.warmup
        recent = self._collect_recent_accepted(history)
        if not recent:
            return self.warmup
        phys_vals = [float(m["phys_residual"]) for m in recent]
        mae_vals = [float(v) for m in recent for v in (m["mae_sbp"], m["mae_dbp"])]
        pc = hampel_mad_cap(phys_vals, k=self.k, floor=self.phys_floor)
        mc = hampel_mad_cap(mae_vals, k=self.k, floor=self.mae_floor)
        self.last_phys_cap, self.last_mae_cap = pc, mc
        return ValidationThresholds(pc, mc, mc, mc * 1.5, mc * 1.5, 0.0)


