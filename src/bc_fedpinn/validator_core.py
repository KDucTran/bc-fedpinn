"""Pure threshold and fixed-point EVM validation logic mirroring PhysicsValidator.sol."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class ValidationThresholds:
    """Coupled Windkessel ODE and clinical AAMI thresholds."""
    max_phys_residual: float = 5.0
    max_mae_sbp: float = 5.0
    max_mae_dbp: float = 5.0
    max_sd_sbp: float = 8.0
    max_sd_dbp: float = 8.0
    min_physio_pass: float = 0.95

    def to_chain_tuple(self) -> Tuple[int, int, int, int, int, int]:
        """Scale thresholds to unsigned 256-bit integers matching Solidity struct Thresholds."""
        return (
            int(self.max_phys_residual * 100),
            int(self.max_mae_sbp * 100),
            int(self.max_mae_dbp * 100),
            int(self.max_sd_sbp * 100),
            int(self.max_sd_dbp * 100),
            int(self.min_physio_pass * 10000),
        )


REASON_CODE_TO_STR: Dict[int, str] = {
    0: "",
    1: "physics_violation",
    2: "aami_mae_violation",
    3: "aami_sd_violation",
    4: "physio_violation",
}


def evaluate_gate_predicates(
    phys_residual: float,
    mae_sbp: float,
    mae_dbp: float,
    sd_sbp: float,
    sd_dbp: float,
    physio_pass_rate: float,
    thresholds: ValidationThresholds,
) -> Tuple[bool, int, str]:
    """Evaluate the ordered four-stage predicate chain identical to PhysicsValidator.sol."""
    if phys_residual > thresholds.max_phys_residual:
        return False, 1, REASON_CODE_TO_STR[1]
    if mae_sbp > thresholds.max_mae_sbp or mae_dbp > thresholds.max_mae_dbp:
        return False, 2, REASON_CODE_TO_STR[2]
    if sd_sbp > thresholds.max_sd_sbp or sd_dbp > thresholds.max_sd_dbp:
        return False, 3, REASON_CODE_TO_STR[3]
    if physio_pass_rate < thresholds.min_physio_pass:
        return False, 4, REASON_CODE_TO_STR[4]
    return True, 0, ""


def evaluate_solidity_fixed_point(
    payload: Dict[str, int],
    thresholds: ValidationThresholds,
) -> Tuple[bool, int]:
    """Bit-exact integer mirror of PhysicsValidator.sol::validateAndStore."""
    t_phys, t_sbp, t_dbp, t_sd_s, t_sd_d, t_pass = thresholds.to_chain_tuple()
    if payload["physResidualX100"] > t_phys:
        return False, 1
    if payload["maeSbpX100"] > t_sbp or payload["maeDbpX100"] > t_dbp:
        return False, 2
    if payload["sdSbpX100"] > t_sd_s or payload["sdDbpX100"] > t_sd_d:
        return False, 3
    if payload["physioPassX10000"] < t_pass:
        return False, 4
    return True, 0


@dataclass(frozen=True)
class ValidationReport:
    accepted: bool
    phys_residual: float
    mae_sbp: float
    mae_dbp: float
    sd_sbp: float
    sd_dbp: float
    physio_pass_rate: float
    reject_reason: str = ""
    reason_code: int = 0

    def to_chain_payload(self) -> Dict[str, int]:
        """Encode floating-point metrics into deterministic EVM unsigned integers."""
        return {
            "physResidualX100": int(self.phys_residual * 100),
            "maeSbpX100": int(self.mae_sbp * 100),
            "maeDbpX100": int(self.mae_dbp * 100),
            "sdSbpX100": int(self.sd_sbp * 100),
            "sdDbpX100": int(self.sd_dbp * 100),
            "physioPassX10000": int(self.physio_pass_rate * 10000),
        }
