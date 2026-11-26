"""BC-FedPINN: Auditable Blockchain-Gated Federated Learning with Windkessel PINNs."""

from .config import (
    DBP_MAX,
    DBP_MIN,
    DT,
    SAMPLING_RATE_HZ,
    SBP_MAX,
    SBP_MIN,
    SEGMENT_LEN_SAMPLES,
    ExperimentConfig,
    set_deterministic_seed,
)
from .schedules import (
    AcceptedOnlySchedule,
    AdaptiveSchedule,
    AllSubmissionsSchedule,
    ConstantSchedule,
    LinearSchedule,
    aami_strict,
    byzantine_detection_strict,
    warmup_loose,
)
from .stats import aggregate_runs, bootstrap_ci, detection_advantage, hampel_mad_cap, paired_diff_ci
from .validator_core import ValidationReport, ValidationThresholds, evaluate_gate_predicates

__all__ = [
    "SAMPLING_RATE_HZ",
    "SEGMENT_LEN_SAMPLES",
    "DT",
    "SBP_MIN",
    "SBP_MAX",
    "DBP_MIN",
    "DBP_MAX",
    "ExperimentConfig",
    "set_deterministic_seed",
    "ValidationThresholds",
    "ValidationReport",
    "evaluate_gate_predicates",
    "ConstantSchedule",
    "LinearSchedule",
    "AdaptiveSchedule",
    "AllSubmissionsSchedule",
    "AcceptedOnlySchedule",
    "aami_strict",
    "warmup_loose",
    "byzantine_detection_strict",
    "bootstrap_ci",
    "paired_diff_ci",
    "aggregate_runs",
    "hampel_mad_cap",
    "detection_advantage",
]
