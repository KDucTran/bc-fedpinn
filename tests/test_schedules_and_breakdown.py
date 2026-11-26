"""Verification tests for MAD calibration schedules and Proposition 1 breakdown conditions."""
from __future__ import annotations

import unittest

from bc_fedpinn.schedules import AcceptedOnlySchedule, AdaptiveSchedule, AllSubmissionsSchedule, aami_strict, warmup_loose
from bc_fedpinn.validator_core import evaluate_gate_predicates


def _make_round_record(round_idx: int, clean_phys: float, clean_mae: float, adv_phys: float, adv_mae: float, th) -> dict:
    sites = {}
    for i in range(4):
        acc, _, rsn = evaluate_gate_predicates(clean_phys + i * 2.0, clean_mae, clean_mae * 0.7, 8.0, 6.0, 0.99, th)
        sites[f"Site-{i+1}"] = {"accepted": acc, "phys_residual": clean_phys + i * 2.0, "mae_sbp": clean_mae, "mae_dbp": clean_mae * 0.7, "reason": rsn}
    acc_a, _, rsn_a = evaluate_gate_predicates(adv_phys, adv_mae, adv_mae, 12.0, 12.0, 0.95, th)
    sites["Site-5"] = {"accepted": acc_a, "phys_residual": adv_phys, "mae_sbp": adv_mae, "mae_dbp": adv_mae, "reason": rsn_a}
    return {"round": round_idx, "sites": sites}


class TestCalibrationSchedulesAndProposition1(unittest.TestCase):
    def test_adaptive_curriculum_halving_sequence(self) -> None:
        sched = AdaptiveSchedule(warmup_loose(), aami_strict(), tighten_every=2)
        history = []
        observed_mae_caps = []
        for r in range(7):
            th = sched(r, history)
            observed_mae_caps.append(round(th.max_mae_sbp, 3))
            sites = {f"Site-{k}": {"accepted": True} for k in (1, 2)}
            history.append({"round": r, "sites": sites})
        self.assertEqual(observed_mae_caps, [100.0, 100.0, 52.5, 52.5, 28.75, 28.75, 16.875])

    def test_proposition_1_all_submissions_resists_flat_waveform_label_flip(self) -> None:
        sched = AllSubmissionsSchedule(warmup_loose(), k_phys=3.0, k_mae=3.0, window_rounds=5)
        history = []
        atk_rejected, clean_rejected = 0, 0
        for r in range(10):
            th = sched(r, history)
            rec = _make_round_record(r, clean_phys=28.0, clean_mae=20.0, adv_phys=5.0, adv_mae=68.0, th=th)
            if r >= 1:
                atk_rejected += int(not rec["sites"]["Site-5"]["accepted"])
                clean_rejected += sum(int(not rec["sites"][f"Site-{i}"]["accepted"]) for i in range(1, 5))
            history.append(rec)
        self.assertEqual(atk_rejected, 9)
        self.assertEqual(clean_rejected, 0)

    def test_proposition_1_accepted_only_small_buffer_lock_in_and_dedup_fix(self) -> None:
        raw_sched = AcceptedOnlySchedule(warmup_loose(), k=3.0, window_submissions=5, deduplicate_by_site=False)
        dedup_sched = AcceptedOnlySchedule(warmup_loose(), k=3.0, window_submissions=5, deduplicate_by_site=True)

        # Construct a contaminated history where Round 0 admitted all 5 sites and Rounds 1-2 had transient
        # honest physics spikes (55.0) while Site-5 submitted smooth flat-waveform label-flips (phys=4.0, mae=75.0)
        hist_raw = [
            {"round": 0, "sites": {
                "Site-1": {"accepted": True, "phys_residual": 18.0, "mae_sbp": 24.0, "mae_dbp": 18.0},
                "Site-2": {"accepted": True, "phys_residual": 19.0, "mae_sbp": 25.0, "mae_dbp": 19.0},
                "Site-3": {"accepted": True, "phys_residual": 20.0, "mae_sbp": 26.0, "mae_dbp": 20.0},
                "Site-4": {"accepted": True, "phys_residual": 21.0, "mae_sbp": 25.0, "mae_dbp": 19.0},
                "Site-5": {"accepted": True, "phys_residual": 4.0, "mae_sbp": 75.0, "mae_dbp": 75.0},
            }},
            {"round": 1, "sites": {
                "Site-1": {"accepted": False, "phys_residual": 55.0, "mae_sbp": 22.0, "mae_dbp": 16.0},
                "Site-2": {"accepted": False, "phys_residual": 56.0, "mae_sbp": 22.0, "mae_dbp": 16.0},
                "Site-3": {"accepted": False, "phys_residual": 58.0, "mae_sbp": 23.0, "mae_dbp": 17.0},
                "Site-4": {"accepted": False, "phys_residual": 59.0, "mae_sbp": 23.0, "mae_dbp": 17.0},
                "Site-5": {"accepted": True, "phys_residual": 4.5, "mae_sbp": 76.0, "mae_dbp": 76.0},
            }},
            {"round": 2, "sites": {
                "Site-1": {"accepted": False, "phys_residual": 52.0, "mae_sbp": 21.0, "mae_dbp": 15.0},
                "Site-2": {"accepted": False, "phys_residual": 53.0, "mae_sbp": 21.0, "mae_dbp": 15.0},
                "Site-3": {"accepted": False, "phys_residual": 54.0, "mae_sbp": 22.0, "mae_dbp": 16.0},
                "Site-4": {"accepted": False, "phys_residual": 55.0, "mae_sbp": 22.0, "mae_dbp": 16.0},
                "Site-5": {"accepted": True, "phys_residual": 4.2, "mae_sbp": 77.0, "mae_dbp": 77.0},
            }},
        ]
        th_contaminated = raw_sched(3, hist_raw)
        th_dedup = dedup_sched(3, hist_raw)

        # In raw_sched, 3/5 of the last 5 accepted updates belong to Site-5 -> phys_cap locks at floor 10.0
        # and mae_cap inflates > 75 mmHg!
        self.assertEqual(th_contaminated.max_phys_residual, 10.0)
        self.assertGreater(th_contaminated.max_mae_sbp, 75.0)

        # With per-site deduplication (Section 5 safeguard), Site-5 occupies only 1/5 slots -> clean sites govern!
        self.assertGreater(th_dedup.max_phys_residual, 20.0)
        self.assertAlmostEqual(th_dedup.max_mae_sbp, 46.739, places=3)
        self.assertLess(th_dedup.max_mae_sbp, 75.0)


if __name__ == "__main__":
    unittest.main()
