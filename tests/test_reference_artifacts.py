"""Verify that committed reference logs reproduce exact manuscript metrics and audit counts."""
from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path

from bc_fedpinn.stats import bootstrap_ci, detection_advantage

REF_DIR = Path(__file__).resolve().parent.parent / "results" / "reference_logs"


class TestReferenceLogsParity(unittest.TestCase):
    def test_30_round_dual_head_logs_match_table_6(self) -> None:
        res = json.loads((REF_DIR / "regime_b_30r_results.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(res["robust_sign_flip"]["mae_sbp"], 18.7471237, places=4)
        self.assertAlmostEqual(res["robust_sign_flip"]["mae_dbp"], 12.6878185, places=4)
        self.assertAlmostEqual(res["robust_sign_flip"]["detection_advantage"], 0.90, places=6)

        self.assertAlmostEqual(res["robust_label_flip"]["mae_sbp"], 19.0346985, places=4)
        self.assertAlmostEqual(res["robust_label_flip"]["detection_advantage"], 29.0 / 30.0, places=6)
        self.assertAlmostEqual(res["constant_label_flip"]["mae_sbp"], 28.5990219, places=4)

    def test_150_event_audit_trails_match_rejection_reasons(self) -> None:
        sf_audit = json.loads((REF_DIR / "regime_b_30r_audit_robust_sign_flip.json").read_text(encoding="utf-8"))
        lf_audit = json.loads((REF_DIR / "regime_b_30r_audit_robust_label_flip.json").read_text(encoding="utf-8"))
        self.assertEqual(len(sf_audit), 150)
        self.assertEqual(len(lf_audit), 150)

        ar_sf, cr_sf, adv_sf = detection_advantage(sf_audit, ["Site-5"])
        ar_lf, cr_lf, adv_lf = detection_advantage(lf_audit, ["Site-5"])
        self.assertAlmostEqual(ar_sf, 0.90)
        self.assertAlmostEqual(cr_sf, 0.00)
        self.assertAlmostEqual(adv_sf, 0.90)
        self.assertAlmostEqual(ar_lf, 29.0 / 30.0)
        self.assertAlmostEqual(cr_lf, 0.00)
        self.assertAlmostEqual(adv_lf, 29.0 / 30.0)

        sf_reasons = {e["reason"] for e in sf_audit if e["worker"] == "Site-5" and e["type"] == "Rejected"}
        lf_reasons = {e["reason"] for e in lf_audit if e["worker"] == "Site-5" and e["type"] == "Rejected"}
        self.assertEqual(sf_reasons, {"physics_violation"})
        self.assertEqual(lf_reasons, {"aami_mae_violation"})

    def test_regime_a_seed0_csv_and_bootstrap_helper(self) -> None:
        with (REF_DIR / "regime_a_seed0_ablation_k.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([float(r["k_phys"]) for r in rows], [2.0, 3.0, 4.0])
        self.assertEqual([float(r["Advantage (pp)"]) for r in rows], [62.5, 62.5, 50.0])

        mean, lo, hi = bootstrap_ci([60.0, 62.5, 58.0, 61.0, 59.5], seed=0)
        self.assertLessEqual(lo, mean)
        self.assertLessEqual(mean, hi)


if __name__ == "__main__":
    unittest.main()
