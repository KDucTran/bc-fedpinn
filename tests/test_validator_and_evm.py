"""Verification tests for deterministic fixed-point EVM encoding and reason-code parity."""
from __future__ import annotations

import unittest

from bc_fedpinn.blockchain_io import MockBlockchain
from bc_fedpinn.validator_core import ValidationReport, ValidationThresholds, evaluate_gate_predicates, evaluate_solidity_fixed_point


class TestValidatorAndEvmParity(unittest.TestCase):
    def test_reason_code_priority_order(self) -> None:
        th = ValidationThresholds(25.0, 20.0, 20.0, 15.0, 15.0, 0.90)
        self.assertEqual(evaluate_gate_predicates(30.0, 25.0, 25.0, 20.0, 20.0, 0.50, th), (False, 1, "physics_violation"))
        self.assertEqual(evaluate_gate_predicates(15.0, 25.0, 12.0, 20.0, 20.0, 0.50, th), (False, 2, "aami_mae_violation"))
        self.assertEqual(evaluate_gate_predicates(15.0, 18.0, 12.0, 18.0, 10.0, 0.50, th), (False, 3, "aami_sd_violation"))
        self.assertEqual(evaluate_gate_predicates(15.0, 18.0, 12.0, 12.0, 10.0, 0.85, th), (False, 4, "physio_violation"))
        self.assertEqual(evaluate_gate_predicates(15.0, 18.0, 12.0, 12.0, 10.0, 0.95, th), (True, 0, ""))

    def test_mock_blockchain_mirrors_fixed_point_contract(self) -> None:
        th = ValidationThresholds(50.0, 35.0, 35.0, 40.0, 40.0, 0.80)
        bc = MockBlockchain(th)
        bc.set_round(3)

        rep_ok = ValidationReport(True, 22.45, 18.75, 12.69, 14.20, 10.10, 0.96, "", 0)
        cid = bc.validate_and_store("Site-1", None, rep_ok)
        self.assertIsNotNone(cid)
        self.assertEqual(evaluate_solidity_fixed_point(rep_ok.to_chain_payload(), th), (True, 0))

        rep_rej = ValidationReport(False, 412.80, 19.10, 13.00, 14.00, 10.00, 0.95, "physics_violation", 1)
        cid_rej = bc.validate_and_store("Site-5", None, rep_rej)
        self.assertIsNone(cid_rej)
        trail = bc.audit_trail()
        self.assertEqual(len(trail), 2)
        self.assertEqual(trail[1]["reason_code"], 1)
        self.assertEqual(trail[1]["reason"], "physics_violation")


if __name__ == "__main__":
    unittest.main()
