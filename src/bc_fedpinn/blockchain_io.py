"""In-memory Solidity mirror (MockBlockchain) and live Web3/IPFS adapter (RealBlockchain)."""
from __future__ import annotations

import hashlib
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .validator_core import ValidationReport, ValidationThresholds, evaluate_solidity_fixed_point


def serialize_state_dict(sd: Dict[str, Any]) -> bytes:
    """Serialize a PyTorch state_dict (moved to CPU) into deterministic bytes."""
    import torch

    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in sd.items()}, buf)
    return buf.getvalue()


def deserialize_state_dict(blob: bytes) -> Dict[str, Any]:
    """Load a serialized PyTorch state_dict safely onto CPU."""
    import torch

    return torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)


def content_pointer_from_bytes(blob: bytes) -> str:
    """Deterministic content identifier for MockBlockchain storage."""
    return "cid_" + hashlib.blake2b(blob, digest_size=20).hexdigest()


@dataclass
class BlockEvent:
    timestamp: float
    round_idx: int
    worker: str
    event_type: str
    cid: Optional[str]
    metrics: Dict[str, int]
    reason: str = ""
    reason_code: int = 0


class MockBlockchain:
    """Exact state-machine mirror of PhysicsValidator.sol."""

    def __init__(self, thresholds: ValidationThresholds):
        self.thresholds = thresholds
        self.storage: Dict[str, bytes] = {}
        self.events: List[BlockEvent] = []
        self.tokens: Dict[str, int] = {}
        self._round = 0

    def set_round(self, r: int) -> None:
        self._round = r

    def validate_and_store(
        self,
        worker: str,
        weights: Optional[Dict[str, Any]],
        report: ValidationReport,
    ) -> Optional[str]:
        payload = report.to_chain_payload()
        accepted_on_chain, code = evaluate_solidity_fixed_point(payload, self.thresholds)
        if not (report.accepted and accepted_on_chain):
            self.events.append(
                BlockEvent(
                    timestamp=time.time(),
                    round_idx=self._round,
                    worker=worker,
                    event_type="Rejected",
                    cid=None,
                    metrics=payload,
                    reason=report.reject_reason,
                    reason_code=code or report.reason_code,
                )
            )
            return None

        blob = serialize_state_dict(weights) if weights is not None else b""
        cid = content_pointer_from_bytes(blob)
        self.storage[cid] = blob
        self.tokens[worker] = self.tokens.get(worker, 0) + 1
        self.events.append(
            BlockEvent(
                timestamp=time.time(),
                round_idx=self._round,
                worker=worker,
                event_type="Accepted",
                cid=cid,
                metrics=payload,
                reason="",
                reason_code=0,
            )
        )
        return cid

    def retrieve(self, cid: str) -> Dict[str, Any]:
        return deserialize_state_dict(self.storage[cid])

    def audit_trail(self) -> List[Dict[str, Any]]:
        return [
            {
                "round": e.round_idx,
                "worker": e.worker,
                "type": e.event_type,
                "cid": e.cid,
                "metrics": e.metrics,
                "reason": e.reason,
                "reason_code": e.reason_code,
            }
            for e in self.events
        ]

    def export_audit(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.audit_trail(), indent=2), encoding="utf-8")


class RealBlockchain:
    """Web3 v7 adapter matching the 9-argument ABI of PhysicsValidator.sol."""

    def __init__(
        self,
        contract_address: str,
        rpc_url: str,
        private_key: str,
        ipfs_api_url: str,
        ipfs_bearer_token: str,
        contract_abi_path: str | Path,
        thresholds: ValidationThresholds,
    ):
        from web3 import Web3

        self.w3 = Web3(Web3.HTTPProvider(rpc_url))
        abi = json.loads(Path(contract_abi_path).read_text(encoding="utf-8"))
        self.contract = self.w3.eth.contract(address=contract_address, abi=abi)
        self.acct = self.w3.eth.account.from_key(private_key)
        self.ipfs_api_url = ipfs_api_url
        self.ipfs_token = ipfs_bearer_token
        self.thresholds = thresholds
        self._round = 0

    def set_round_and_thresholds(self, r: int, thresholds: ValidationThresholds) -> str:
        self._round = r
        self.thresholds = thresholds
        tx = self.contract.functions.setThresholds(r, thresholds.to_chain_tuple()).build_transaction(
            {
                "from": self.acct.address,
                "nonce": self.w3.eth.get_transaction_count(self.acct.address),
                "gas": 220_000,
                "gasPrice": self.w3.eth.gas_price,
            }
        )
        signed = self.acct.sign_transaction(tx)
        raw_tx = getattr(signed, "raw_transaction", getattr(signed, "rawTransaction"))
        tx_hash = self.w3.eth.send_raw_transaction(raw_tx)
        self.w3.eth.wait_for_transaction_receipt(tx_hash)
        return tx_hash.hex()

    def _pin_blob(self, blob: bytes) -> str:
        import requests

        resp = requests.post(
            self.ipfs_api_url,
            headers={"Authorization": f"Bearer {self.ipfs_token}"},
            files={"file": ("state_dict.pt", blob, "application/octet-stream")},
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data.get("IpfsHash") or data.get("value", {}).get("cid"))

    def validate_and_store(
        self,
        worker_address: str,
        weights: Dict[str, Any],
        report: ValidationReport,
    ) -> Optional[str]:
        cid = self._pin_blob(serialize_state_dict(weights))
        p = report.to_chain_payload()
        tx = self.contract.functions.validateAndStore(
            self._round,
            worker_address,
            cid,
            p["physResidualX100"],
            p["maeSbpX100"],
            p["maeDbpX100"],
            p["sdSbpX100"],
            p["sdDbpX100"],
            p["physioPassX10000"],
        ).build_transaction(
            {
                "from": self.acct.address,
                "nonce": self.w3.eth.get_transaction_count(self.acct.address),
                "gas": 150_000,
                "gasPrice": self.w3.eth.gas_price,
            }
        )
        signed = self.acct.sign_transaction(tx)
        raw_tx = getattr(signed, "raw_transaction", getattr(signed, "rawTransaction"))
        tx_hash = self.w3.eth.send_raw_transaction(raw_tx)
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        accepted_evt = self.contract.events.UpdateAccepted().process_receipt(receipt)
        return cid if accepted_evt else None
