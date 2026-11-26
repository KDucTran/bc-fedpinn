#!/usr/bin/env python3
"""Compile PhysicsValidator.sol with solc 0.8.24 and measure exact EVM gas on eth-tester."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", default="contracts/PhysicsValidator.sol")
    parser.add_argument("--solc-version", default="0.8.24")
    args = parser.parse_args()

    import solcx
    from web3 import Web3
    from web3.providers.eth_tester import EthereumTesterProvider

    solcx.install_solc(args.solc_version)
    source = Path(args.contract).read_text(encoding="utf-8")
    compiled = solcx.compile_source(source, output_values=["abi", "bin"], solc_version=args.solc_version)
    _, iface = next(iter(compiled.items()))

    w3 = Web3(EthereumTesterProvider())
    acct = w3.eth.accounts[0]
    contract_cls = w3.eth.contract(abi=iface["abi"], bytecode=iface["bin"])
    deploy_rc = w3.eth.wait_for_transaction_receipt(contract_cls.constructor().transact({"from": acct}))
    inst = w3.eth.contract(address=deploy_rc.contractAddress, abi=iface["abi"])

    loose = (10**9, 10**9, 10**9, 10**9, 10**9, 0)
    strict = (100, 100, 100, 100, 100, 9900)
    cid = "Qm" + "a" * 44
    sample_metrics = (8000, 2400, 1200, 1500, 900, 9500)

    set_rc = w3.eth.wait_for_transaction_receipt(inst.functions.setThresholds(1, loose).transact({"from": acct}))
    acc_rc = w3.eth.wait_for_transaction_receipt(
        inst.functions.validateAndStore(1, acct, cid, *sample_metrics).transact({"from": acct})
    )
    w3.eth.wait_for_transaction_receipt(inst.functions.setThresholds(2, strict).transact({"from": acct}))
    rej_rc = w3.eth.wait_for_transaction_receipt(
        inst.functions.validateAndStore(2, acct, cid, *sample_metrics).transact({"from": acct})
    )

    result = {
        "solc_version": args.solc_version,
        "deploy_gas": int(deploy_rc.gasUsed),
        "setThresholds_gas": int(set_rc.gasUsed),
        "validateAndStore_accept_gas": int(acc_rc.gasUsed),
        "validateAndStore_reject_gas": int(rej_rc.gasUsed),
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
