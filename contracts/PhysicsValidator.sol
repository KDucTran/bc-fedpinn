// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

/**
 * @title PhysicsValidator
 * @notice Deterministic fixed-point smart contract gating federated model updates
 *         against coupled 3-element Windkessel ODE residuals and clinical BP errors.
 * @dev Verified on BNB Smart Chain Testnet (Chain ID 97), Block #114832590,
 *      Contract Address: 0x26fc6575F20438bF5a86B796D6E8C99E658a64D0.
 */
contract PhysicsValidator {
    struct Thresholds {
        uint256 maxPhysResidualX100;
        uint256 maxMaeSbpX100;
        uint256 maxMaeDbpX100;
        uint256 maxSdSbpX100;
        uint256 maxSdDbpX100;
        uint256 minPhysioPassX10000;
    }

    address public immutable coordinator;
    mapping(uint256 => Thresholds) public roundThresholds;

    event ThresholdsSet(uint256 indexed round);
    event UpdateAccepted(uint256 indexed round, address indexed worker, string cid);
    event UpdateRejected(uint256 indexed round, address indexed worker, uint8 reasonCode);

    modifier onlyCoordinator() {
        require(msg.sender == coordinator, "PhysicsValidator: not coordinator");
        _;
    }

    constructor() {
        coordinator = msg.sender;
    }

    function setThresholds(uint256 round, Thresholds calldata t) external onlyCoordinator {
        roundThresholds[round] = t;
        emit ThresholdsSet(round);
    }

    function validateAndStore(
        uint256 round,
        address worker,
        string calldata cid,
        uint256 physResidualX100,
        uint256 maeSbpX100,
        uint256 maeDbpX100,
        uint256 sdSbpX100,
        uint256 sdDbpX100,
        uint256 physioPassX10000
    ) external onlyCoordinator returns (bool accepted) {
        Thresholds memory t = roundThresholds[round];
        uint8 reason = 0;
        if (physResidualX100 > t.maxPhysResidualX100) {
            reason = 1; // Windkessel ODE residual violation
        } else if (maeSbpX100 > t.maxMaeSbpX100 || maeDbpX100 > t.maxMaeDbpX100) {
            reason = 2; // Clinical SBP/DBP MAE violation
        } else if (sdSbpX100 > t.maxSdSbpX100 || sdDbpX100 > t.maxSdDbpX100) {
            reason = 3; // Clinical SBP/DBP error SD violation
        } else if (physioPassX10000 < t.minPhysioPassX10000) {
            reason = 4; // Physiological range pass-rate violation
        }

        if (reason == 0) {
            emit UpdateAccepted(round, worker, cid);
            return true;
        }
        emit UpdateRejected(round, worker, reason);
        return false;
    }
}
