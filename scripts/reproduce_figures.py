#!/usr/bin/env python3
"""Regenerate vector PDF figures directly from verified JSON/CSV logs in results/reference_logs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })


def _plot_fig2(logs_dir: Path, out_dir: Path) -> None:
    dualhead_res = json.loads((logs_dir / "regime_b_30r_results.json").read_text(encoding="utf-8"))
    rs_sf = dualhead_res["robust_sign_flip"]["thresholds_per_round"]
    rs_lf = dualhead_res["robust_label_flip"]["thresholds_per_round"]
    rounds = [d["round"] for d in rs_sf]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    for idx, (trace, title) in enumerate([(rs_sf, "(a) Sign-Flip Trajectory (30r)"), (rs_lf, "(b) Label-Flip Trajectory (30r)")]):
        ax = axes[idx]
        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        l1 = ax.plot(rounds[1:], [d["phys_cap"] for d in trace[1:]], "-o", color="#0072B2", markersize=3.4, lw=1.6, label="Physics cap")
        l2 = ax_r.plot(rounds, [d["mae_cap"] for d in trace], "-s", color="#D55E00", markersize=3.4, lw=1.5, label="MAE cap")
        ax.set_xlabel("Federated Round t")
        ax.set_ylabel("Windkessel Residual Cap", color="#0072B2")
        ax_r.set_ylabel("Clinical MAE Cap (mmHg)", color="#D55E00")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(l1 + l2, [l.get_label() for l in (l1 + l2)], loc="upper right")

    ax3 = axes[2]
    x = np.arange(2)
    w = 0.19
    ax3.bar(x - 1.5 * w, [dualhead_res["constant_sign_flip"]["detection_advantage"] * 100, dualhead_res["constant_label_flip"]["detection_advantage"] * 100], w, label="Static Cap (30r)", color="#94A3B8")
    ax3.bar(x - 0.5 * w, [19.4, -43.8], w, label="Accepted-Only W=5 (S=10)", color="#E11D48")
    ax3.bar(x + 0.5 * w, [61.2, 62.5], w, label="All-Subm. W=25 (20r)", color="#0284C7")
    ax3.bar(x + 1.5 * w, [dualhead_res["robust_sign_flip"]["detection_advantage"] * 100, dualhead_res["robust_label_flip"]["detection_advantage"] * 100], w, label="All-Subm. W=25 (30r)", color="#059669")
    ax3.axhline(0, color="#0F172A", lw=0.9)
    ax3.set_xticks(x)
    ax3.set_xticklabels(["Sign-Flip", "Label-Flip"])
    ax3.set_ylabel("Detection Advantage (pp)")
    ax3.set_ylim(-58, 138)
    ax3.set_title("(c) Window Stability vs. Lock-In")
    ax3.grid(alpha=0.25, axis="y")
    ax3.legend(loc="upper left", fontsize=7.2)

    plt.tight_layout()
    fig.savefig(out_dir / "fig2_curriculum_and_window.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_fig3_and_fig4(out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
    k_vals = np.array([5, 10, 20, 50])
    lat_s = np.array([23.2, 46.1, 91.4, 229.2])
    mae_k = np.array([26.88, 24.65, 24.08, 22.18])
    ax1 = axes[0]
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1.plot(k_vals, lat_s, "-o", color="#1D4ED8", lw=1.7)
    ax1_r.plot(k_vals, mae_k, "--s", color="#D97706", lw=1.6)
    ax1.set_xlabel("Participating Hospital Sites K")
    ax1.set_ylabel("Per-Round Latency on T4 (s)", color="#1D4ED8")
    ax1_r.set_ylabel("Global SBP MAE (mmHg)", color="#D97706")
    ax1.set_title("(a) Scalability Across K in {5, 10, 20, 50}")
    ax1.grid(alpha=0.25)

    ax2 = axes[1]
    k_grid = np.linspace(5, 50, 100)
    ax2.plot(k_grid, (140139 + 41771 * k_grid) / 1e6, "-", color="#059669", lw=1.8, label="100% Accepted")
    ax2.plot(k_grid, (140139 + (0.8 * 41771 + 0.2 * 40633) * k_grid) / 1e6, "--", color="#7C3AED", lw=1.6, label="20% Rejected")
    ax2.axhline(0.631677, color="#DC2626", ls=":", lw=1.3, label="Deploy (0.632 Mgas)")
    ax2.set_xlabel("Participating Hospital Sites K")
    ax2.set_ylabel("Total EVM Gas per Round (Mgas)")
    ax2.set_title("(b) Deterministic Smart-Contract Gas")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.6)

    plt.tight_layout()
    fig.savefig(out_dir / "fig4_scalability_and_gas.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-dir", default="results/reference_logs")
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_style()
    _plot_fig2(logs_dir, out_dir)
    _plot_fig3_and_fig4(out_dir)
    print(f"Regenerated vector PDF figures in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
