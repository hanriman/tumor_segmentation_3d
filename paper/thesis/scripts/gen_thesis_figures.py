#!/usr/bin/env python3
"""
Generate additional empirical figures for the Master's Thesis directly from verified
training logs:
1. pretrain_visreg_dynamics.{pdf,png}: 4-panel 200-epoch 3D VISReg JEPA SSL dynamics
2. downstream_convergence_curves.{pdf,png}: 2-panel 60-epoch downstream learning curves
   across all 8 controlled experimental arms.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "DejaVu Sans", "Arial"],
        "font.size": 10.5,
        "axes.labelsize": 11.5,
        "axes.titlesize": 12.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "figure.titlesize": 13.5,
        "axes.linewidth": 1.0,
        "grid.linewidth": 0.6,
        "grid.alpha": 0.35,
        "lines.linewidth": 2.0,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

SCRIPT_DIR = Path(__file__).resolve().parent
THESIS_DIR = SCRIPT_DIR.parent
FIG_DIR = THESIS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PROJECT_ROOT = THESIS_DIR.parent.parent
EXP_DIR = PROJECT_ROOT / "outputs" / "experiments"

COLOR_NNUNET = "#1f77b4"
COLOR_UNET = "#7f7f7f"
COLOR_UNETR_SCRATCH = "#9467bd"
COLOR_UNETR_VISREG = "#2ca02c"
COLOR_FPN_SCRATCH = "#ff7f0e"
COLOR_FPN_VISREG = "#d62728"
COLOR_UNETR_FROZEN = "#17becf"
COLOR_FPN_FROZEN = "#e377c2"


def plot_pretrain_dynamics() -> None:
    csv_path = EXP_DIR / "visreg_pretrain_outputs" / "logs" / "visreg_jepa_pretrain_metrics.csv"
    df = pd.read_csv(csv_path)
    epochs = df["epoch"].to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6))
    fig.suptitle(
        "3D VisReg JEPA 200-Epoch Self-Supervised Pre-Training Dynamics (6.92 Hours, B=32)",
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Total Loss & JEPA Prediction Loss
    ax = axes[0, 0]
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.plot(epochs, df["train_loss"], color="#1f77b4", label="Train Total Loss", linewidth=2.0)
    ax.plot(epochs, df["val_loss"], color="#ff7f0e", linestyle="--", label="Val Total Loss", linewidth=1.8)
    ax.plot(epochs, df["train_jepa_loss"], color="#2ca02c", label="Train JEPA Pred Loss", linewidth=1.8)
    ax.plot(epochs, df["val_jepa_loss"], color="#d62728", linestyle=":", label="Val JEPA Pred Loss", linewidth=1.8)
    ax.set_title("(A) Total Objective & Latent Prediction Loss")
    ax.set_xlabel("Pre-Training Epoch")
    ax.set_ylabel("Smooth-L1 / Total Loss")
    ax.set_xlim(1, 200)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)

    # Panel B: Decoupled VISReg Statistical Moments (Log Scale)
    ax = axes[0, 1]
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.semilogy(epochs, df["train_center_loss"].clip(lower=1e-6), color="#1f77b4", label=r"Center Loss ($\mathcal{L}_{\mathrm{center}}$)")
    ax.semilogy(epochs, df["train_scale_loss"].clip(lower=1e-6), color="#d62728", label=r"Scale Loss ($\mathcal{L}_{\mathrm{scale}}$)")
    ax.semilogy(epochs, df["train_swd_loss"].clip(lower=1e-6), color="#2ca02c", label=r"SWD Shape Loss ($\mathcal{L}_{\mathrm{shape}}$)")
    ax.axvline(30, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.text(33, 0.12, "Reg. annealing\nstarts (Ep. 30)", fontsize=8.2, color="#444444")
    ax.set_title("(B) Decoupled VISReg Moments (128-D Projector, Log Scale)")
    ax.set_xlabel("Pre-Training Epoch")
    ax.set_ylabel("Moment Penalty (log scale)")
    ax.set_xlim(1, 200)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95)

    # Panel C: Dual Synchronized Cosine Schedules
    ax = axes[1, 0]
    ax.grid(True, linestyle="--", alpha=0.35)
    l1 = ax.plot(epochs, df["lr"] * 1e4, color="#1f77b4", label=r"Learning Rate $\eta(t)$ ($\times 10^{-4}$)")
    ax.set_xlabel("Pre-Training Epoch")
    ax.set_ylabel(r"Learning Rate ($\times 10^{-4}$)", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.set_xlim(1, 200)
    ax.set_ylim(0, 5.6)

    ax2 = ax.twinx()
    l2 = ax2.plot(epochs, df["train_reg_scale"], color="#d62728", linestyle="--", label=r"Regularizer Scale $\lambda_{\mathrm{reg}}(t)$")
    ax2.set_ylabel(r"Regularizer Scale $\lambda_{\mathrm{reg}}(t)$", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(0.0, 1.15)
    ax.set_title("(C) Dual Synchronized Warmup-Cosine Schedules")
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper right", frameon=True, framealpha=0.95)

    # Panel D: Projector Effective Spectral Rank & Feature Variance
    ax = axes[1, 1]
    ax.grid(True, linestyle="--", alpha=0.35)
    er = df.dropna(subset=["effective_rank"])
    l1 = ax.plot(
        er["epoch"],
        er["effective_rank"],
        marker="o",
        markersize=5,
        color="#2ca02c",
        label=r"Projector Eff. Rank $S^2$ (max 128)",
    )
    ax.set_xlabel("Pre-Training Epoch (Evaluated Every 10 Epochs)")
    ax.set_ylabel(r"Effective Spectral Rank ($S^2$)", color="#2ca02c")
    ax.tick_params(axis="y", labelcolor="#2ca02c")
    ax.set_xlim(5, 205)
    ax.set_ylim(20, 136)

    ax3 = ax.twinx()
    l2 = ax3.plot(
        er["epoch"],
        er["feature_variance"],
        marker="s",
        markersize=4.5,
        linestyle="--",
        color="#9467bd",
        label="Mean Feature Variance",
    )
    ax3.axhline(1.0, color="#9467bd", linestyle=":", linewidth=1.0, alpha=0.6)
    ax3.set_ylabel("Mean Feature Variance", color="#9467bd")
    ax3.tick_params(axis="y", labelcolor="#9467bd")
    ax3.set_ylim(0.85, 1.08)
    ax.set_title("(D) Non-Collapse Verification: Projector Rank & Variance")
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="lower right", frameon=True, framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_pdf = FIG_DIR / "pretrain_visreg_dynamics.pdf"
    out_png = FIG_DIR / "pretrain_visreg_dynamics.png"
    plt.savefig(out_pdf)
    plt.savefig(out_png)
    plt.close()
    print(f"✓ Saved: {out_pdf} and {out_png}")


def plot_downstream_convergence() -> None:
    specs = [
        ("3D nnU-Net", EXP_DIR / "nnunet_outputs/logs/nnunet_3d_metrics.csv", COLOR_NNUNET, "-", 2.2),
        ("3D Residual UNet", EXP_DIR / "unet_outputs/logs/unet_3d_metrics.csv", COLOR_UNET, "--", 1.8),
        ("VisReg UNETR (Fine-tuned)", EXP_DIR / "visreg_unetr_outputs/logs/visreg_jepa_unetr_hybrid_downstream_metrics.csv", COLOR_UNETR_VISREG, "-", 2.3),
        ("Scratch UNETR", EXP_DIR / "scratch_unetr_outputs/logs/visreg_jepa_unetr_hybrid_scratch_downstream_metrics.csv", COLOR_UNETR_SCRATCH, "--", 1.7),
        ("Frozen UNETR (Probe)", EXP_DIR / "frozen_visreg_unetr_outputs/logs/visreg_jepa_unetr_hybrid_downstream_metrics.csv", COLOR_UNETR_FROZEN, ":", 2.0),
        ("VisReg FPN (Fine-tuned)", EXP_DIR / "visreg_multiscale_outputs/logs/visreg_jepa_multiscale_downstream_metrics.csv", COLOR_FPN_VISREG, "-", 2.0),
        ("Scratch FPN", EXP_DIR / "scratch_multiscale_outputs/logs/visreg_jepa_multiscale_scratch_downstream_metrics.csv", COLOR_FPN_SCRATCH, "--", 1.6),
        ("Frozen FPN (Probe)", EXP_DIR / "frozen_visreg_multiscale_outputs/logs/visreg_jepa_multiscale_downstream_metrics.csv", COLOR_FPN_FROZEN, ":", 1.8),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7))
    fig.suptitle(
        "Full-Data (100%, N=1,144) 60-Epoch Downstream Optimization Across All Eight Architectures",
        fontweight="bold",
        y=0.99,
    )

    ax_loss, ax_dice = axes
    ax_loss.grid(True, linestyle="--", alpha=0.35)
    ax_dice.grid(True, linestyle="--", alpha=0.35)

    for label, path, color, ls, lw in specs:
        df = pd.read_csv(path)
        ep = df["epoch"].to_numpy()
        ax_loss.plot(ep, df["train_loss"], label=label, color=color, linestyle=ls, linewidth=lw)
        ax_dice.plot(ep, df["val_dice"] * 100.0, label=label, color=color, linestyle=ls, linewidth=lw)

    ax_loss.set_title("(A) Multi-Class Training Loss (Soft Dice + CE)")
    ax_loss.set_xlabel("Training Epoch")
    ax_loss.set_ylabel("Training Loss")
    ax_loss.set_xlim(1, 60)
    ax_loss.legend(loc="upper right", frameon=True, framealpha=0.95, ncol=1)

    ax_dice.set_title("(B) Validation Split Macro-Average Dice (WT/TC/ET, N=235)")
    ax_dice.set_xlabel("Training Epoch")
    ax_dice.set_ylabel("Validation Macro Dice (%)")
    ax_dice.set_xlim(1, 60)
    ax_dice.set_ylim(25.0, 78.0)
    ax_dice.legend(loc="lower right", frameon=True, framealpha=0.95, ncol=2, fontsize=8.0)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_pdf = FIG_DIR / "downstream_convergence_curves.pdf"
    out_png = FIG_DIR / "downstream_convergence_curves.png"
    plt.savefig(out_pdf)
    plt.savefig(out_png)
    plt.close()
    print(f"✓ Saved: {out_pdf} and {out_png}")


if __name__ == "__main__":
    plot_pretrain_dynamics()
    plot_downstream_convergence()
