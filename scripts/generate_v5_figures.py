"""Generate Forest Green (#2B4C27) figures, thumbnails, and OG card from v5 reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
V5_SUMMARY_PATH = REPO_ROOT / "reports" / "v5" / "v5-final-summary.json"
MASTER_SUMMARY_PATH = REPO_ROOT / "reports" / "final-summary.json"
FIG_DIR = REPO_ROOT / "assets" / "figures"
FIG_EN_DIR = FIG_DIR / "en"
PORTFOLIO_OG_PATH = Path(r"d:\Projects\Portfolio-Cloudflare\source\public\images\og-project-02.jpg")

# Forest Green project palette (matching project_chart_theme.py EXISTING_THEMES["distillation"])
PALETTE = {
    "primary": "#2B4C27",
    "primary_dark": "#1B3318",
    "secondary": "#4F7749",
    "accent_soft": "#7FA479",
    "canvas": "#F4F7F2",
    "surface": "#FFFFFF",
    "border": "#D5E0D0",
    "ink": "#182218",
    "muted": "#4D5C4C",
    "highlight_bg": "#E3EFE0",
    "banner_bg": "#1F3A1C",
    "banner_text": "#E8F2E6",
    "slate": "#64748B",
    "amber": "#B45309",
    "danger": "#B91C1C",
}

SAFETY_CLASSES = {
    "traffic_light",
    "traffic_sign",
    "person",
    "rider",
    "motorcycle",
    "bicycle",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.facecolor": PALETTE["canvas"],
            "axes.facecolor": PALETTE["surface"],
            "axes.edgecolor": PALETTE["border"],
            "axes.linewidth": 1.0,
            "axes.labelcolor": PALETTE["ink"],
            "axes.titlecolor": PALETTE["ink"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "grid.color": PALETTE["border"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "text.color": PALETTE["ink"],
        }
    )


def _add_footer_banner(fig: plt.Figure, text: str) -> None:
    banner = FancyBboxPatch(
        (0.03, 0.025),
        0.94,
        0.068,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        transform=fig.transFigure,
        facecolor=PALETTE["banner_bg"],
        edgecolor="none",
        zorder=10,
    )
    fig.patches.append(banner)
    fig.text(
        0.50,
        0.059,
        text,
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["banner_text"],
        zorder=11,
    )


def plot_pareto_frontier(v5: dict[str, Any], out_path: Path) -> None:
    """4-backbone FP32 -> INT8 Pareto frontier at 384x768 CPU 4-thread."""
    _apply_style()
    candidates = v5["gate_d_pareto_384x768"]["candidates"]
    labels = {
        "mobilenetv4_medium_in12k": "MobileNetV4-Medium",
        "hgnetv2_b2": "HGNetV2-B2",
        "hgnetv2_b1": "HGNetV2-B1",
        "hgnetv2_b0": "HGNetV2-B0",
    }

    fig, ax = plt.subplots(figsize=(10.8, 6.2), dpi=220)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.82, bottom=0.20)

    for row in candidates:
        arch = row["arch"]
        passed = bool(row["gate_d_passed"])
        color = PALETTE["primary"] if passed else PALETTE["danger"]
        fp32_ms, int8_ms = row["fp32_cpu_ms"], row["int8_cpu_ms"]
        fp32_m, int8_m = row["fp32_miou_pct"], row["int8_miou_pct"]

        ax.scatter(
            fp32_ms,
            fp32_m,
            s=115,
            facecolor=PALETTE["surface"],
            edgecolor=color,
            linewidth=2.2,
            zorder=4,
        )
        ax.scatter(
            int8_ms,
            int8_m,
            s=175 if passed else 135,
            marker="D" if passed else "X",
            color=color,
            edgecolor="#FFFFFF",
            linewidth=1.1,
            zorder=5,
        )
        ax.annotate(
            "",
            xy=(int8_ms, int8_m),
            xytext=(fp32_ms, fp32_m),
            arrowprops=dict(arrowstyle="->", color=color, lw=2.0, shrinkA=7, shrinkB=8),
            zorder=3,
        )

    # Custom non-overlapping callouts placed carefully in open space
    annotations = {
        "mobilenetv4_medium_in12k": (
            (22.26, 68.563),
            (17.5, 71.15),
            "MobileNetV4-Medium (Gate D Pass)\nINT8 68.56% | 22.3 ms (44.9 FPS)\n-0.76%p drop | 1.71x CPU speedup",
            PALETTE["primary"],
            PALETTE["highlight_bg"],
        ),
        "hgnetv2_b2": (
            (49.72, 69.899),
            (47.0, 72.15),
            "HGNetV2-B2 (Blocked)\nINT8 69.90% | 49.7 ms\n-2.95%p drop | 2.23x slower",
            PALETTE["danger"],
            "#FEF2F2",
        ),
        "hgnetv2_b1": (
            (40.08, 66.891),
            (46.2, 66.55),
            "HGNetV2-B1 (Blocked)\nINT8 66.89% | 40.1 ms\n-3.97%p drop | 1.08x",
            PALETTE["danger"],
            "#FEF2F2",
        ),
        "hgnetv2_b0": (
            (30.84, 65.643),
            (16.8, 65.15),
            "HGNetV2-B0 (Blocked)\nINT8 65.64% | 30.8 ms\n-3.40%p drop | 1.05x",
            PALETTE["danger"],
            "#FEF2F2",
        ),
    }

    for arch, (xy, xytext, text, edge, bg) in annotations.items():
        ax.annotate(
            text,
            xy=xy,
            xytext=xytext,
            fontsize=8.6,
            fontweight="bold" if arch == "mobilenetv4_medium_in12k" else "normal",
            color=PALETTE["ink"],
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.42", facecolor=bg, edgecolor=edge, linewidth=1.2),
            arrowprops=dict(arrowstyle="-", color=edge, lw=1.0, alpha=0.8),
            zorder=6,
        )

    # Clean top legend
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], marker="o", color="w", label="FP32 ONNX", markerfacecolor=PALETTE["surface"], markeredgecolor=PALETTE["ink"], markersize=8, markeredgewidth=1.8),
        Line2D([0], [0], marker="D", color="w", label="INT8 ONNX (Gate D Pass: drop <= 1.5%p, speedup >= 1.15x)", markerfacecolor=PALETTE["primary"], markersize=8.5),
        Line2D([0], [0], marker="X", color="w", label="INT8 ONNX (Gate D Blocked)", markerfacecolor=PALETTE["danger"], markersize=8.5),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=3,
        frameon=False,
        fontsize=8.6,
    )

    ax.set_xlim(14.0, 69.5)
    ax.set_ylim(64.0, 74.2)
    ax.set_xlabel("CPU 4-Thread p50 Latency (ms, 384x768, lower is faster)", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("Cityscapes Validation mIoU (%, 384x768)", fontsize=10.2, fontweight="bold")
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "4-Backbone Static INT8 Pareto Selection (Gate D)",
        x=0.05,
        y=0.955,
        ha="left",
        fontsize=14.2,
        fontweight="bold",
        color=PALETTE["primary_dark"],
    )
    fig.text(
        0.05,
        0.905,
        "Only MobileNetV4-Medium meets both accuracy retention and real CPU speedup after static QDQ INT8 quantization",
        fontsize=9.6,
        color=PALETTE["muted"],
    )

    _add_footer_banner(
        fig,
        "Gate D Winner: MobileNetV4-Medium (INT8 22.3 ms / 44.9 FPS, -0.76%p drop, 1.71x speedup) | HGNetV2 blocked (-2.95 to -3.97%p)",
    )
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_progression_and_dg(v5: dict[str, Any], master: dict[str, Any], out_path: Path) -> None:
    """2-panel figure: Locked Eval progression + cross-domain generalization."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.7), dpi=220)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.23, wspace=0.26)

    # Panel 1: Locked Eval Progression (500 imgs)
    models = [
        "v4 Robust\nINT8 (384)",
        "v4 Clean\nINT8 (384)",
        "v5 QAT\nINT8 (512)",
        "v5 Baseline\nFP32 (512)",
        "v5 Direct\nINT8 (512)",
        "v5 WiSE-FT\nFP32 (512)",
    ]
    vals = [
        master["locked_eval_models"]["v4_robust_medium_int8"]["miou_pct"],
        master["locked_eval_models"]["mobilenetv4_medium_int8"]["miou_pct"],
        v5["locked_eval_512x1024"]["flagship_qat_int8_comparison"]["miou_percent"],
        v5["paired_bootstrap_95ci"]["miou_a_pct"],
        v5["locked_eval_512x1024"]["flagship_direct_ptq_int8"]["miou_percent"],
        v5["locked_eval_512x1024"]["flagship_wiseft_fp32"]["miou_percent"],
    ]
    colors = [
        PALETTE["slate"],
        PALETTE["slate"],
        PALETTE["amber"],
        "#94A3B8",
        PALETTE["secondary"],
        PALETTE["primary"],
    ]
    x1 = np.arange(len(models))
    bars1 = ax1.bar(x1, vals, width=0.58, color=colors, edgecolor="#FFFFFF", linewidth=1.0, zorder=3)
    for bar, val in zip(bars1, vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.55,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=PALETTE["ink"],
        )

    ax1.annotate(
        "+2.48%p vs Baseline\n95% CI [+1.77, +3.31]\np < 0.0001",
        xy=(5, 75.8),
        xytext=(3.0, 78.0),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["primary_dark"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["highlight_bg"], edgecolor=PALETTE["primary"], lw=1.1),
        arrowprops=dict(arrowstyle="->", color=PALETTE["primary"], lw=1.2),
    )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(models, fontsize=8.4)
    ax1.set_ylim(60.0, 81.0)
    ax1.set_ylabel("Cityscapes Locked Eval mIoU (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. Locked Eval Progression (500 imgs)", fontsize=11.0, fontweight="bold", pad=10, loc="left")
    ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Cross-Domain & Corruption Generalization
    domains = [
        "Clean\n512x1024",
        "Parity\n384x768",
        "KITTI 200\nZero-Shot",
        "CS-C\nUnseen-11",
        "CS-C\nAll-15",
        "CS-C\nSeen-4",
    ]
    d_vals = [
        v5["locked_eval_512x1024"]["flagship_wiseft_fp32"]["miou_percent"],
        v5["locked_eval_384x768_parity"]["miou_percent"],
        v5["zero_shot_kitti_200"]["miou_percent"],
        v5["cityscapes_c_15x5"]["mean_unseen_11_pct"],
        v5["cityscapes_c_15x5"]["mean_all_pct"],
        v5["cityscapes_c_15x5"]["mean_seen_4_pct"],
    ]
    d_colors = [
        PALETTE["primary"],
        PALETTE["secondary"],
        "#2F6B4F",
        PALETTE["accent_soft"],
        PALETTE["slate"],
        "#94A3B8",
    ]
    x2 = np.arange(len(domains))
    bars2 = ax2.bar(x2, d_vals, width=0.58, color=d_colors, edgecolor="#FFFFFF", linewidth=1.0, zorder=3)
    for bar, val in zip(bars2, d_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.0,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=PALETTE["ink"],
        )

    ax2.annotate(
        "+6.31%p vs v4 (51.32%)\nSafety 45.31% (+12.22%p)",
        xy=(2.05, 62.6),
        xytext=(3.55, 72.5),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["primary_dark"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["highlight_bg"], edgecolor=PALETTE["primary"], lw=1.1),
        arrowprops=dict(arrowstyle="->", color=PALETTE["primary"], lw=1.2),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(domains, fontsize=8.4)
    ax2.set_ylim(0.0, 84.0)
    ax2.set_ylabel("mIoU (%)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. Zero-Shot Transfer and Corruption Stress", fontsize=11.0, fontweight="bold", pad=10, loc="left")
    ax2.grid(axis="y")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "v5 Flagship Performance, Quantization Recovery, and Out-of-Domain Generalization",
        x=0.04,
        y=0.955,
        ha="left",
        fontsize=13.8,
        fontweight="bold",
        color=PALETTE["primary_dark"],
    )
    fig.text(
        0.04,
        0.902,
        "Direct Mixed-Precision PTQ preserves the WiSE-FT basin (73.06%, -0.65%p), outperforming post-hoc QAT (69.69%) by +3.37%p",
        fontsize=9.5,
        color=PALETTE["muted"],
    )

    _add_footer_banner(
        fig,
        "MobileNetV4-Medium (7.94M): FP32 73.70% / Safety 65.79% | Direct INT8 73.06% (8.31 MiB, 40.8 ms) | KITTI 57.63% | CS-C Unseen-11 50.16%",
    )
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_ood_and_calibration(v5: dict[str, Any], out_path: Path) -> None:
    """2-panel figure: SMIYC OOD detection (both splits) + Temperature Calibration."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.7), dpi=220, gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.subplots_adjust(left=0.07, right=0.97, top=0.79, bottom=0.22, wspace=0.24)

    ood = v5["ood_smiyc"]
    methods = ["msp", "sml", "max_logit", "energy"]
    method_labels = ["MSP\n(T = 0.88)", "SML", "MaxLogit", "Energy"]
    obs_auroc = [ood["RoadObstacle21"][m]["auroc"] * 100.0 for m in methods]
    ano_auroc = [ood["RoadAnomaly21"][m]["auroc"] * 100.0 for m in methods]

    x = np.arange(len(methods))
    w = 0.36
    b1 = ax1.bar(x - w / 2, obs_auroc, width=w, color=PALETTE["primary"], label="RoadObstacle21 (30 frames)", edgecolor="#FFFFFF", zorder=3)
    b2 = ax1.bar(x + w / 2, ano_auroc, width=w, color=PALETTE["accent_soft"], label="RoadAnomaly21 (10 frames)", edgecolor="#FFFFFF", zorder=3)

    for bar, val in zip(b1, obs_auroc):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["primary_dark"])
    for bar, val in zip(b2, ano_auroc):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["muted"])

    ax1.annotate(
        "FPR@95 = 5.50%\nAP = 46.22%",
        xy=(0 - w / 2 + 0.16, 97.5),
        xytext=(1.15, 103.5),
        ha="center",
        fontsize=8.4,
        fontweight="bold",
        color=PALETTE["primary_dark"],
        bbox=dict(boxstyle="round,pad=0.32", facecolor=PALETTE["highlight_bg"], edgecolor=PALETTE["primary"], lw=1.1),
        arrowprops=dict(arrowstyle="->", color=PALETTE["primary"], lw=1.1),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(method_labels, fontsize=9.0)
    ax1.set_ylim(0.0, 118.0)
    ax1.set_ylabel("Pixel-Level OOD AUROC (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. Training-Free OOD Detection on Real SMIYC", fontsize=11.0, fontweight="bold", pad=22, loc="left")
    ax1.legend(loc="upper right", bbox_to_anchor=(1.0, 1.07), ncol=2, frameon=False, fontsize=8.5)
    ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Temperature Scaling Calibration
    cal = v5["temperature_calibration"]
    ece_before = cal["ece_before"] * 100.0
    ece_after = cal["ece_after"] * 100.0
    x2 = np.arange(2)
    bars2 = ax2.bar(
        x2,
        [ece_before, ece_after],
        width=0.50,
        color=[PALETTE["slate"], PALETTE["primary"]],
        edgecolor="#FFFFFF",
        zorder=3,
    )
    ax2.text(0, ece_before + 0.06, f"{ece_before:.2f}%\n(ECE {cal['ece_before']:.4f})", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PALETTE["ink"])
    ax2.text(1, ece_after + 0.06, f"{ece_after:.2f}%\n(ECE {cal['ece_after']:.4f})", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PALETTE["primary_dark"])

    ax2.annotate(
        f"-{cal['ece_reduction_pct']:.1f}% ECE\n0.00%p mIoU change\nAURC = {v5['selective_prediction_aurc']:.4f}",
        xy=(1, ece_after + 0.24),
        xytext=(0.78, 1.38),
        ha="center",
        fontsize=8.6,
        fontweight="bold",
        color=PALETTE["primary_dark"],
        bbox=dict(boxstyle="round,pad=0.38", facecolor=PALETTE["highlight_bg"], edgecolor=PALETTE["primary"], lw=1.1),
        arrowprops=dict(arrowstyle="->", color=PALETTE["primary"], lw=1.2),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Before Calibration\n(T = 1.00)", f"Validation-Fitted\n(T* = {cal['temperature']:.2f})"], fontsize=9.0)
    ax2.set_ylim(0.0, 1.80)
    ax2.set_ylabel("Locked Eval ECE (%, lower is better)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. Post-Hoc Probability Calibration", fontsize=11.0, fontweight="bold", pad=22, loc="left")
    ax2.grid(axis="y")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Reliability Audit: SMIYC Out-of-Distribution Detection and Calibration",
        x=0.04,
        y=0.955,
        ha="left",
        fontsize=13.8,
        fontweight="bold",
        color=PALETTE["primary_dark"],
    )
    fig.text(
        0.04,
        0.902,
        "Calibrated softmax confidence achieves 98.49% AUROC (5.50% FPR@95) on RoadObstacle21 without extra OOD heads or latency",
        fontsize=9.5,
        color=PALETTE["muted"],
    )

    _add_footer_banner(
        fig,
        "Validation T* = 0.88 cuts ECE by 78.5% (0.0130 -> 0.0028) | RoadObstacle21 MSP AUROC 98.49% (FPR@95 5.50%) | RoadAnomaly21 76.87%",
    )
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_per_class_iou(v5: dict[str, Any], out_path: Path) -> None:
    """19-class locked_eval IoU comparing WiSE-FT FP32 vs Direct PTQ INT8."""
    _apply_style()
    fp32_cls = v5["locked_eval_512x1024"]["flagship_wiseft_fp32"]["per_class_iou"]
    int8_cls = v5["locked_eval_512x1024"]["flagship_direct_ptq_int8"]["per_class_iou"]

    # Order: 6 safety classes first (sorted descending), then 13 remaining classes (sorted descending)
    safety_order = sorted([c for c in fp32_cls if c in SAFETY_CLASSES], key=lambda c: fp32_cls[c], reverse=True)
    other_order = sorted([c for c in fp32_cls if c not in SAFETY_CLASSES], key=lambda c: fp32_cls[c], reverse=True)
    ordered = safety_order + other_order

    y = np.arange(len(ordered))[::-1]
    fp32_vals = [fp32_cls[c] * 100.0 for c in ordered]
    int8_vals = [int8_cls[c] * 100.0 for c in ordered]
    y_labels = [
        f"{c.replace('_', ' ').title()} [Safety]" if c in SAFETY_CLASSES else c.replace("_", " ").title()
        for c in ordered
    ]

    fig, ax = plt.subplots(figsize=(11.2, 8.0), dpi=220)
    fig.subplots_adjust(left=0.22, right=0.95, top=0.84, bottom=0.19)

    # Highlight safety-critical band
    ax.axhspan(len(other_order) - 0.5, len(ordered) - 0.5, color=PALETTE["highlight_bg"], alpha=0.55, zorder=1)
    ax.axhline(len(other_order) - 0.5, color=PALETTE["primary"], linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)

    h = 0.36
    ax.barh(y + h / 2, fp32_vals, height=h, color=PALETTE["primary"], label="v5 WiSE-FT FP32 (73.70% mIoU, 65.79% Safety)", zorder=3)
    ax.barh(y - h / 2, int8_vals, height=h, color=PALETTE["accent_soft"], label="v5 Direct Mixed-PTQ INT8 (73.06% mIoU, 65.42% Safety, 8.31 MiB)", zorder=3)

    for yi, fv, iv in zip(y, fp32_vals, int8_vals):
        ax.text(max(fv, iv) + 0.9, yi, f"{fv:.1f}% / {iv:.1f}%", va="center", ha="left", fontsize=8.2, color=PALETTE["ink"])

    ax.set_yticks(y)
    ax.set_yticklabels(y_labels, fontsize=8.8)
    for tick, name in zip(ax.get_yticklabels(), ordered):
        if name in SAFETY_CLASSES:
            tick.set_fontweight("bold")
            tick.set_color(PALETTE["primary_dark"])

    ax.set_xlim(0.0, 108.5)
    ax.set_xlabel("Cityscapes Locked Eval Per-Class IoU (%, 512x1024, 500 imgs)", fontsize=10.0, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.075), ncol=2, frameon=False, fontsize=8.8)
    ax.grid(axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "19-Class Locked Evaluation IoU: FP32 vs Direct Mixed-Precision INT8",
        x=0.04,
        y=0.96,
        ha="left",
        fontsize=13.8,
        fontweight="bold",
        color=PALETTE["primary_dark"],
    )
    fig.text(
        0.04,
        0.922,
        "Rare-class sampling and multi-teacher distillation recover truck (73.8%), bus (82.9%), and train (71.0%) while INT8 keeps safety drop to -0.37%p",
        fontsize=9.2,
        color=PALETTE["muted"],
    )

    _add_footer_banner(
        fig,
        "Safety-Critical 6-Class Mean: FP32 65.79% (exceeds v4 84.6M teacher 65.57%) | Direct INT8 65.42% (-0.37%p) | Pixel Accuracy 95.07%",
    )
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def write_bilingual_thumbnails(v5: dict[str, Any]) -> None:
    """Write crisp 1200x760 Forest Green KO & EN hero SVGs with zero middle dots."""
    FIG_EN_DIR.mkdir(parents=True, exist_ok=True)
    fp32_m = v5["locked_eval_512x1024"]["flagship_wiseft_fp32"]["miou_percent"]
    fp32_s = v5["locked_eval_512x1024"]["flagship_wiseft_fp32"]["safety_critical_miou_percent"]
    int8_m = v5["locked_eval_512x1024"]["flagship_direct_ptq_int8"]["miou_percent"]
    int8_s = v5["locked_eval_512x1024"]["flagship_direct_ptq_int8"]["safety_critical_miou_percent"]
    int8_ms = v5["direct_ptq_cpu_benchmark_512x1024"]["latency_ms"]["p50"]
    kitti_m = v5["zero_shot_kitti_200"]["miou_percent"]
    ood_obs = v5["ood_smiyc"]["RoadObstacle21"]["msp"]["auroc"] * 100.0
    ece_after = v5["temperature_calibration"]["ece_after"]

    svg_ko = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="760" viewBox="0 0 1200 760" role="img" aria-label="자율주행 세그멘테이션 지식 증류 v5 요약 카드">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F5F8F3"/>
      <stop offset="100%" stop-color="#EBF2E8"/>
    </linearGradient>
    <linearGradient id="accentGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#1B3318"/>
      <stop offset="100%" stop-color="#2B4C27"/>
    </linearGradient>
  </defs>
  <rect width="1200" height="760" fill="url(#bgGrad)"/>
  <rect x="0" y="0" width="1200" height="10" fill="url(#accentGrad)"/>

  <rect x="48" y="34" width="330" height="34" rx="17" fill="#E3EFE0" stroke="#2B4C27" stroke-width="1.2"/>
  <text x="213" y="56" text-anchor="middle" fill="#1B3318" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="13.5" font-weight="700">AUTONOMOUS DRIVING | EDGE KD v5</text>

  <text x="48" y="114" fill="#182218" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="38" font-weight="800">자율주행 세그멘테이션 지식 증류</text>
  <text x="48" y="148" fill="#4D5C4C" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="19.5">3-교사 앙상블(EoMT-L + OneFormer + SegFormer-B5)에서 7.94M MobileNetV4 INT8까지</text>

  <!-- Left Architecture Card -->
  <rect x="48" y="182" width="520" height="446" rx="18" fill="#FFFFFF" stroke="#D5E0D0" stroke-width="1.5"/>
  <text x="76" y="218" fill="#2B4C27" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="14" font-weight="700">DISTILLATION PIPELINE (512x1024)</text>
  <text x="76" y="246" fill="#4D5C4C" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="14.5">Cityscapes 19클래스 그룹 분리 | KITTI 200 제로샷 | SMIYC OOD</text>

  <rect x="76" y="268" width="464" height="104" rx="13" fill="#F4F7F2" stroke="#C8D7C3" stroke-width="1.2"/>
  <text x="96" y="295" fill="#2B4C27" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="12.8" font-weight="700">TEACHER ENSEMBLE (OFFLINE S4 + ONLINE B5)</text>
  <text x="96" y="325" fill="#182218" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="19" font-weight="750">EoMT-L + OneFormer-Swin-L + SegFormer-B5</text>
  <text x="96" y="352" fill="#4D5C4C" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="13.8">검증 mIoU 90.34% | 안전 클래스 84.83% | 확률 공간 로그-로짓 블렌딩</text>

  <line x1="308" y1="376" x2="308" y2="412" stroke="#2B4C27" stroke-width="3"/>
  <polygon points="300,406 316,406 308,418" fill="#2B4C27"/>
  <text x="326" y="401" fill="#2B4C27" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="13" font-weight="700">PM-CWD-LS + MGD + Lovasz + WiSE-FT</text>

  <rect x="76" y="422" width="464" height="114" rx="13" fill="#E3EFE0" stroke="#2B4C27" stroke-width="1.6"/>
  <text x="96" y="449" fill="#1B3318" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="12.8" font-weight="700">STUDENT DEPLOYMENT | DIRECT MIXED-PRECISION INT8</text>
  <text x="96" y="481" fill="#182218" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="20" font-weight="800">MobileNetV4-Medium + SPPM (7.94M | 8.31 MiB)</text>
  <text x="96" y="510" fill="#2B4C27" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="14" font-weight="700">교사 대비 38.9배 용량 축소 | 512x1024 CPU 40.8 ms (24.5 FPS)</text>

  <rect x="76" y="554" width="464" height="52" rx="11" fill="#F4F7F2" stroke="#D5E0D0" stroke-width="1.2"/>
  <text x="308" y="585" text-anchor="middle" fill="#1B3318" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="14" font-weight="700">SHA-256 동결 Locked Eval 500장 | Paired Bootstrap p &lt; 0.0001</text>

  <!-- Right 3 KPI Cards -->
  <rect x="596" y="182" width="556" height="136" rx="16" fill="#FFFFFF" stroke="#D5E0D0" stroke-width="1.5"/>
  <text x="626" y="214" fill="#4D5C4C" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="13.5" font-weight="700">01 | CITYSCAPES LOCKED EVAL (512x1024, 500 FRAMES)</text>
  <text x="626" y="254" fill="#182218" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="28" font-weight="800">FP32 {fp32_m:.2f}% / INT8 {int8_m:.2f}%</text>
  <text x="626" y="290" fill="#2B4C27" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="14.8" font-weight="700">안전 6클래스 {fp32_s:.2f}% (INT8 {int8_s:.2f}%) | Baseline 대비 +2.48%p (95% CI)</text>

  <rect x="596" y="336" width="556" height="136" rx="16" fill="#FFFFFF" stroke="#D5E0D0" stroke-width="1.5"/>
  <text x="626" y="368" fill="#4D5C4C" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="13.5" font-weight="700">02 | 4-BACKBONE PARETO &amp; QUANTIZATION AUDIT</text>
  <text x="626" y="408" fill="#182218" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="25.5" font-weight="800">MobileNetV4-Medium 단독 Gate D 통과</text>
  <text x="626" y="444" fill="#4D5C4C" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="14.5">384x768 INT8 22.3 ms (1.71배 가속) | Direct PTQ가 QAT 대비 +3.37%p 우위</text>

  <rect x="596" y="490" width="556" height="138" rx="16" fill="#E3EFE0" stroke="#2B4C27" stroke-width="1.8"/>
  <text x="626" y="522" fill="#1B3318" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="13.5" font-weight="700">03 | ZERO-SHOT TRANSFER, CALIBRATION &amp; OOD SAFETY</text>
  <text x="626" y="562" fill="#182218" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="26" font-weight="800">KITTI {kitti_m:.2f}% | OOD AUROC {ood_obs:.2f}%</text>
  <text x="626" y="598" fill="#1B3318" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="14.5" font-weight="700">RoadObstacle21 FPR@95 5.50% | ECE {ece_after:.4f} (-78.5%) | CS-C Unseen-11 50.16%</text>

  <!-- Bottom Summary Banner -->
  <rect x="48" y="652" width="1104" height="72" rx="14" fill="#1F3A1C"/>
  <text x="80" y="694" fill="#E8F2E6" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="16.5" font-weight="700">ONNX Direct INT8 (8.31 MiB, {int8_ms:.1f} ms) | WebGPU FP16 (15.17 MiB) | 3-Seed 71.64% ± 1.12%</text>
  <text x="1120" y="694" text-anchor="end" fill="#BBD5B6" font-family="'Pretendard','Malgun Gothic','Segoe UI',sans-serif" font-size="15.5" font-weight="700">v5.0-models</text>
</svg>
"""

    svg_en = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="760" viewBox="0 0 1200 760" role="img" aria-label="Autonomous Driving Segmentation Knowledge Distillation v5 Summary Card">
  <defs>
    <linearGradient id="bgGradEn" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F5F8F3"/>
      <stop offset="100%" stop-color="#EBF2E8"/>
    </linearGradient>
    <linearGradient id="accentGradEn" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#1B3318"/>
      <stop offset="100%" stop-color="#2B4C27"/>
    </linearGradient>
  </defs>
  <rect width="1200" height="760" fill="url(#bgGradEn)"/>
  <rect x="0" y="0" width="1200" height="10" fill="url(#accentGradEn)"/>

  <rect x="48" y="34" width="330" height="34" rx="17" fill="#E3EFE0" stroke="#2B4C27" stroke-width="1.2"/>
  <text x="213" y="56" text-anchor="middle" fill="#1B3318" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="13.5" font-weight="700">AUTONOMOUS DRIVING | EDGE KD v5</text>

  <text x="48" y="114" fill="#182218" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="36" font-weight="800">Driving Segmentation Knowledge Distillation</text>
  <text x="48" y="148" fill="#4D5C4C" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="19.5">3-Teacher Ensemble (EoMT-L + OneFormer + SegFormer-B5) to 7.94M MobileNetV4 INT8</text>

  <!-- Left Architecture Card -->
  <rect x="48" y="182" width="520" height="446" rx="18" fill="#FFFFFF" stroke="#D5E0D0" stroke-width="1.5"/>
  <text x="76" y="218" fill="#2B4C27" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="14" font-weight="700">DISTILLATION PIPELINE (512x1024)</text>
  <text x="76" y="246" fill="#4D5C4C" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="14.5">Cityscapes 19-Class Group-Disjoint | KITTI 200 Zero-Shot | SMIYC OOD</text>

  <rect x="76" y="268" width="464" height="104" rx="13" fill="#F4F7F2" stroke="#C8D7C3" stroke-width="1.2"/>
  <text x="96" y="295" fill="#2B4C27" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="12.8" font-weight="700">TEACHER ENSEMBLE (OFFLINE S4 + ONLINE B5)</text>
  <text x="96" y="325" fill="#182218" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="19" font-weight="750">EoMT-L + OneFormer-Swin-L + SegFormer-B5</text>
  <text x="96" y="352" fill="#4D5C4C" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="13.8">Val mIoU 90.34% | Safety 84.83% | Probability-Space Log-Logit Blend</text>

  <line x1="308" y1="376" x2="308" y2="412" stroke="#2B4C27" stroke-width="3"/>
  <polygon points="300,406 316,406 308,418" fill="#2B4C27"/>
  <text x="326" y="401" fill="#2B4C27" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="13" font-weight="700">PM-CWD-LS + MGD + Lovasz + WiSE-FT</text>

  <rect x="76" y="422" width="464" height="114" rx="13" fill="#E3EFE0" stroke="#2B4C27" stroke-width="1.6"/>
  <text x="96" y="449" fill="#1B3318" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="12.8" font-weight="700">STUDENT DEPLOYMENT | DIRECT MIXED-PRECISION INT8</text>
  <text x="96" y="481" fill="#182218" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="20" font-weight="800">MobileNetV4-Medium + SPPM (7.94M | 8.31 MiB)</text>
  <text x="96" y="510" fill="#2B4C27" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="14" font-weight="700">38.9x Smaller than Teacher | 512x1024 CPU 40.8 ms (24.5 FPS)</text>

  <rect x="76" y="554" width="464" height="52" rx="11" fill="#F4F7F2" stroke="#D5E0D0" stroke-width="1.2"/>
  <text x="308" y="585" text-anchor="middle" fill="#1B3318" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="14" font-weight="700">SHA-256 Frozen Locked Eval (500 imgs) | Paired Bootstrap p &lt; 0.0001</text>

  <!-- Right 3 KPI Cards -->
  <rect x="596" y="182" width="556" height="136" rx="16" fill="#FFFFFF" stroke="#D5E0D0" stroke-width="1.5"/>
  <text x="626" y="214" fill="#4D5C4C" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="13.5" font-weight="700">01 | CITYSCAPES LOCKED EVAL (512x1024, 500 FRAMES)</text>
  <text x="626" y="254" fill="#182218" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="28" font-weight="800">FP32 {fp32_m:.2f}% / INT8 {int8_m:.2f}%</text>
  <text x="626" y="290" fill="#2B4C27" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="14.5" font-weight="700">Safety 6-Class {fp32_s:.2f}% (INT8 {int8_s:.2f}%) | +2.48%p vs Baseline (95% CI)</text>

  <rect x="596" y="336" width="556" height="136" rx="16" fill="#FFFFFF" stroke="#D5E0D0" stroke-width="1.5"/>
  <text x="626" y="368" fill="#4D5C4C" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="13.5" font-weight="700">02 | 4-BACKBONE PARETO &amp; QUANTIZATION AUDIT</text>
  <text x="626" y="408" fill="#182218" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="25" font-weight="800">Only MobileNetV4-Medium Passes Gate D</text>
  <text x="626" y="444" fill="#4D5C4C" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="14.5">384x768 INT8 22.3 ms (1.71x speedup) | Direct PTQ beats QAT by +3.37%p</text>

  <rect x="596" y="490" width="556" height="138" rx="16" fill="#E3EFE0" stroke="#2B4C27" stroke-width="1.8"/>
  <text x="626" y="522" fill="#1B3318" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="13.5" font-weight="700">03 | ZERO-SHOT TRANSFER, CALIBRATION &amp; OOD SAFETY</text>
  <text x="626" y="562" fill="#182218" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="26" font-weight="800">KITTI {kitti_m:.2f}% | OOD AUROC {ood_obs:.2f}%</text>
  <text x="626" y="598" fill="#1B3318" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="14.5" font-weight="700">RoadObstacle21 FPR@95 5.50% | ECE {ece_after:.4f} (-78.5%) | CS-C Unseen-11 50.16%</text>

  <!-- Bottom Summary Banner -->
  <rect x="48" y="652" width="1104" height="72" rx="14" fill="#1F3A1C"/>
  <text x="80" y="694" fill="#E8F2E6" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="16.5" font-weight="700">ONNX Direct INT8 (8.31 MiB, {int8_ms:.1f} ms) | WebGPU FP16 (15.17 MiB) | 3-Seed 71.64% ± 1.12%</text>
  <text x="1120" y="694" text-anchor="end" fill="#BBD5B6" font-family="'Segoe UI','Inter','Helvetica Neue',sans-serif" font-size="15.5" font-weight="700">v5.0-models</text>
</svg>
"""

    (FIG_DIR / "kd-thumbnail.svg").write_text(svg_ko, encoding="utf-8")
    (FIG_EN_DIR / "kd-thumbnail.svg").write_text(svg_en, encoding="utf-8")


def render_og_card_jpg(v5: dict[str, Any], out_path: Path) -> None:
    """Render crisp 1200x630 Forest Green OpenGraph JPG using Malgun Gothic."""
    plt.rcParams.update(
        {
            "font.family": ["Malgun Gothic", "DejaVu Sans"],
            "figure.facecolor": PALETTE["canvas"],
        }
    )
    fig = plt.figure(figsize=(12.0, 6.3), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1200)
    ax.set_ylim(0, 630)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0, 0), 1200, 630, boxstyle="square,pad=0", facecolor=PALETTE["canvas"], edgecolor="none"))
    ax.add_patch(FancyBboxPatch((0, 618), 1200, 12, boxstyle="square,pad=0", facecolor=PALETTE["primary"], edgecolor="none"))

    ax.add_patch(FancyBboxPatch((52, 540), 335, 36, boxstyle="round,pad=0.3,rounding_size=16", facecolor=PALETTE["highlight_bg"], edgecolor=PALETTE["primary"], linewidth=1.4))
    ax.text(219, 558, "AUTONOMOUS DRIVING | EDGE KD v5", ha="center", va="center", fontsize=11.5, fontweight="bold", color=PALETTE["primary_dark"])

    ax.text(52, 488, "자율주행 세그멘테이션 지식 증류", ha="left", va="center", fontsize=33, fontweight="bold", color=PALETTE["ink"])
    ax.text(52, 444, "3-교사 앙상블(90.34%)에서 8.31 MiB MobileNetV4-Medium INT8 실시간 배포까지", ha="left", va="center", fontsize=15.5, color=PALETTE["muted"])

    cards = [
        (52, 200, 344, 204, "CITYSCAPES 512x1024", "73.70% / 73.06%", "FP32 / Direct INT8 Locked Eval\n안전 6클래스 65.79% (INT8 65.42%)\nBaseline 대비 +2.48%p (p < 0.0001)", "#FFFFFF", PALETTE["border"]),
        (428, 200, 344, 204, "CPU INT8 & WEBGPU", "8.31 MiB | 40.8 ms", "512x1024 CPU 4T 24.5 FPS\n384x768 INT8 22.3 ms (1.71배 가속)\nWebGPU FP16 15.17 MiB 검증 완료", "#FFFFFF", PALETTE["border"]),
        (804, 200, 344, 204, "ZERO-SHOT & OOD", "57.63% | 98.49%", "KITTI 200 제로샷 57.63% (+6.31%p)\nRoadObstacle21 AUROC 98.49%\nValidation T*=0.88 ECE 0.0028 (-78.5%)", PALETTE["highlight_bg"], PALETTE["primary"]),
    ]
    for x, y, w, h, tag, big, sub, bg, ec in cards:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=14", facecolor=bg, edgecolor=ec, linewidth=1.6))
        ax.text(x + 22, y + h - 30, tag, ha="left", va="center", fontsize=10.5, fontweight="bold", color=PALETTE["primary"])
        ax.text(x + 22, y + h - 78, big, ha="left", va="center", fontsize=22, fontweight="bold", color=PALETTE["ink"])
        ax.text(x + 22, y + 54, sub, ha="left", va="center", fontsize=11.0, linespacing=1.45, color=PALETTE["muted"])

    ax.add_patch(FancyBboxPatch((52, 48), 1096, 108, boxstyle="round,pad=0.3,rounding_size=14", facecolor=PALETTE["banner_bg"], edgecolor="none"))
    ax.text(84, 114, "MobileNetV4-Medium + SPPM (7.94M) | 교사 대비 38.9배 용량 축소 | 4-백본 Pareto 단독 Gate D 통과", ha="left", va="center", fontsize=14.5, fontweight="bold", color=PALETTE["banner_text"])
    ax.text(84, 78, "park-dongmyung.com/projects/project-02  |  github.com/Dongmyung378/Knowledge-Distillation", ha="left", va="center", fontsize=12.0, color="#BBD5B6")

    tmp_png = out_path.with_suffix(".tmp.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tmp_png, dpi=100)
    plt.close(fig)
    Image.open(tmp_png).convert("RGB").save(out_path, format="JPEG", quality=92, optimize=True)
    tmp_png.unlink(missing_ok=True)


def main() -> None:
    v5 = json.loads(V5_SUMMARY_PATH.read_text(encoding="utf-8"))
    master = json.loads(MASTER_SUMMARY_PATH.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    plot_pareto_frontier(v5, FIG_DIR / "kd-v5-pareto-frontier.png")
    plot_progression_and_dg(v5, master, FIG_DIR / "kd-v5-progression-and-dg.png")
    plot_ood_and_calibration(v5, FIG_DIR / "kd-v5-ood-and-calibration.png")
    plot_per_class_iou(v5, FIG_DIR / "kd-v5-per-class.png")
    write_bilingual_thumbnails(v5)
    render_og_card_jpg(v5, PORTFOLIO_OG_PATH)
    print("Generated all v5 Forest Green figures, bilingual SVGs, and og-project-02.jpg")


if __name__ == "__main__":
    main()
