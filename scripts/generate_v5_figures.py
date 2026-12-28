"""Generate bilingual (KO & EN) Forest Green (#2B4C27) figures, SVGs, and OG card."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
V5_SUMMARY_PATH = REPO_ROOT / "reports" / "v5" / "v5-final-summary.json"
MASTER_SUMMARY_PATH = REPO_ROOT / "reports" / "final-summary.json"
FIG_KO_DIR = REPO_ROOT / "assets" / "figures"
FIG_EN_DIR = FIG_KO_DIR / "en"
PORTFOLIO_OG_PATH = Path(r"d:\Projects\Portfolio-Cloudflare\source\public\images\og-project-02.jpg")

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
    "slate_light": "#94A3B8",
    "amber": "#B45309",
    "danger": "#B91C1C",
    "danger_soft": "#FEE2E2",
}

SAFETY_CLASSES = {
    "traffic_light",
    "traffic_sign",
    "person",
    "rider",
    "motorcycle",
    "bicycle",
}

CLASS_LABELS_KO = {
    "road": "도로",
    "sidewalk": "보도",
    "building": "건물",
    "wall": "벽",
    "fence": "울타리",
    "pole": "기둥",
    "traffic_light": "신호등",
    "traffic_sign": "표지판",
    "vegetation": "식생",
    "terrain": "지형",
    "sky": "하늘",
    "person": "보행자",
    "rider": "탑승자",
    "car": "승용차",
    "truck": "트럭",
    "bus": "버스",
    "train": "기차",
    "motorcycle": "오토바이",
    "bicycle": "자전거",
}

CLASS_LABELS_EN = {
    "road": "Road",
    "sidewalk": "Sidewalk",
    "building": "Building",
    "wall": "Wall",
    "fence": "Fence",
    "pole": "Pole",
    "traffic_light": "Traffic Light",
    "traffic_sign": "Traffic Sign",
    "vegetation": "Vegetation",
    "terrain": "Terrain",
    "sky": "Sky",
    "person": "Person",
    "rider": "Rider",
    "car": "Car",
    "truck": "Truck",
    "bus": "Bus",
    "train": "Train",
    "motorcycle": "Motorcycle",
    "bicycle": "Bicycle",
}


def _apply_style(lang: str) -> None:
    font_stack = ["Malgun Gothic", "DejaVu Sans"] if lang == "ko" else ["Segoe UI", "DejaVu Sans", "Arial"]
    plt.rcParams.update(
        {
            "font.family": font_stack,
            "axes.unicode_minus": False,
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
            "grid.linewidth": 0.75,
            "grid.alpha": 0.85,
            "text.color": PALETTE["ink"],
        }
    )


def _add_footer_banner(fig: plt.Figure, text: str, *, y: float = 0.028, h: float = 0.068, fontsize: float = 9.0) -> None:
    banner = FancyBboxPatch(
        (0.035, y),
        0.93,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        transform=fig.transFigure,
        facecolor=PALETTE["banner_bg"],
        edgecolor="none",
        zorder=10,
    )
    fig.patches.append(banner)
    fig.text(
        0.50,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=PALETTE["banner_text"],
        zorder=11,
    )


def plot_pareto_frontier(v5: dict[str, Any], out_path: Path, lang: str) -> None:
    """Clean 2-panel Pareto figure: (A) Non-overlapping FP32->INT8 trajectories, (B) Gate D criteria."""
    _apply_style(lang)
    candidates = v5["gate_d_pareto_384x768"]["candidates"]
    names = {
        "mobilenetv4_medium_in12k": "MobileNetV4-Medium",
        "hgnetv2_b2": "HGNetV2-B2",
        "hgnetv2_b1": "HGNetV2-B1",
        "hgnetv2_b0": "HGNetV2-B0",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.9), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(left=0.07, right=0.96, top=0.77, bottom=0.22, wspace=0.28)

    # Panel A: Clean FP32 -> INT8 scatter with curved non-crossing arrows and concise labels
    for row in candidates:
        arch = row["arch"]
        passed = bool(row["gate_d_passed"])
        color = PALETTE["primary"] if passed else PALETTE["danger"]
        x0, x1 = row["fp32_cpu_ms"], row["int8_cpu_ms"]
        y0, y1 = row["fp32_miou_pct"], row["int8_miou_pct"]

        ax1.scatter(x0, y0, s=95, facecolor=PALETTE["surface"], edgecolor=color, linewidth=2.0, zorder=4)
        ax1.scatter(x1, y1, s=165 if passed else 125, marker="D" if passed else "X", color=color, edgecolor="#FFFFFF", linewidth=1.0, zorder=5)

        rad = 0.25 if arch == "mobilenetv4_medium_in12k" else 0.0
        ax1.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=2.0, shrinkA=7, shrinkB=8, connectionstyle=f"arc3,rad={rad}"),
            zorder=3,
        )

    # Carefully placed clean labels with generous whitespace (zero collisions)
    label_pos = {
        "mobilenetv4_medium_in12k": (
            (22.26, 68.56),
            (16.0, 71.9),
            "MobileNetV4-Medium\nINT8 68.56% | 22.3 ms" if lang == "en" else "MobileNetV4-Medium (통과)\nINT8 68.56% | 22.3 ms (44.9 FPS)",
            PALETTE["primary"],
            PALETTE["highlight_bg"],
        ),
        "hgnetv2_b2": (
            (49.72, 69.90),
            (47.5, 72.7),
            "HGNetV2-B2\nINT8 69.90% | 49.7 ms" if lang == "en" else "HGNetV2-B2 (차단)\nINT8 69.90% | 49.7 ms",
            PALETTE["danger"],
            "#FEF2F2",
        ),
        "hgnetv2_b1": (
            (40.08, 66.89),
            (46.5, 66.6),
            "HGNetV2-B1\nINT8 66.89% | 40.1 ms" if lang == "en" else "HGNetV2-B1 (차단)\nINT8 66.89% | 40.1 ms",
            PALETTE["danger"],
            "#FEF2F2",
        ),
        "hgnetv2_b0": (
            (30.84, 65.64),
            (15.5, 65.2),
            "HGNetV2-B0\nINT8 65.64% | 30.8 ms" if lang == "en" else "HGNetV2-B0 (차단)\nINT8 65.64% | 30.8 ms",
            PALETTE["danger"],
            "#FEF2F2",
        ),
    }

    for arch, (xy, xytext, text, edge, bg) in label_pos.items():
        ax1.annotate(
            text,
            xy=xy,
            xytext=xytext,
            fontsize=8.3,
            fontweight="bold" if arch == "mobilenetv4_medium_in12k" else "normal",
            color=PALETTE["ink"],
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.38", facecolor=bg, edgecolor=edge, lw=1.15),
            arrowprops=dict(arrowstyle="-", color=edge, lw=1.0, alpha=0.8),
            zorder=6,
        )

    handles = [
        Line2D([0], [0], marker="o", color="w", label="FP32 ONNX", markerfacecolor=PALETTE["surface"], markeredgecolor=PALETTE["ink"], markersize=7.5, markeredgewidth=1.8),
        Line2D([0], [0], marker="D", color="w", label="INT8 (Gate D Pass)" if lang == "en" else "INT8 (Gate D 통과)", markerfacecolor=PALETTE["primary"], markersize=8),
        Line2D([0], [0], marker="X", color="w", label="INT8 (Blocked)" if lang == "en" else "INT8 (기준 미달 차단)", markerfacecolor=PALETTE["danger"], markersize=8),
    ]
    ax1.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, frameon=False, fontsize=8.3, handletextpad=0.4, columnspacing=1.1)

    ax1.set_xlim(13.5, 68.5)
    ax1.set_ylim(64.0, 74.6)
    ax1.set_xlabel("CPU 4-Thread p50 Latency (ms, lower is faster)" if lang == "en" else "CPU 4스레드 중앙 지연 시간 (ms, 낮을수록 빠름)", fontsize=9.4, fontweight="bold", labelpad=7)
    ax1.set_ylabel("Validation mIoU (%, 384x768)" if lang == "en" else "검증 mIoU (%, 384x768)", fontsize=9.4, fontweight="bold", labelpad=7)
    ax1.set_title("A. FP32 to INT8 Accuracy-Latency Shift" if lang == "en" else "A. FP32 -> INT8 정확도 및 지연 변화", fontsize=10.8, fontweight="bold", pad=26, loc="left")
    ax1.grid(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Gate D PTQ Drop Comparison with clear 1.5%p limit line
    order = ["mobilenetv4_medium_in12k", "hgnetv2_b2", "hgnetv2_b0", "hgnetv2_b1"]
    row_map = {r["arch"]: r for r in candidates}
    y = np.arange(len(order))[::-1]
    drops = [row_map[k]["ptq_drop_pp"] for k in order]
    speedups = [row_map[k]["cpu_speedup"] for k in order]
    bar_colors = [PALETTE["primary"] if row_map[k]["gate_d_passed"] else PALETTE["danger"] for k in order]
    y_labels = [names[k] for k in order]

    bars = ax2.barh(y, drops, height=0.52, color=bar_colors, edgecolor="#FFFFFF", zorder=3)
    ax2.axvline(1.5, color=PALETTE["primary_dark"], linestyle="--", linewidth=1.4, zorder=4)
    ax2.text(
        1.56,
        3.42,
        "Gate Limit <= 1.5%p" if lang == "en" else "허용 상한 <= 1.5%p",
        fontsize=8.2,
        fontweight="bold",
        color=PALETTE["primary_dark"],
        ha="left",
        va="center",
    )

    for yi, drop, sp, arch in zip(y, drops, speedups, order):
        passed = row_map[arch]["gate_d_passed"]
        tag = ("PASS" if passed else "FAIL") if lang == "en" else ("통과" if passed else "차단")
        ax2.text(
            drop + 0.14,
            yi,
            f"-{drop:.2f}%p  |  {sp:.2f}x  [{tag}]" if lang == "en" else f"-{drop:.2f}%p | {sp:.2f}배 [{tag}]",
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold" if passed else "normal",
            color=PALETTE["primary_dark"] if passed else PALETTE["danger"],
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=2.0),
            zorder=6,
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(y_labels, fontsize=8.8, fontweight="bold")
    ax2.set_xlim(0.0, 6.45)
    ax2.set_ylim(-0.6, 3.75)
    ax2.set_xlabel("Static INT8 mIoU Drop (%p, lower is better)" if lang == "en" else "정적 INT8 mIoU 손실 (%p, 낮을수록 우수)", fontsize=9.4, fontweight="bold", labelpad=7)
    ax2.set_title("B. Gate D Drop and CPU Speedup Audit" if lang == "en" else "B. Gate D 손실 상한 및 CPU 가속 심사", fontsize=10.8, fontweight="bold", pad=26, loc="left")
    ax2.grid(axis="x")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    if lang == "ko":
        fig.suptitle("4-백본 정적 INT8 파레토 선정 (Gate D)", x=0.04, y=0.95, ha="left", fontsize=14.0, fontweight="bold", color=PALETTE["primary_dark"])
        fig.text(0.04, 0.892, "정확도 보존(손실 1.5%p 이하)과 실제 CPU 가속(1.15배 이상)을 모두 충족한 백본만 배포 후보로 채택", fontsize=9.4, color=PALETTE["muted"])
        _add_footer_banner(fig, "단독 통과: MobileNetV4-Medium (INT8 22.3 ms / 44.9 FPS, -0.76%p, 1.71배) | HGNetV2 계열 3종은 -2.95 ~ -3.97%p 하락으로 차단")
    else:
        fig.suptitle("4-Backbone Static INT8 Pareto Selection (Gate D)", x=0.04, y=0.95, ha="left", fontsize=14.0, fontweight="bold", color=PALETTE["primary_dark"])
        fig.text(0.04, 0.892, "Only backbones meeting both INT8 accuracy retention (<= 1.5%p drop) and real CPU speedup (>= 1.15x) pass Gate D", fontsize=9.4, color=PALETTE["muted"])
        _add_footer_banner(fig, "Gate D Winner: MobileNetV4-Medium (INT8 22.3 ms / 44.9 FPS, -0.76%p drop, 1.71x speedup) | HGNetV2 blocked (-2.95 to -3.97%p)")

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_progression_and_dg(v5: dict[str, Any], master: dict[str, Any], out_path: Path, lang: str) -> None:
    """Clean 2-panel progression (5 bars) and cross-domain generalization (6 bars)."""
    _apply_style(lang)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.9), dpi=220, gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.subplots_adjust(left=0.068, right=0.968, top=0.78, bottom=0.24, wspace=0.24)

    # Panel A: 5 crisp bars
    if lang == "ko":
        models = ["v4 Clean\nINT8 (384)", "v5 사후 QAT\nINT8 (기각)", "v5 베이스라인\nFP32 (512)", "v5 Direct\nINT8 (512)", "v5 WiSE-FT\nFP32 (512)"]
    else:
        models = ["v4 Clean\nINT8 (384)", "v5 Post-hoc\nQAT INT8", "v5 Baseline\nFP32 (512)", "v5 Direct\nINT8 (512)", "v5 WiSE-FT\nFP32 (512)"]

    vals = [
        master["locked_eval_models"]["mobilenetv4_medium_int8"]["miou_pct"],
        v5["locked_eval_512x1024"]["flagship_qat_int8_comparison"]["miou_percent"],
        v5["paired_bootstrap_95ci"]["miou_a_pct"],
        v5["locked_eval_512x1024"]["flagship_direct_ptq_int8"]["miou_percent"],
        v5["locked_eval_512x1024"]["flagship_wiseft_fp32"]["miou_percent"],
    ]
    colors = [PALETTE["slate"], PALETTE["amber"], PALETTE["slate_light"], PALETTE["secondary"], PALETTE["primary"]]
    x1 = np.arange(len(models))

    ax1.axhline(71.22, color=PALETTE["slate"], linestyle=":", linewidth=1.2, alpha=0.85, zorder=2)
    bars1 = ax1.bar(x1, vals, width=0.56, color=colors, edgecolor="#FFFFFF", linewidth=1.0, zorder=3)
    for bar, val in zip(bars1, vals):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 0.45, f"{val:.2f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PALETTE["ink"])

    # Clean floating pill above final two bars (no crossing arrows)
    badge1 = "+2.48%p vs 베이스라인\n95% CI [+1.77, +3.31] | p < 0.0001" if lang == "ko" else "+2.48%p vs Baseline\n95% CI [+1.77, +3.31] | p < 0.0001"
    ax1.text(
        3.35,
        78.3,
        badge1,
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["primary_dark"],
        bbox=dict(boxstyle="round,pad=0.40", facecolor=PALETTE["highlight_bg"], edgecolor=PALETTE["primary"], lw=1.15),
    )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(models, fontsize=8.5)
    ax1.set_ylim(63.0, 81.2)
    ax1.set_ylabel("Cityscapes Locked Eval mIoU (%)" if lang == "en" else "Cityscapes Locked Eval mIoU (%)", fontsize=9.4, fontweight="bold", labelpad=7)
    ax1.set_title("A. Locked Eval Progression (500 imgs)" if lang == "en" else "A. Locked Eval 500장 성능 변화", fontsize=10.8, fontweight="bold", pad=12, loc="left")
    ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Cross-domain generalization
    if lang == "ko":
        domains = ["Cityscapes\n512x1024", "동일 해상도\n384x768", "KITTI 200\n제로샷", "CS-C\n미학습 11종", "CS-C\n전체 15종", "CS-C\n유사 4종"]
    else:
        domains = ["Cityscapes\n512x1024", "Parity\n384x768", "KITTI 200\nZero-Shot", "CS-C\nUnseen-11", "CS-C\nAll-15", "CS-C\nSeen-4"]

    d_vals = [
        v5["locked_eval_512x1024"]["flagship_wiseft_fp32"]["miou_percent"],
        v5["locked_eval_384x768_parity"]["miou_percent"],
        v5["zero_shot_kitti_200"]["miou_percent"],
        v5["cityscapes_c_15x5"]["mean_unseen_11_pct"],
        v5["cityscapes_c_15x5"]["mean_all_pct"],
        v5["cityscapes_c_15x5"]["mean_seen_4_pct"],
    ]
    d_colors = [PALETTE["primary"], PALETTE["secondary"], "#2E6A4F", PALETTE["accent_soft"], PALETTE["slate"], PALETTE["slate_light"]]
    x2 = np.arange(len(domains))
    bars2 = ax2.bar(x2, d_vals, width=0.56, color=d_colors, edgecolor="#FFFFFF", linewidth=1.0, zorder=3)
    for bar, val in zip(bars2, d_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 1.3, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=PALETTE["ink"])

    badge2 = "KITTI v4 대비 +6.31%p\n안전 클래스 45.31% (+12.22%p)" if lang == "ko" else "+6.31%p vs v4 KITTI (51.32%)\nSafety 45.31% (+12.22%p)"
    ax2.text(
        3.85,
        74.5,
        badge2,
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["primary_dark"],
        bbox=dict(boxstyle="round,pad=0.40", facecolor=PALETTE["highlight_bg"], edgecolor=PALETTE["primary"], lw=1.15),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(domains, fontsize=8.4)
    ax2.set_ylim(0.0, 86.0)
    ax2.set_ylabel("mIoU (%)", fontsize=9.4, fontweight="bold", labelpad=7)
    ax2.set_title("B. Zero-Shot Transfer and Corruption Stress" if lang == "en" else "B. 제로샷 전이 및 악천후 일반화", fontsize=10.8, fontweight="bold", pad=12, loc="left")
    ax2.grid(axis="y")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    if lang == "ko":
        fig.suptitle("v5 플래그십 성능, 양자화 복원 및 외부 도메인 일반화", x=0.04, y=0.95, ha="left", fontsize=14.0, fontweight="bold", color=PALETTE["primary_dark"])
        fig.text(0.04, 0.892, "Direct 혼합 정밀도 PTQ가 WiSE-FT 병합 분지를 보존(73.06%)해 사후 QAT(69.69%) 대비 +3.37%p 우위 달성", fontsize=9.4, color=PALETTE["muted"])
        _add_footer_banner(fig, "MobileNetV4-Medium (7.94M): FP32 73.70% | Direct INT8 73.06% (8.31 MiB, 40.8 ms) | KITTI 57.63% | CS-C 미학습 11종 50.16%")
    else:
        fig.suptitle("v5 Flagship Performance, Quantization Recovery, and Generalization", x=0.04, y=0.95, ha="left", fontsize=14.0, fontweight="bold", color=PALETTE["primary_dark"])
        fig.text(0.04, 0.892, "Direct Mixed-Precision PTQ preserves the WiSE-FT basin (73.06%, -0.65%p), beating post-hoc QAT (69.69%) by +3.37%p", fontsize=9.4, color=PALETTE["muted"])
        _add_footer_banner(fig, "MobileNetV4-Medium (7.94M): FP32 73.70% | Direct INT8 73.06% (8.31 MiB, 40.8 ms) | KITTI 57.63% | CS-C Unseen-11 50.16%")

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_ood_and_calibration(v5: dict[str, Any], out_path: Path, lang: str) -> None:
    """Clean 2-panel SMIYC OOD detection + Temperature calibration."""
    _apply_style(lang)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.9), dpi=220, gridspec_kw={"width_ratios": [1.42, 1.0]})
    fig.subplots_adjust(left=0.068, right=0.968, top=0.78, bottom=0.23, wspace=0.24)

    ood = v5["ood_smiyc"]
    methods = ["msp", "sml", "max_logit", "energy"]
    method_labels = ["MSP\n(T = 0.88)", "SML", "MaxLogit", "Energy"]
    obs = [ood["RoadObstacle21"][m]["auroc"] * 100.0 for m in methods]
    ano = [ood["RoadAnomaly21"][m]["auroc"] * 100.0 for m in methods]

    x = np.arange(len(methods))
    w = 0.36
    l_obs = "RoadObstacle21 (30장)" if lang == "ko" else "RoadObstacle21 (30 frames)"
    l_ano = "RoadAnomaly21 (10장)" if lang == "ko" else "RoadAnomaly21 (10 frames)"
    b1 = ax1.bar(x - w / 2, obs, width=w, color=PALETTE["primary"], label=l_obs, edgecolor="#FFFFFF", zorder=3)
    b2 = ax1.bar(x + w / 2, ano, width=w, color=PALETTE["accent_soft"], label=l_ano, edgecolor="#FFFFFF", zorder=3)

    for bar, val in zip(b1, obs):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=PALETTE["primary_dark"])
    for bar, val in zip(b2, ano):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=PALETTE["muted"])

    # Clean floating info card in open center-top space
    ax1.text(
        1.15,
        102.0,
        "RoadObstacle21 MSP\nFPR@95 = 5.50% | AP = 46.22%",
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["primary_dark"],
        bbox=dict(boxstyle="round,pad=0.38", facecolor=PALETTE["highlight_bg"], edgecolor=PALETTE["primary"], lw=1.15),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(method_labels, fontsize=9.0)
    ax1.set_ylim(0.0, 120.0)
    ax1.set_ylabel("픽셀 단위 OOD AUROC (%)" if lang == "ko" else "Pixel-Level OOD AUROC (%)", fontsize=9.4, fontweight="bold", labelpad=7)
    ax1.set_title("A. 실제 SMIYC 무학습 OOD 이상 탐지" if lang == "ko" else "A. Training-Free OOD Detection on Real SMIYC", fontsize=10.8, fontweight="bold", pad=12, loc="left")
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=PALETTE["border"], fontsize=8.4)
    ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Temperature calibration with clean horizontal drop badge
    cal = v5["temperature_calibration"]
    ece_b = cal["ece_before"] * 100.0
    ece_a = cal["ece_after"] * 100.0
    x2 = np.arange(2)
    ax2.bar(x2, [ece_b, ece_a], width=0.46, color=[PALETTE["slate"], PALETTE["primary"]], edgecolor="#FFFFFF", zorder=3)

    ax2.text(0, ece_b + 0.06, f"{ece_b:.2f}%\n(ECE {cal['ece_before']:.4f})", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PALETTE["ink"])
    ax2.text(1, ece_a + 0.06, f"{ece_a:.2f}%\n(ECE {cal['ece_after']:.4f})", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PALETTE["primary_dark"])

    # Clean curved arrow bridging bar 0 right side down to bar 1 top (well below the badge)
    ax2.annotate(
        "",
        xy=(0.94, ece_a + 0.30),
        xytext=(0.27, ece_b - 0.12),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["primary"], lw=1.6, connectionstyle="arc3,rad=-0.22"),
        zorder=4,
    )
    cal_badge = f"ECE -{cal['ece_reduction_pct']:.1f}% 감소\nmIoU 변화 0.00%p | AURC 0.0044" if lang == "ko" else f"-{cal['ece_reduction_pct']:.1f}% ECE\n0.00%p mIoU delta | AURC 0.0044"
    ax2.text(
        0.88,
        1.52,
        cal_badge,
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color=PALETTE["primary_dark"],
        bbox=dict(boxstyle="round,pad=0.40", facecolor=PALETTE["highlight_bg"], edgecolor=PALETTE["primary"], lw=1.15),
        zorder=5,
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(
        ["보정 전\n(T = 1.00)", f"검증 전용 보정\n(T* = {cal['temperature']:.2f})"] if lang == "ko" else ["Before\n(T = 1.00)", f"Validation-Fitted\n(T* = {cal['temperature']:.2f})"],
        fontsize=9.0,
    )
    ax2.set_xlim(-0.55, 1.55)
    ax2.set_ylim(0.0, 1.82)
    ax2.set_ylabel("Locked Eval ECE (%, 낮을수록 우수)" if lang == "ko" else "Locked Eval ECE (%, lower is better)", fontsize=9.4, fontweight="bold", labelpad=7)
    ax2.set_title("B. 검증 전용 사후 온도 보정" if lang == "ko" else "B. Post-Hoc Probability Calibration", fontsize=10.8, fontweight="bold", pad=12, loc="left")
    ax2.grid(axis="y")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    if lang == "ko":
        fig.suptitle("신뢰성 검증: 실제 SMIYC OOD 탐지 및 확률 보정", x=0.04, y=0.95, ha="left", fontsize=14.0, fontweight="bold", color=PALETTE["primary_dark"])
        fig.text(0.04, 0.892, "추가 OOD 헤드나 지연 증가 없이 보정된 소프트맥스 확률만으로 도로 장애물 98.49% AUROC 달성", fontsize=9.4, color=PALETTE["muted"])
        _add_footer_banner(fig, "검증 전용 T* = 0.88 적용 시 ECE 78.5% 감소 (0.0130 -> 0.0028) | RoadObstacle21 AUROC 98.49% (FPR@95 5.50%)")
    else:
        fig.suptitle("Reliability Audit: Real SMIYC OOD Detection and Calibration", x=0.04, y=0.95, ha="left", fontsize=14.0, fontweight="bold", color=PALETTE["primary_dark"])
        fig.text(0.04, 0.892, "Calibrated softmax confidence achieves 98.49% AUROC (5.50% FPR@95) on RoadObstacle21 with zero extra latency", fontsize=9.4, color=PALETTE["muted"])
        _add_footer_banner(fig, "Validation T* = 0.88 cuts ECE by 78.5% (0.0130 -> 0.0028) | RoadObstacle21 MSP AUROC 98.49% (FPR@95 5.50%)")

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_per_class_iou(v5: dict[str, Any], out_path: Path, lang: str) -> None:
    """Spacious 19-class FP32 vs Direct INT8 comparison with clean right-aligned value column."""
    _apply_style(lang)
    fp32_cls = v5["locked_eval_512x1024"]["flagship_wiseft_fp32"]["per_class_iou"]
    int8_cls = v5["locked_eval_512x1024"]["flagship_direct_ptq_int8"]["per_class_iou"]
    labels_map = CLASS_LABELS_KO if lang == "ko" else CLASS_LABELS_EN

    safety_order = sorted([c for c in fp32_cls if c in SAFETY_CLASSES], key=lambda c: fp32_cls[c], reverse=True)
    other_order = sorted([c for c in fp32_cls if c not in SAFETY_CLASSES], key=lambda c: fp32_cls[c], reverse=True)
    ordered = safety_order + other_order

    y = np.arange(len(ordered))[::-1].astype(float)
    # Add a clear visual gap between the 6 safety classes and 13 general classes
    y[: len(safety_order)] += 0.65

    fp32_vals = [fp32_cls[c] * 100.0 for c in ordered]
    int8_vals = [int8_cls[c] * 100.0 for c in ordered]
    y_labels = [
        f"{labels_map[c]}  [안전]" if (lang == "ko" and c in SAFETY_CLASSES) else (f"{labels_map[c]} [Safety]" if c in SAFETY_CLASSES else labels_map[c])
        for c in ordered
    ]

    fig, ax = plt.subplots(figsize=(11.6, 8.9), dpi=220)
    fig.subplots_adjust(left=0.19, right=0.84, top=0.84, bottom=0.17)

    split_y = len(other_order) - 0.18
    ax.axhspan(split_y, y[0] + 0.65, color=PALETTE["highlight_bg"], alpha=0.58, zorder=1)
    ax.axhline(split_y, color=PALETTE["primary"], linestyle="--", linewidth=1.1, alpha=0.8, zorder=2)

    h = 0.36
    lbl_fp32 = "v5 WiSE-FT FP32 (73.70% mIoU, 안전 65.79%)" if lang == "ko" else "v5 WiSE-FT FP32 (73.70% mIoU, Safety 65.79%)"
    lbl_int8 = "v5 Direct INT8 (73.06% mIoU, 안전 65.42%, 8.31 MiB)" if lang == "ko" else "v5 Direct INT8 (73.06% mIoU, Safety 65.42%, 8.31 MiB)"
    ax.barh(y + h / 2, fp32_vals, height=h, color=PALETTE["primary"], label=lbl_fp32, zorder=3)
    ax.barh(y - h / 2, int8_vals, height=h, color=PALETTE["accent_soft"], label=lbl_int8, zorder=3)

    # Clean aligned right-side data table column
    ax.text(103.5, y[0] + 0.95, "FP32   |   INT8", ha="left", va="bottom", fontsize=8.4, fontweight="bold", color=PALETTE["primary_dark"], clip_on=False)
    for yi, fv, iv, name in zip(y, fp32_vals, int8_vals, ordered):
        ax.text(
            103.5,
            yi,
            f"{fv:5.1f}%  |  {iv:5.1f}%",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if name in SAFETY_CLASSES else "normal",
            color=PALETTE["primary_dark"] if name in SAFETY_CLASSES else PALETTE["ink"],
            clip_on=False,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(y_labels, fontsize=9.0)
    for tick, name in zip(ax.get_yticklabels(), ordered):
        if name in SAFETY_CLASSES:
            tick.set_fontweight("bold")
            tick.set_color(PALETTE["primary_dark"])

    ax.set_xlim(0.0, 102.0)
    ax.set_ylim(-0.75, y[0] + 0.85)
    ax.set_xlabel("Cityscapes Locked Eval 클래스별 IoU (%, 512x1024, 500장)" if lang == "ko" else "Cityscapes Locked Eval Per-Class IoU (%, 512x1024, 500 imgs)", fontsize=9.6, fontweight="bold", labelpad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.072), ncol=2, frameon=False, fontsize=8.6)
    ax.grid(axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if lang == "ko":
        fig.suptitle("19클래스 Locked Eval IoU: FP32 대 Direct 혼합 정밀도 INT8", x=0.04, y=0.96, ha="left", fontsize=14.0, fontweight="bold", color=PALETTE["primary_dark"])
        fig.text(0.04, 0.922, "희소 대형 차량(트럭 73.8%, 버스 82.9%, 기차 71.0%)을 복원하고 안전 핵심 6클래스의 INT8 손실을 -0.37%p로 억제", fontsize=9.2, color=PALETTE["muted"])
        _add_footer_banner(fig, "안전 핵심 6클래스 평균: FP32 65.79% (v4 84.6M 교사 65.57% 추월) | Direct INT8 65.42% (-0.37%p) | 픽셀 정확도 95.07%", y=0.025, h=0.062)
    else:
        fig.suptitle("19-Class Locked Eval IoU: FP32 vs Direct Mixed-Precision INT8", x=0.04, y=0.96, ha="left", fontsize=14.0, fontweight="bold", color=PALETTE["primary_dark"])
        fig.text(0.04, 0.922, "Recovers rare vehicles (truck 73.8%, bus 82.9%, train 71.0%) while limiting safety 6-class INT8 drop to -0.37%p", fontsize=9.2, color=PALETTE["muted"])
        _add_footer_banner(fig, "Safety 6-Class Mean: FP32 65.79% (exceeds v4 84.6M teacher 65.57%) | Direct INT8 65.42% (-0.37%p) | Pixel Acc 95.07%", y=0.025, h=0.062)

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def localize_korean_road_overlay() -> None:
    """Create a Korean-header version of kd-road-overlays-noise.png from the original EN backup."""
    src_en = FIG_EN_DIR / "kd-road-overlays-noise.png"
    dst_ko = FIG_KO_DIR / "kd-road-overlays-noise.png"
    if not src_en.is_file():
        return

    img = Image.open(src_en).convert("RGB")
    arr = np.asarray(img)
    w, h = img.size
    # Detect exact top edge of the first photo row (where >70% of horizontal pixels are non-white)
    non_white_frac = (arr.mean(axis=2) < 245).mean(axis=1)
    photo_rows = np.where((np.arange(h) > 60) & (non_white_frac > 0.70))[0]
    strip_h = int(photo_rows[0] - 2) if len(photo_rows) > 0 else int(h * 0.082)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, w, strip_h], fill=(244, 247, 242))

    font_path = Path(r"C:\Windows\Fonts\malgunbd.ttf")
    if not font_path.exists():
        font_path = Path(r"C:\Windows\Fonts\malgun.ttf")
    font = ImageFont.truetype(str(font_path), size=max(26, int(w * 0.0155)))

    headers = [
        "센서 노이즈 입력",
        "정답 마스크 (GT)",
        "무증류 베이스라인",
        "일반 증류 INT8",
        "강건성 증류 INT8",
    ]
    col_w = w / 5.0
    for idx, title in enumerate(headers):
        cx = int(col_w * (idx + 0.5))
        bbox = draw.textbbox((0, 0), title, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        color = (27, 51, 24) if idx == 4 else (24, 34, 24)
        draw.text((cx - tw // 2, (strip_h - th) // 2 - 2), title, fill=color, font=font)

    img.save(dst_ko, format="PNG", optimize=True)


def write_bilingual_thumbnails(v5: dict[str, Any]) -> None:
    """Write spacious, clean 1200x760 KO & EN hero SVGs with short lines and consistent spacing."""
    FIG_EN_DIR.mkdir(parents=True, exist_ok=True)
    fp32_m = v5["locked_eval_512x1024"]["flagship_wiseft_fp32"]["miou_percent"]
    fp32_s = v5["locked_eval_512x1024"]["flagship_wiseft_fp32"]["safety_critical_miou_percent"]
    int8_m = v5["locked_eval_512x1024"]["flagship_direct_ptq_int8"]["miou_percent"]
    int8_s = v5["locked_eval_512x1024"]["flagship_direct_ptq_int8"]["safety_critical_miou_percent"]
    int8_ms = v5["direct_ptq_cpu_benchmark_512x1024"]["latency_ms"]["p50"]
    kitti_m = v5["zero_shot_kitti_200"]["miou_percent"]
    ood_obs = v5["ood_smiyc"]["RoadObstacle21"]["msp"]["auroc"] * 100.0
    ece_after = v5["temperature_calibration"]["ece_after"]

    ko_font = "'Noto Sans KR','Malgun Gothic','Apple SD Gothic Neo',sans-serif"
    en_font = "'Segoe UI','Helvetica Neue',Arial,sans-serif"

    svg_ko = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="760" viewBox="0 0 1200 760" role="img" aria-label="자율주행 세그멘테이션 지식 증류 요약 카드">
  <defs>
    <linearGradient id="bgKo" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F6F9F4"/>
      <stop offset="100%" stop-color="#ECF3E9"/>
    </linearGradient>
    <linearGradient id="topBarKo" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#1B3318"/>
      <stop offset="100%" stop-color="#2B4C27"/>
    </linearGradient>
  </defs>
  <rect width="1200" height="760" fill="url(#bgKo)"/>
  <rect width="1200" height="10" fill="url(#topBarKo)"/>

  <rect x="48" y="34" width="290" height="32" rx="16" fill="#E3EFE0" stroke="#2B4C27" stroke-width="1.2"/>
  <text x="193" y="55" text-anchor="middle" fill="#1B3318" font-family="{ko_font}" font-size="12.5" font-weight="700">자율주행 비전 | 지식 증류 v5</text>

  <text x="48" y="112" fill="#182218" font-family="{ko_font}" font-size="34" font-weight="800">자율주행 세그멘테이션 지식 증류</text>
  <text x="48" y="146" fill="#4D5C4C" font-family="{ko_font}" font-size="17.5">3-교사 앙상블에서 7.94M MobileNetV4-Medium INT8 실시간 배포까지</text>

  <!-- Left Pipeline Column (x=48..552, w=504) -->
  <rect x="48" y="178" width="504" height="456" rx="18" fill="#FFFFFF" stroke="#D5E0D0" stroke-width="1.5"/>
  <text x="76" y="214" fill="#2B4C27" font-family="{ko_font}" font-size="13" font-weight="700">증류 및 양자화 파이프라인 (Cityscapes 512x1024)</text>

  <rect x="76" y="236" width="448" height="108" rx="13" fill="#F4F7F2" stroke="#C8D7C3" stroke-width="1.2"/>
  <text x="98" y="264" fill="#2B4C27" font-family="{ko_font}" font-size="12" font-weight="700">STEP 1 | 3-교사 앙상블 (확률 공간 블렌딩)</text>
  <text x="98" y="294" fill="#182218" font-family="{ko_font}" font-size="17" font-weight="700">EoMT-L + OneFormer-Swin-L + SegFormer-B5</text>
  <text x="98" y="322" fill="#4D5C4C" font-family="{ko_font}" font-size="13.5">검증 상한 90.34% mIoU (안전 84.83%)</text>

  <line x1="300" y1="348" x2="300" y2="386" stroke="#2B4C27" stroke-width="2.6"/>
  <polygon points="292,380 308,380 300,392" fill="#2B4C27"/>
  <text x="320" y="375" fill="#2B4C27" font-family="{ko_font}" font-size="12.5" font-weight="700">PM-CWD-LS + MGD + WiSE-FT</text>

  <rect x="76" y="398" width="448" height="122" rx="13" fill="#E3EFE0" stroke="#2B4C27" stroke-width="1.6"/>
  <text x="98" y="426" fill="#1B3318" font-family="{ko_font}" font-size="12" font-weight="700">STEP 2 | 경량 학생 및 Direct 혼합 정밀도 INT8</text>
  <text x="98" y="458" fill="#182218" font-family="{ko_font}" font-size="19" font-weight="800">MobileNetV4-Medium + SPPM (7.94M)</text>
  <text x="98" y="488" fill="#1B3318" font-family="{ko_font}" font-size="13.5" font-weight="700">8.31 MiB INT8 (교사 대비 38.9배 축소)</text>
  <text x="98" y="509" fill="#4D5C4C" font-family="{ko_font}" font-size="12.5">512x1024 CPU 40.8 ms (24.5 FPS) | WebGPU FP16 15.17 MiB</text>

  <rect x="76" y="544" width="448" height="64" rx="12" fill="#F4F7F2" stroke="#D5E0D0" stroke-width="1.2"/>
  <text x="300" y="572" text-anchor="middle" fill="#182218" font-family="{ko_font}" font-size="13.5" font-weight="700">SHA-256 동결 Locked Eval 500장 1회 평가</text>
  <text x="300" y="594" text-anchor="middle" fill="#4D5C4C" font-family="{ko_font}" font-size="12.5">Paired Bootstrap +2.48%p (95% CI, p &lt; 0.0001)</text>

  <!-- Right KPI Column (x=584..1152, w=568) -->
  <rect x="584" y="178" width="568" height="138" rx="16" fill="#FFFFFF" stroke="#D5E0D0" stroke-width="1.5"/>
  <text x="614" y="210" fill="#4D5C4C" font-family="{ko_font}" font-size="12.5" font-weight="700">01 | Cityscapes Locked Eval (512x1024, 500장)</text>
  <text x="614" y="252" fill="#182218" font-family="{ko_font}" font-size="27" font-weight="800">FP32 {fp32_m:.2f}% / INT8 {int8_m:.2f}%</text>
  <text x="614" y="288" fill="#2B4C27" font-family="{ko_font}" font-size="14" font-weight="700">안전 6클래스 {fp32_s:.2f}% (INT8 {int8_s:.2f}%) | 손실 -0.65%p</text>

  <rect x="584" y="336" width="568" height="138" rx="16" fill="#FFFFFF" stroke="#D5E0D0" stroke-width="1.5"/>
  <text x="614" y="368" fill="#4D5C4C" font-family="{ko_font}" font-size="12.5" font-weight="700">02 | 4-백본 파레토 및 양자화 검증</text>
  <text x="614" y="410" fill="#182218" font-family="{ko_font}" font-size="24" font-weight="800">MobileNetV4-Medium 단독 Gate D 통과</text>
  <text x="614" y="446" fill="#4D5C4C" font-family="{ko_font}" font-size="14">384x768 INT8 22.3 ms (1.71배) | Direct PTQ +3.37%p</text>

  <rect x="584" y="494" width="568" height="140" rx="16" fill="#E3EFE0" stroke="#2B4C27" stroke-width="1.8"/>
  <text x="614" y="526" fill="#1B3318" font-family="{ko_font}" font-size="12.5" font-weight="700">03 | 제로샷 전이, 확률 보정 및 OOD 탐지</text>
  <text x="614" y="568" fill="#182218" font-family="{ko_font}" font-size="26" font-weight="800">KITTI {kitti_m:.2f}% | OOD {ood_obs:.2f}%</text>
  <text x="614" y="604" fill="#1B3318" font-family="{ko_font}" font-size="13.8" font-weight="700">FPR@95 5.50% | ECE {ece_after:.4f} (-78.5%) | 미학습 11종 50.16%</text>

  <!-- Bottom Banner -->
  <rect x="48" y="658" width="1104" height="66" rx="14" fill="#1F3A1C"/>
  <text x="80" y="697" fill="#E8F2E6" font-family="{ko_font}" font-size="15.5" font-weight="700">Direct INT8 8.31 MiB ({int8_ms:.1f} ms) | WebGPU FP16 15.17 MiB | 3-시드 71.64% ± 1.12%</text>
  <text x="1120" y="697" text-anchor="end" fill="#BBD5B6" font-family="{ko_font}" font-size="14.5" font-weight="700">v5.0-models</text>
</svg>
"""

    svg_en = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="760" viewBox="0 0 1200 760" role="img" aria-label="Driving Segmentation Knowledge Distillation v5 Summary Card">
  <defs>
    <linearGradient id="bgEn" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F6F9F4"/>
      <stop offset="100%" stop-color="#ECF3E9"/>
    </linearGradient>
    <linearGradient id="topBarEn" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#1B3318"/>
      <stop offset="100%" stop-color="#2B4C27"/>
    </linearGradient>
  </defs>
  <rect width="1200" height="760" fill="url(#bgEn)"/>
  <rect width="1200" height="10" fill="url(#topBarEn)"/>

  <rect x="48" y="34" width="310" height="32" rx="16" fill="#E3EFE0" stroke="#2B4C27" stroke-width="1.2"/>
  <text x="203" y="55" text-anchor="middle" fill="#1B3318" font-family="{en_font}" font-size="12.5" font-weight="700">AUTONOMOUS DRIVING | EDGE KD v5</text>

  <text x="48" y="112" fill="#182218" font-family="{en_font}" font-size="34" font-weight="800">Driving Segmentation Knowledge Distillation</text>
  <text x="48" y="146" fill="#4D5C4C" font-family="{en_font}" font-size="17.5">3-Teacher Ensemble to 7.94M MobileNetV4-Medium INT8 Real-Time Edge Deployment</text>

  <!-- Left Pipeline Column (x=48..552, w=504) -->
  <rect x="48" y="178" width="504" height="456" rx="18" fill="#FFFFFF" stroke="#D5E0D0" stroke-width="1.5"/>
  <text x="76" y="214" fill="#2B4C27" font-family="{en_font}" font-size="13" font-weight="700">DISTILLATION &amp; QUANTIZATION PIPELINE (512x1024)</text>

  <rect x="76" y="236" width="448" height="108" rx="13" fill="#F4F7F2" stroke="#C8D7C3" stroke-width="1.2"/>
  <text x="98" y="264" fill="#2B4C27" font-family="{en_font}" font-size="12" font-weight="700">STEP 1 | 3-TEACHER ENSEMBLE (PROBABILITY BLEND)</text>
  <text x="98" y="294" fill="#182218" font-family="{en_font}" font-size="16.8" font-weight="700">EoMT-L + OneFormer-Swin-L + SegFormer-B5</text>
  <text x="98" y="322" fill="#4D5C4C" font-family="{en_font}" font-size="13.5">Validation ceiling 90.34% mIoU (Safety 84.83%)</text>

  <line x1="300" y1="348" x2="300" y2="386" stroke="#2B4C27" stroke-width="2.6"/>
  <polygon points="292,380 308,380 300,392" fill="#2B4C27"/>
  <text x="320" y="375" fill="#2B4C27" font-family="{en_font}" font-size="12.5" font-weight="700">PM-CWD-LS + MGD + WiSE-FT</text>

  <rect x="76" y="398" width="448" height="122" rx="13" fill="#E3EFE0" stroke="#2B4C27" stroke-width="1.6"/>
  <text x="98" y="426" fill="#1B3318" font-family="{en_font}" font-size="12" font-weight="700">STEP 2 | EDGE STUDENT &amp; DIRECT MIXED-PTQ INT8</text>
  <text x="98" y="458" fill="#182218" font-family="{en_font}" font-size="19" font-weight="800">MobileNetV4-Medium + SPPM (7.94M)</text>
  <text x="98" y="488" fill="#1B3318" font-family="{en_font}" font-size="13.5" font-weight="700">8.31 MiB INT8 (38.9x smaller than teacher)</text>
  <text x="98" y="509" fill="#4D5C4C" font-family="{en_font}" font-size="12.5">512x1024 CPU 40.8 ms (24.5 FPS) | WebGPU FP16 15.17 MiB</text>

  <rect x="76" y="544" width="448" height="64" rx="12" fill="#F4F7F2" stroke="#D5E0D0" stroke-width="1.2"/>
  <text x="300" y="572" text-anchor="middle" fill="#182218" font-family="{en_font}" font-size="13.5" font-weight="700">SHA-256 Frozen Locked Eval (500 imgs)</text>
  <text x="300" y="594" text-anchor="middle" fill="#4D5C4C" font-family="{en_font}" font-size="12.5">Paired Bootstrap +2.48%p (95% CI, p &lt; 0.0001)</text>

  <!-- Right KPI Column (x=584..1152, w=568) -->
  <rect x="584" y="178" width="568" height="138" rx="16" fill="#FFFFFF" stroke="#D5E0D0" stroke-width="1.5"/>
  <text x="614" y="210" fill="#4D5C4C" font-family="{en_font}" font-size="12.5" font-weight="700">01 | CITYSCAPES LOCKED EVAL (512x1024, 500 FRAMES)</text>
  <text x="614" y="252" fill="#182218" font-family="{en_font}" font-size="27" font-weight="800">FP32 {fp32_m:.2f}% / INT8 {int8_m:.2f}%</text>
  <text x="614" y="288" fill="#2B4C27" font-family="{en_font}" font-size="14" font-weight="700">Safety 6-Class {fp32_s:.2f}% (INT8 {int8_s:.2f}%) | Drop -0.65%p</text>

  <rect x="584" y="336" width="568" height="138" rx="16" fill="#FFFFFF" stroke="#D5E0D0" stroke-width="1.5"/>
  <text x="614" y="368" fill="#4D5C4C" font-family="{en_font}" font-size="12.5" font-weight="700">02 | 4-BACKBONE PARETO &amp; QUANTIZATION AUDIT</text>
  <text x="614" y="410" fill="#182218" font-family="{en_font}" font-size="23" font-weight="800">Only MobileNetV4-Medium Passes Gate D</text>
  <text x="614" y="446" fill="#4D5C4C" font-family="{en_font}" font-size="14">384x768 INT8 22.3 ms (1.71x) | Direct PTQ +3.37%p</text>

  <rect x="584" y="494" width="568" height="140" rx="16" fill="#E3EFE0" stroke="#2B4C27" stroke-width="1.8"/>
  <text x="614" y="526" fill="#1B3318" font-family="{en_font}" font-size="12.5" font-weight="700">03 | ZERO-SHOT TRANSFER, CALIBRATION &amp; OOD</text>
  <text x="614" y="568" fill="#182218" font-family="{en_font}" font-size="26" font-weight="800">KITTI {kitti_m:.2f}% | OOD {ood_obs:.2f}%</text>
  <text x="614" y="604" fill="#1B3318" font-family="{en_font}" font-size="13.8" font-weight="700">FPR@95 5.50% | ECE {ece_after:.4f} (-78.5%) | Unseen-11 50.16%</text>

  <!-- Bottom Banner -->
  <rect x="48" y="658" width="1104" height="66" rx="14" fill="#1F3A1C"/>
  <text x="80" y="697" fill="#E8F2E6" font-family="{en_font}" font-size="15.5" font-weight="700">Direct INT8 8.31 MiB ({int8_ms:.1f} ms) | WebGPU FP16 15.17 MiB | 3-Seed 71.64% ± 1.12%</text>
  <text x="1120" y="697" text-anchor="end" fill="#BBD5B6" font-family="{en_font}" font-size="14.5" font-weight="700">v5.0-models</text>
</svg>
"""

    (FIG_KO_DIR / "kd-thumbnail.svg").write_text(svg_ko, encoding="utf-8")
    (FIG_EN_DIR / "kd-thumbnail.svg").write_text(svg_en, encoding="utf-8")


def render_og_card_jpg(v5: dict[str, Any], out_path: Path) -> None:
    """Render crisp 1200x630 Korean Forest Green OpenGraph JPG using Noto Sans KR."""
    _apply_style("ko")
    fig = plt.figure(figsize=(12.0, 6.3), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1200)
    ax.set_ylim(0, 630)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0, 0), 1200, 630, boxstyle="square,pad=0", facecolor=PALETTE["canvas"], edgecolor="none"))
    ax.add_patch(FancyBboxPatch((0, 618), 1200, 12, boxstyle="square,pad=0", facecolor=PALETTE["primary"], edgecolor="none"))

    ax.add_patch(FancyBboxPatch((52, 540), 275, 36, boxstyle="round,pad=0.3,rounding_size=16", facecolor=PALETTE["highlight_bg"], edgecolor=PALETTE["primary"], linewidth=1.4))
    ax.text(189, 558, "자율주행 비전 | 지식 증류 v5", ha="center", va="center", fontsize=11.5, fontweight="bold", color=PALETTE["primary_dark"])

    ax.text(52, 488, "자율주행 세그멘테이션 지식 증류", ha="left", va="center", fontsize=33, fontweight="bold", color=PALETTE["ink"])
    ax.text(52, 444, "3-교사 앙상블(90.34%)에서 8.31 MiB MobileNetV4-Medium INT8 실시간 배포까지", ha="left", va="center", fontsize=15.0, color=PALETTE["muted"])

    cards = [
        (52, 200, 344, 204, "Cityscapes 512x1024", "73.70% / 73.06%", "FP32 / Direct INT8 Locked Eval\n안전 6클래스 65.79% (INT8 65.42%)\n베이스라인 대비 +2.48%p (p < 0.0001)", "#FFFFFF", PALETTE["border"]),
        (428, 200, 344, 204, "경량화 및 CPU 속도", "8.31 MiB | 40.8 ms", "512x1024 CPU 4스레드 24.5 FPS\n384x768 INT8 22.3 ms (1.71배 가속)\nWebGPU FP16 15.17 MiB 검증", "#FFFFFF", PALETTE["border"]),
        (804, 200, 344, 204, "제로샷 및 OOD 신뢰성", "57.63% | 98.49%", "KITTI 200 제로샷 57.63% (+6.31%p)\nRoadObstacle21 AUROC 98.49%\n검증 온도 보정 ECE 0.0028 (-78.5%)", PALETTE["highlight_bg"], PALETTE["primary"]),
    ]
    for x, y, w, h, tag, big, sub, bg, ec in cards:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=14", facecolor=bg, edgecolor=ec, linewidth=1.6))
        ax.text(x + 22, y + h - 30, tag, ha="left", va="center", fontsize=10.5, fontweight="bold", color=PALETTE["primary"])
        ax.text(x + 22, y + h - 78, big, ha="left", va="center", fontsize=22, fontweight="bold", color=PALETTE["ink"])
        ax.text(x + 22, y + 54, sub, ha="left", va="center", fontsize=10.8, linespacing=1.45, color=PALETTE["muted"])

    ax.add_patch(FancyBboxPatch((52, 48), 1096, 108, boxstyle="round,pad=0.3,rounding_size=14", facecolor=PALETTE["banner_bg"], edgecolor="none"))
    ax.text(84, 114, "MobileNetV4-Medium + SPPM (7.94M) | 교사 대비 38.9배 축소 | 4-백본 Gate D 단독 통과", ha="left", va="center", fontsize=14.2, fontweight="bold", color=PALETTE["banner_text"])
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
    FIG_KO_DIR.mkdir(parents=True, exist_ok=True)
    FIG_EN_DIR.mkdir(parents=True, exist_ok=True)

    for lang, out_dir in (("ko", FIG_KO_DIR), ("en", FIG_EN_DIR)):
        plot_pareto_frontier(v5, out_dir / "kd-v5-pareto-frontier.png", lang)
        plot_progression_and_dg(v5, master, out_dir / "kd-v5-progression-and-dg.png", lang)
        plot_ood_and_calibration(v5, out_dir / "kd-v5-ood-and-calibration.png", lang)
        plot_per_class_iou(v5, out_dir / "kd-v5-per-class.png", lang)

    localize_korean_road_overlay()
    write_bilingual_thumbnails(v5)
    render_og_card_jpg(v5, PORTFOLIO_OG_PATH)
    print("Generated full bilingual (KO + EN) Forest Green figures, overlays, SVGs, and OG card.")


if __name__ == "__main__":
    main()
