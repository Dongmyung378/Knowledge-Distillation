"""Build the reproducible L4 notebook from Python source."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_NOTEBOOK = REPO_ROOT / "notebooks" / "driving_seg_kd_l4.ipynb"


def _md(text: str) -> dict[str, Any]:
    lines = [line + "\n" for line in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def _code(text: str) -> dict[str, Any]:
    lines = [line + "\n" for line in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_notebook() -> dict[str, Any]:
    cells: list[dict[str, Any]] = [
        _md(
            """
# Driving Semantic Segmentation Knowledge Distillation

Reproducible notebook for the Cityscapes 512x1024 cross-architecture distillation study
(`EoMT-L + OneFormer-Swin-L + SegFormer-B5 -> MobileNetV4-Medium + SPPM`).

Set `RUN_MODE` in Cell 1:
- `verify_release`: downloads the `v5.0-models` ONNX artifacts, checks SHA-256 hashes, and benchmarks CPU latency.
- `train_full`: runs dataset preparation, teacher caching, ablation, 4-backbone Pareto selection, domain generalization, WiSE-FT merging, INT8/FP16 export, and locked evaluation.
"""
        ),
        _code(
            """
import os
import subprocess
import sys
from pathlib import Path

RUN_MODE = "verify_release"  # "verify_release" or "train_full"
REPO_URL = "https://github.com/Dongmyung378/Knowledge-Distillation.git"
WORK_DIR = Path("/content/seg_kd_v5")
REPO_DIR = WORK_DIR / "repo"
DATA_DIR = WORK_DIR / "data"
CACHE_DIR = WORK_DIR / "teacher_s4_cache"
OUTPUT_DIR = WORK_DIR / "runs" / "v5"
PLAN_PATH = REPO_DIR / "configs" / "l4-plan-v5.json"

for path in (WORK_DIR, DATA_DIR, CACHE_DIR, OUTPUT_DIR):
    path.mkdir(parents=True, exist_ok=True)

# Keep Hugging Face, PyTorch, and temp caches inside WORK_DIR.
os.environ["HF_HOME"] = str(WORK_DIR / "caches" / "hf")
os.environ["TORCH_HOME"] = str(WORK_DIR / "caches" / "torch")
os.environ["TMPDIR"] = str(WORK_DIR / "caches" / "tmp")
for key in ("HF_HOME", "TORCH_HOME", "TMPDIR"):
    Path(os.environ[key]).mkdir(parents=True, exist_ok=True)

if not (REPO_DIR / ".git").exists():
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=True)

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO_DIR / "requirements-l4.txt")],
    check=True,
)

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import torch

print("Python:", sys.version.split()[0], "| PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
"""
        ),
        _md(
            """
## 1. Quick Verification Mode

Verifies the published `v5.0-models` ONNX artifacts against `reports/v5/release-models-v5.json`
and runs a 4-thread CPU ONNX Runtime latency check.
"""
        ),
        _code(
            """
import subprocess
import sys

if RUN_MODE == "verify_release":
    subprocess.run(
        [
            sys.executable,
            str(REPO_DIR / "scripts" / "verify_release_models.py"),
            "--release",
            "v5",
            "--cache-dir",
            str(WORK_DIR / "verified_models"),
        ],
        check=True,
    )
else:
    print("RUN_MODE=train_full; proceeding to dataset setup.")
"""
        ),
        _md(
            """
## 2. Dataset Preparation and Split Integrity

Materializes Cityscapes (`Chris1/cityscapes`) into group-disjoint train (2,480), validation (495),
and locked_eval (500) splits, maps raw label IDs to the 19-class trainId space, runs dHash
cross-split screening, and downloads KITTI Semantics (200 zero-shot frames).
"""
        ),
        _code(
            """
import json
import urllib.request
import zipfile
import numpy as np
from PIL import Image
from datasets import load_dataset

from seg_kd.data import (
    build_cityscapes_hf_group_manifest,
    build_kitti_manifest,
    check_cross_split_dhash_leakage,
    save_manifest,
)
from seg_kd.taxonomy import map_mask_to_train_ids

PLAN = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
CS_DIR = DATA_DIR / "cityscapes"
KITTI_DIR = DATA_DIR / "kitti"
CS_MANIFEST_PATH = OUTPUT_DIR / "cityscapes-manifest-v5.json"

if RUN_MODE == "train_full":
    if not (CS_DIR / "train" / "images").exists():
        ds = load_dataset("Chris1/cityscapes")
        for split_name, dst_name in (("train", "train"), ("validation", "val")):
            img_dir = CS_DIR / dst_name / "images"
            msk_dir = CS_DIR / dst_name / "masks"
            img_dir.mkdir(parents=True, exist_ok=True)
            msk_dir.mkdir(parents=True, exist_ok=True)
            for idx, row in enumerate(ds[split_name]):
                stem = f"{dst_name}_{idx:05d}"
                row["image"].convert("RGB").save(img_dir / f"{stem}.png")
                mask_raw = np.asarray(row["semantic_segmentation"], dtype=np.uint8)
                mask_train = map_mask_to_train_ids(mask_raw, label_format="label_id")
                Image.fromarray(mask_train).save(msk_dir / f"{stem}_train_id.png")

    cs_manifest = build_cityscapes_hf_group_manifest(CS_DIR, num_sequence_groups=18, val_groups=3, seed=378)
    save_manifest(cs_manifest, CS_MANIFEST_PATH)
    leak_report = check_cross_split_dhash_leakage(cs_manifest, CS_DIR, max_hamming=2)
    print("Cityscapes splits:", cs_manifest["counts"])
    print("dHash check:", leak_report)

    if not (KITTI_DIR / "training" / "image_2").exists():
        KITTI_DIR.mkdir(parents=True, exist_ok=True)
        kitti_zip = KITTI_DIR / "data_semantics.zip"
        urllib.request.urlretrieve("https://s3.eu-central-1.amazonaws.com/avg-kitti/data_semantics.zip", kitti_zip)
        with zipfile.ZipFile(kitti_zip, "r") as zf:
            zf.extractall(KITTI_DIR)
        kitti_zip.unlink(missing_ok=True)

    kitti_manifest = build_kitti_manifest(KITTI_DIR, hash_files=False)
    save_manifest(kitti_manifest, OUTPUT_DIR / "kitti-manifest.json")
    print("KITTI zero-shot frames:", kitti_manifest["counts"])
"""
        ),
        _md(
            """
## 3. Multi-Teacher Cache and Online SegFormer-B5

Builds the stride-4 offline log-probability cache (`EoMT-L + OneFormer-Swin-L`) sequentially
to stay within 16 GB host RAM, fine-tunes online `SegFormer-B5` at 512x1024, and verifies
the teacher ensemble margin on validation (Gate B).
"""
        ),
        _code(
            """
import json
from seg_kd.teachers import build_offline_ensemble_s4_cache, evaluate_offline_s4_cache
from seg_kd.training import train_teacher, write_json

TEACHER_DIR = OUTPUT_DIR / "teacher" / "segformer_b5"
TEACHER_CKPT = TEACHER_DIR / "teacher.pt"

if RUN_MODE == "train_full":
    build_offline_ensemble_s4_cache(
        manifest=cs_manifest,
        dataset_root=CS_DIR,
        cache_dir=CACHE_DIR,
        teachers=tuple(PLAN["teachers"]["offline_ensemble_s4"]),
        splits=("train", "validation"),
        cache_size_s4=tuple(PLAN["teachers"]["cache_size_s4"]),
        device_spec="cuda",
        use_flip_tta=bool(PLAN["teachers"]["use_flip_tta"]),
        tta_scales=tuple(PLAN["teachers"]["tta_scales"]),
    )

    if not TEACHER_CKPT.is_file():
        t_cfg = {**PLAN["teachers"]["online_teacher"], "image_size": PLAN["dataset"]["image_size"]}
        t_res = train_teacher(
            dataset_root=CS_DIR,
            manifest=cs_manifest,
            output_dir=TEACHER_DIR,
            variant="segformer_b5",
            seed=378,
            config=t_cfg,
            device_spec="cuda",
            overwrite=True,
        )
        t_report = t_res["report"]
    else:
        t_report = json.loads((TEACHER_DIR / "training-report.json").read_text(encoding="utf-8"))

    ens_val = evaluate_offline_s4_cache(
        manifest=cs_manifest,
        dataset_root=CS_DIR,
        cache_dir=CACHE_DIR,
        split="validation",
        image_size=tuple(PLAN["dataset"]["image_size"]),
    )
    gate_b = {
        "ensemble_s4_val_miou_pct": round(ens_val["miou"] * 100.0, 3),
        "ensemble_s4_safety_miou_pct": round(ens_val["safety_critical_miou"] * 100.0, 3),
        "segformer_b5_val_miou_pct": round(t_report["validation_miou"] * 100.0, 3),
        "ensemble_gain_pp": round((ens_val["miou"] - t_report["validation_miou"]) * 100.0, 3),
    }
    write_json(gate_b, OUTPUT_DIR / "gate-b-teacher-eval.json")
    print("Gate B:", json.dumps(gate_b, indent=2))
"""
        ),
        _md(
            """
## 4. Distillation Ablation and 4-Backbone Pareto Selection

Runs the 40-epoch distillation ablation (`baseline`, `pm_cwd_ls`, `v5_full`) from shared initial
weights, then evaluates `MobileNetV4-Medium` and `HGNetV2-B2/B1/B0` for static INT8 drop
and 4-thread CPU latency (Gate D).
"""
        ),
        _code(
            """
import json
from seg_kd.benchmark import benchmark_model
from seg_kd.evaluation import evaluate_artifact
from seg_kd.export import export_student_onnx
from seg_kd.training import create_shared_initial_student_weights, train_student, write_json

PROFILE = PLAN["billing_profiles"]["colab_seoul_96h"]

if RUN_MODE == "train_full":
    init_ckpt = OUTPUT_DIR / "initial-weights" / "mobilenetv4-medium-sppm-s378.pt"
    if not init_ckpt.is_file():
        create_shared_initial_student_weights(
            arch="mobilenetv4_medium_in12k",
            output_path=init_ckpt,
            seed=378,
            pretrained=True,
            fpn_dim=128,
            decoder_context="sppm",
        )

    ablation_reports = {}
    for method, extra in (
        ("baseline", {"use_mgd": False, "teacher_cache_dir": None}),
        ("pm_cwd_ls", {"use_mgd": False, "teacher_cache_dir": str(CACHE_DIR)}),
        ("v5_full", {"use_mgd": True, "teacher_cache_dir": str(CACHE_DIR)}),
    ):
        run_dir = OUTPUT_DIR / "phase_c" / method
        rep_path = run_dir / "training-report.json"
        if rep_path.is_file():
            ablation_reports[method] = json.loads(rep_path.read_text(encoding="utf-8"))
            continue
        cfg = {
            **PLAN["main_student"],
            "image_size": PLAN["dataset"]["image_size"],
            "epochs": int(PROFILE["ablation_epochs"]),
            "qat_epochs": 0,
            **extra,
        }
        res = train_student(
            dataset_root=CS_DIR,
            manifest=cs_manifest,
            output_dir=run_dir,
            arch="mobilenetv4_medium_in12k",
            method=method,
            seed=378,
            teacher_path=TEACHER_CKPT if extra["use_mgd"] else None,
            initial_weights_path=init_ckpt,
            config=cfg,
            device_spec="cuda",
            overwrite=True,
        )
        ablation_reports[method] = res["report"]

    gain_pp = (ablation_reports["v5_full"]["validation_miou"] - ablation_reports["pm_cwd_ls"]["validation_miou"]) * 100.0
    selected_method = "v5_full" if gain_pp >= float(PLAN["stop_rules"]["gate_c_mgd_min_gain_over_pm_cwd_ls_pp"]) else "pm_cwd_ls"
    print("Selected method:", selected_method)

    pareto_rows = []
    for spec in PROFILE["pareto_students"]:
        arch = spec["arch"]
        run_dir = OUTPUT_DIR / "phase_d" / arch
        ckpt = run_dir / "student.pt"
        if not ckpt.is_file():
            cfg = {
                **PLAN["main_student"],
                "arch": arch,
                "fpn_dim": int(spec["fpn_dim"]),
                "decoder_context": spec["decoder_context"],
                "image_size": PLAN["dataset"]["image_size"],
                "epochs": int(PROFILE["pareto_epochs"]),
                "qat_epochs": 0,
                "use_mgd": selected_method == "v5_full",
                "teacher_cache_dir": str(CACHE_DIR),
            }
            train_student(
                dataset_root=CS_DIR,
                manifest=cs_manifest,
                output_dir=run_dir,
                arch=arch,
                method=selected_method,
                seed=378,
                teacher_path=TEACHER_CKPT if selected_method == "v5_full" else None,
                config=cfg,
                device_spec="cuda",
                overwrite=True,
            )

        exp_dir = run_dir / "export_384"
        export_student_onnx(
            checkpoint_path=ckpt,
            output_dir=exp_dir,
            manifest=cs_manifest,
            dataset_root=CS_DIR,
            image_size=(384, 768),
            export_int8=True,
            calibration_count=int(PLAN["deployment_gate"]["calibration_count"]),
            calibrate_method=str(PLAN["deployment_gate"]["calibrate_method"]),
        )
        ev_fp32 = evaluate_artifact(exp_dir / "student-fp32.onnx", manifest=cs_manifest, dataset_root=CS_DIR, split="validation", image_size=(384, 768), device_spec="cpu", threads=4)
        ev_int8 = evaluate_artifact(exp_dir / "student-int8.onnx", manifest=cs_manifest, dataset_root=CS_DIR, split="validation", image_size=(384, 768), device_spec="cpu", threads=4)
        bn_fp32 = benchmark_model(exp_dir / "student-fp32.onnx", image_size=(384, 768), device_spec="cpu", threads=4, warmup=4, runs=15)
        bn_int8 = benchmark_model(exp_dir / "student-int8.onnx", image_size=(384, 768), device_spec="cpu", threads=4, warmup=4, runs=15)

        drop_pp = (ev_fp32["miou"] - ev_int8["miou"]) * 100.0
        speedup = bn_fp32["latency_ms"]["p50"] / max(bn_int8["latency_ms"]["p50"], 1e-6)
        pareto_rows.append(
            {
                "arch": arch,
                "fp32_miou_pct": round(ev_fp32["miou"] * 100.0, 3),
                "int8_miou_pct": round(ev_int8["miou"] * 100.0, 3),
                "ptq_drop_pp": round(drop_pp, 3),
                "fp32_cpu_ms": round(bn_fp32["latency_ms"]["p50"], 2),
                "int8_cpu_ms": round(bn_int8["latency_ms"]["p50"], 2),
                "cpu_speedup": round(speedup, 3),
                "gate_d_passed": drop_pp <= 1.5 and speedup >= 1.15,
            }
        )

    passed = [row for row in pareto_rows if row["gate_d_passed"]]
    winner = max(passed, key=lambda row: row["int8_miou_pct"]) if passed else pareto_rows[0]
    write_json({"candidates": pareto_rows, "winner": winner}, OUTPUT_DIR / "gate-d-pareto-decision.json")
    print("Gate D winner:", winner)
"""
        ),
        _md(
            """
## 5. Domain Generalization, WiSE-FT Merging, and Direct Mixed-PTQ Export

Trains the winning student with physical adverse-weather augmentations, FDA, MixStyle,
rare-class sampling, ClassMix, and Copy-Paste. Merges the clean and DG checkpoints via
WiSE-FT on validation, then exports FP32, Direct Mixed-Precision Static INT8, and WebGPU FP16 ONNX.
"""
        ),
        _code(
            """
import json
from torch.utils.data import DataLoader
from seg_kd.benchmark import benchmark_model
from seg_kd.data import DrivingSegDataset, records_for_split
from seg_kd.evaluation import evaluate_artifact
from seg_kd.export import export_student_fp16_onnx, export_student_onnx
from seg_kd.training import train_student, wise_ft_interpolate, write_json

if RUN_MODE == "train_full":
    flagship_arch = winner["arch"]
    clean_ckpt = OUTPUT_DIR / "phase_d" / flagship_arch / "student.pt"
    dg_dir = OUTPUT_DIR / "phase_e" / f"{flagship_arch}_dg"
    dg_ckpt = dg_dir / "student.pt"

    if not dg_ckpt.is_file():
        dg_cfg = {
            **PLAN["main_student"],
            **PLAN["domain_generalization"],
            "arch": flagship_arch,
            "image_size": PLAN["dataset"]["image_size"],
            "epochs": int(PROFILE["dg_epochs"]),
            "qat_epochs": 0,
            "use_mgd": selected_method == "v5_full",
            "teacher_cache_dir": str(CACHE_DIR),
        }
        train_student(
            dataset_root=CS_DIR,
            manifest=cs_manifest,
            output_dir=dg_dir,
            arch=flagship_arch,
            method=selected_method,
            seed=378,
            teacher_path=TEACHER_CKPT if selected_method == "v5_full" else None,
            config=dg_cfg,
            device_spec="cuda",
            overwrite=True,
        )

    train_ds = DrivingSegDataset(
        records_for_split(cs_manifest, "train"),
        CS_DIR,
        image_size=tuple(PLAN["dataset"]["image_size"]),
        augment=False,
    )
    bn_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=2, drop_last=True)

    best_alpha, best_val, best_ckpt = 0.5, -1.0, None
    for alpha in PLAN["domain_generalization"]["wise_ft_alphas"]:
        cand_ckpt = OUTPUT_DIR / "phase_e" / f"wiseft_a{int(alpha * 100):02d}.pt"
        wise_ft_interpolate(
            clean_ckpt_path=clean_ckpt,
            robust_ckpt_path=dg_ckpt,
            output_path=cand_ckpt,
            alpha=float(alpha),
            train_loader=bn_loader,
            device_spec="cuda",
            adverse_bn_prob=float(PLAN["domain_generalization"]["update_bn_adverse_prob"]),
        )
        val_rep = evaluate_artifact(
            cand_ckpt,
            manifest=cs_manifest,
            dataset_root=CS_DIR,
            split="validation",
            image_size=tuple(PLAN["dataset"]["image_size"]),
            device_spec="cuda",
        )
        if val_rep["miou"] > best_val:
            best_alpha, best_val, best_ckpt = float(alpha), float(val_rep["miou"]), cand_ckpt

    wiseft_ckpt = OUTPUT_DIR / "phase_e" / "student-1profile-wiseft.pt"
    wiseft_ckpt.write_bytes(best_ckpt.read_bytes())
    write_json({"selected_alpha": best_alpha, "val_miou": round(best_val, 6), "arch": flagship_arch}, OUTPUT_DIR / "phase_e" / "wiseft-selection.json")
    print(f"WiSE-FT selected alpha={best_alpha:.2f} | val mIoU={best_val * 100:.2f}%")

    export_dir = OUTPUT_DIR / "phase_f" / "direct_ptq"
    export_report = export_student_onnx(
        checkpoint_path=wiseft_ckpt,
        output_dir=export_dir,
        manifest=cs_manifest,
        dataset_root=CS_DIR,
        image_size=tuple(PLAN["dataset"]["image_size"]),
        opset_version=17,
        export_int8=True,
        calibration_count=int(PLAN["deployment_gate"]["calibration_count"]),
        calibrate_method=str(PLAN["deployment_gate"]["calibrate_method"]),
        mixed_adverse_calib_ratio=float(PLAN["deployment_gate"]["mixed_adverse_calib_ratio"]),
        exclude_sensitive_nodes=True,
    )
    fp16_report = export_student_fp16_onnx(
        export_dir / "student-fp32.onnx",
        export_dir / "student-webgpu-fp16.onnx",
        image_size=tuple(PLAN["dataset"]["image_size"]),
    )
    cpu_bench = benchmark_model(
        export_dir / "student-int8.onnx",
        image_size=tuple(PLAN["dataset"]["image_size"]),
        device_spec="cpu",
        threads=4,
        warmup=4,
        runs=15,
    )
    print("Direct INT8 CPU benchmark:", cpu_bench["latency_ms"])
    print("WebGPU FP16 export:", fp16_report)
"""
        ),
        _md(
            """
## 6. Locked Evaluation, Calibration, OOD, and Statistical Validation

Freezes the checkpoints before running the single locked evaluation pass on Cityscapes
(500 images at 512x1024 and 384x768 parity), then computes paired bootstrap 95% CI,
validation-only temperature scaling, Cityscapes-C (15x5), KITTI zero-shot (200 frames),
and SMIYC OOD detection.
"""
        ),
        _code(
            """
import json
import torch
from torch.utils.data import DataLoader

from seg_kd.augment_dg import evaluate_cityscapes_c_suite
from seg_kd.data import DrivingSegDataset, records_for_split
from seg_kd.evaluation import (
    create_evaluation_freeze,
    evaluate_artifact,
    evaluate_ood_hf_suite,
    evaluate_pytorch_model,
    evaluate_temperature_scaled_artifact,
    fit_sml_statistics,
    fit_temperature_scaling_artifact,
    paired_bootstrap_miou_ci,
)
from seg_kd.models import load_model_checkpoint
from seg_kd.training import write_json

if RUN_MODE == "train_full":
    freeze_path = OUTPUT_DIR / "evaluation-freeze-v5.json"
    create_evaluation_freeze(
        manifest=cs_manifest,
        model_paths={
            "flagship_wiseft_pt": wiseft_ckpt,
            "flagship_direct_ptq_int8": export_dir / "student-int8.onnx",
        },
        output_path=freeze_path,
        plan_path=PLAN_PATH,
    )

    ev_fp32 = evaluate_artifact(wiseft_ckpt, manifest=cs_manifest, dataset_root=CS_DIR, split="locked_eval", image_size=(512, 1024), device_spec="cuda", freeze_path=freeze_path)
    ev_int8 = evaluate_artifact(export_dir / "student-int8.onnx", manifest=cs_manifest, dataset_root=CS_DIR, split="locked_eval", image_size=(512, 1024), device_spec="cpu", threads=4, freeze_path=freeze_path)
    ev_384 = evaluate_artifact(wiseft_ckpt, manifest=cs_manifest, dataset_root=CS_DIR, split="locked_eval", image_size=(384, 768), device_spec="cuda", freeze_path=freeze_path)
    ev_kitti = evaluate_artifact(wiseft_ckpt, manifest=kitti_manifest, dataset_root=KITTI_DIR, split="zero_shot_eval", image_size=(512, 1024), device_spec="cuda")

    temp_star = fit_temperature_scaling_artifact(wiseft_ckpt, manifest=cs_manifest, dataset_root=CS_DIR, split="validation", image_size=(512, 1024), device_spec="cuda")
    calib = evaluate_temperature_scaled_artifact(wiseft_ckpt, manifest=cs_manifest, dataset_root=CS_DIR, temperature=temp_star, split="locked_eval", image_size=(512, 1024), device_spec="cuda")

    val_ds = DrivingSegDataset(records_for_split(cs_manifest, "validation"), CS_DIR, image_size=(512, 1024), augment=False)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2)
    locked_ds = DrivingSegDataset(records_for_split(cs_manifest, "locked_eval"), CS_DIR, image_size=(512, 1024), augment=False)
    locked_loader = DataLoader(locked_ds, batch_size=4, shuffle=False, num_workers=2)

    device = torch.device("cuda")
    model_v5, _ = load_model_checkpoint(wiseft_ckpt, map_location=device)
    model_v5 = model_v5.to(device).eval()
    sml_stats = fit_sml_statistics(model_v5, val_loader, device=device, use_amp=True)
    ood = evaluate_ood_hf_suite(model_v5, sml_stats, temperature=temp_star, image_size=(512, 1024), device_spec="cuda")
    csc = evaluate_cityscapes_c_suite(model_v5, cs_manifest, CS_DIR, split="locked_eval", max_frames=100, image_size=(512, 1024), device_spec="cuda")

    model_base, _ = load_model_checkpoint(OUTPUT_DIR / "phase_c" / "baseline" / "student.pt", map_location=device)
    model_base = model_base.to(device).eval()
    cms_base = evaluate_pytorch_model(model_base, locked_loader, device=device, split="locked_eval", use_amp=True, return_per_image_cms=True)["per_image_cms"]
    cms_v5 = evaluate_pytorch_model(model_v5, locked_loader, device=device, split="locked_eval", use_amp=True, return_per_image_cms=True)["per_image_cms"]
    boot = paired_bootstrap_miou_ci(cms_base, cms_v5, num_resamples=10000, seed=378)

    summary = {
        "locked_eval_fp32_miou_pct": round(ev_fp32["miou"] * 100.0, 2),
        "locked_eval_direct_int8_miou_pct": round(ev_int8["miou"] * 100.0, 2),
        "locked_eval_384_parity_miou_pct": round(ev_384["miou"] * 100.0, 2),
        "kitti_200_miou_pct": round(ev_kitti["miou"] * 100.0, 2),
        "cityscapes_c_unseen_11_pct": round(csc["mean_strictly_unseen_11_miou"] * 100.0, 2),
        "calibration": calib,
        "paired_bootstrap_95ci": boot,
        "ood_splits": list(ood.get("splits", {}).keys()),
    }
    write_json(summary, OUTPUT_DIR / "final-run-summary.json")
    print(json.dumps(summary, indent=2))
"""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    nb = build_notebook()
    OUTPUT_NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_NOTEBOOK.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_NOTEBOOK} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
