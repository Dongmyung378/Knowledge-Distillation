"""Verify published ONNX release artifacts, SHA-256 hashes, and CPU latency."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seg_kd.benchmark import benchmark_model

V5_RELEASE_URL = "https://github.com/Dongmyung378/Knowledge-Distillation/releases/download/v5.0-models"
V4_RELEASE_URL = "https://github.com/Dongmyung378/Knowledge-Distillation/releases/download/v4.0-models"

V4_MODELS: dict[str, dict[str, str]] = {
    "v3_medium_int8": {
        "filename": "v3-max-mobilenetv4-medium-int8.onnx",
        "freeze_file": "reports/v3-max/evaluation-freeze.json",
        "freeze_key": "mobilenetv4_medium_int8",
    },
    "v3_medium_fp32": {
        "filename": "v3-max-mobilenetv4-medium-fp32.onnx",
        "freeze_file": "reports/v3-max/evaluation-freeze.json",
        "freeze_key": "mobilenetv4_medium_fp32",
    },
    "v4_robust_medium_int8": {
        "filename": "v4-final-robust-medium-int8.onnx",
        "freeze_file": "reports/v4-final/evaluation-freeze-v4.json",
        "freeze_key": "v4_robust_medium_int8",
    },
    "v4_robust_medium_fp32": {
        "filename": "v4-final-robust-medium-fp32.onnx",
        "freeze_file": "reports/v4-final/evaluation-freeze-v4.json",
        "freeze_key": "v4_robust_medium_fp32",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_release_specs(release: str, repo_root: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    if release == "v5":
        manifest = json.loads((repo_root / "reports" / "v5" / "release-models-v5.json").read_text(encoding="utf-8"))
        return V5_RELEASE_URL, manifest["models"]

    specs: dict[str, dict[str, Any]] = {}
    for key, ref in V4_MODELS.items():
        freeze = json.loads((repo_root / ref["freeze_file"]).read_text(encoding="utf-8"))
        meta = freeze["models"][ref["freeze_key"]]
        specs[key] = {
            "filename": ref["filename"],
            "bytes": int(meta["bytes"]),
            "sha256": meta["sha256"],
            "image_size": [384, 768],
        }
    return V4_RELEASE_URL, specs


def download_and_verify_models(
    cache_dir: Path,
    *,
    release: str = "v5",
    repo_root: Path = REPO_ROOT,
    int8_only: bool = False,
) -> dict[str, dict[str, Any]]:
    """Download published ONNX files if needed and check byte size and SHA-256."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    base_url, specs = _load_release_specs(release, repo_root)
    verified: dict[str, dict[str, Any]] = {}

    for label, spec in specs.items():
        if int8_only and "int8" not in label:
            continue

        expected_sha = spec["sha256"]
        expected_bytes = int(spec["bytes"])
        dst = cache_dir / spec["filename"]

        if not dst.is_file() or dst.stat().st_size != expected_bytes:
            url = f"{base_url}/{spec['filename']}"
            print(f"[download] {spec['filename']} <- {url}")
            urllib.request.urlretrieve(url, dst)

        actual_sha = sha256_file(dst)
        actual_bytes = dst.stat().st_size
        if actual_sha != expected_sha or actual_bytes != expected_bytes:
            raise RuntimeError(
                f"Checksum mismatch for {label}: "
                f"got ({actual_bytes} B, {actual_sha}), expected ({expected_bytes} B, {expected_sha})"
            )

        verified[label] = {
            "path": str(dst.resolve()),
            "bytes": actual_bytes,
            "size_mib": round(actual_bytes / (1024**2), 2),
            "sha256": actual_sha,
            "image_size": list(spec.get("image_size", [512, 1024])),
            "verified": True,
        }
        print(f"  [ok] {label:24s} | {actual_bytes / (1024**2):5.2f} MiB | sha256={actual_sha[:16]}...")
    return verified


def benchmark_verified_models(
    verified: dict[str, dict[str, Any]],
    *,
    warmup: int = 4,
    runs: int = 15,
    threads: int = 4,
) -> dict[str, dict[str, Any]]:
    """Run CPU ONNX Runtime latency benchmarks at each artifact's native resolution."""
    results: dict[str, dict[str, Any]] = {}
    for label, meta in verified.items():
        if "webgpu_fp16" in label:
            # FP16 ONNX is meant for WebGPU/GPU execution rather than CPU timing.
            continue
        h, w = meta["image_size"]
        res = benchmark_model(
            meta["path"],
            image_size=(int(h), int(w)),
            batch_size=1,
            warmup=warmup,
            runs=runs,
            device_spec="cpu",
            threads=threads,
        )
        results[label] = res
        p50 = res["latency_ms"]["p50"]
        fps = res["latency_ms"]["fps_p50"]
        print(f"  [cpu {threads}t {h}x{w}] {label:22s} | p50={p50:6.2f} ms | {fps:5.1f} FPS | {res['model_mib']:5.2f} MiB")

    for pair_name, fp32_key, int8_key in (
        ("v5 MobileNetV4-Medium", "v5_wiseft_fp32", "v5_wiseft_int8"),
        ("v3-max Clean Medium", "v3_medium_fp32", "v3_medium_int8"),
        ("v4-final Robust Medium", "v4_robust_medium_fp32", "v4_robust_medium_int8"),
    ):
        if fp32_key in results and int8_key in results:
            speedup = results[fp32_key]["latency_ms"]["p50"] / results[int8_key]["latency_ms"]["p50"]
            ratio = verified[int8_key]["bytes"] / verified[fp32_key]["bytes"]
            print(
                f"  [pair] {pair_name:24s} | speedup={speedup:.2f}x | "
                f"size ratio={ratio:.4f} (-{(1.0 - ratio) * 100:.1f}%)"
            )
    return results


def print_summary(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Print stored v5 locked evaluation metrics from reports/final-summary.json."""
    summary = json.loads((repo_root / "reports" / "final-summary.json").read_text(encoding="utf-8"))
    v5 = summary["v5_l4"]
    print("\n--- Stored v5 Locked Evaluation Summary (Cityscapes 512x1024) ---")
    print(f"Manifest SHA-256 : {v5['manifest_sha256']}")
    print(f"Freeze SHA-256   : {v5['freeze_sha256']}")
    print(
        f"Teacher ensemble : val mIoU={v5['teacher_ensemble_val_miou_pct']:.2f}% | "
        f"safety={v5['teacher_ensemble_val_safety_pct']:.2f}%"
    )
    print(
        f"Flagship FP32    : locked mIoU={v5['flagship_fp32_512_miou_pct']:.2f}% | "
        f"safety={v5['flagship_fp32_512_safety_pct']:.2f}% | "
        f"ECE={v5['calibration_ece_before']:.4f} -> {v5['calibration_ece_after']:.4f} (T={v5['calibration_temperature']:.2f})"
    )
    print(
        f"Direct PTQ INT8  : locked mIoU={v5['flagship_direct_int8_512_miou_pct']:.2f}% | "
        f"safety={v5['flagship_direct_int8_512_safety_pct']:.2f}% | "
        f"{v5['flagship_direct_int8_mib']:.2f} MiB | CPU 4T={v5['flagship_direct_int8_512_cpu_p50_ms']:.2f} ms"
    )
    print(
        f"Bootstrap 95% CI : +{v5['paired_bootstrap_delta_pp']:.2f}%p "
        f"[{v5['paired_bootstrap_ci95_pp'][0]:.2f}, {v5['paired_bootstrap_ci95_pp'][1]:.2f}] "
        f"(p={v5['paired_bootstrap_p_value']:.4f})"
    )
    print(
        f"Generalization   : KITTI 200={v5['kitti_200_miou_pct']:.2f}% (safety {v5['kitti_200_safety_pct']:.2f}%) | "
        f"CS-C unseen-11={v5['cityscapes_c_unseen_11_pct']:.2f}% | "
        f"RoadObstacle21 AUROC={v5['smiyc_road_obstacle_auroc_pct']:.2f}% (FPR95={v5['smiyc_road_obstacle_fpr95_pct']:.2f}%)"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify published ONNX models and stored reports.")
    parser.add_argument("--release", choices=["v5", "v4"], default="v5")
    parser.add_argument("--cache-dir", default=str(REPO_ROOT / "outputs" / "verified_release_models"))
    parser.add_argument("--int8-only", action="store_true", help="Check INT8 ONNX artifacts only")
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip local CPU latency timing")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", default=None, help="Optional JSON receipt output path")
    args = parser.parse_args()

    print(f"[1/3] Checking {args.release} ONNX release checksums")
    verified = download_and_verify_models(Path(args.cache_dir), release=args.release, int8_only=args.int8_only)

    benchmarks: dict[str, Any] = {}
    if not args.skip_benchmark:
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            print("[2/3] onnxruntime not installed; skipping CPU latency benchmark")
        else:
            print(f"[2/3] Running CPU ONNX Runtime latency benchmark ({args.threads} threads)")
            benchmarks = benchmark_verified_models(verified, warmup=args.warmup, runs=args.runs, threads=args.threads)

    print("[3/3] Checking stored report summary")
    print_summary()

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"release": args.release, "verified_models": verified, "benchmarks": benchmarks}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Saved receipt to {out_path.resolve()}")


if __name__ == "__main__":
    main()
