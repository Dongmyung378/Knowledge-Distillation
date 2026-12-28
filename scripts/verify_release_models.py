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

RELEASE_BASE_URL = "https://github.com/Dongmyung378/Knowledge-Distillation/releases/download/models"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_release_specs(repo_root: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    manifest = json.loads((repo_root / "reports" / "release-models.json").read_text(encoding="utf-8"))
    return RELEASE_BASE_URL, manifest["models"]


def download_and_verify_models(
    cache_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    int8_only: bool = False,
) -> dict[str, dict[str, Any]]:
    """Download published ONNX files if needed and verify byte size and SHA-256."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    base_url, specs = _load_release_specs(repo_root)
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
        print(f"  [ok] {label:22s} | {actual_bytes / (1024**2):5.2f} MiB | sha256={actual_sha[:16]}...")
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
        print(f"  [cpu {threads}t {h}x{w}] {label:20s} | p50={p50:6.2f} ms | {fps:5.1f} FPS | {res['model_mib']:5.2f} MiB")

    if "wiseft_fp32" in results and "wiseft_int8" in results:
        speedup = results["wiseft_fp32"]["latency_ms"]["p50"] / results["wiseft_int8"]["latency_ms"]["p50"]
        ratio = verified["wiseft_int8"]["bytes"] / verified["wiseft_fp32"]["bytes"]
        print(
            f"  [pair] MobileNetV4-Medium   | speedup={speedup:.2f}x | "
            f"size ratio={ratio:.4f} (-{(1.0 - ratio) * 100:.1f}%)"
        )
    return results


def print_summary(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Print stored locked evaluation metrics from reports/final-summary.json."""
    summary = json.loads((repo_root / "reports" / "final-summary.json").read_text(encoding="utf-8"))
    ds = summary["dataset"]
    teacher = summary["gate_b_teacher"]
    fp32 = summary["locked_eval_512x1024"]["flagship_wiseft_fp32"]
    int8 = summary["locked_eval_512x1024"]["flagship_direct_ptq_int8"]
    bench = summary["direct_ptq_cpu_benchmark_512x1024"]
    boot = summary["paired_bootstrap_95ci"]
    cal = summary["temperature_calibration"]
    kitti = summary["zero_shot_kitti_200"]
    csc = summary["cityscapes_c_15x5"]
    obs = summary["ood_smiyc"]["RoadObstacle21"]["msp"]

    print("\n--- Stored Locked Evaluation Summary (Cityscapes 512x1024) ---")
    print(f"Manifest SHA-256 : {ds['manifest_sha256']}")
    print(f"Freeze SHA-256   : {ds['freeze_sha256']}")
    print(
        f"Teacher ensemble : val mIoU={teacher['ensemble_s4_val_miou_pct']:.2f}% | "
        f"safety={teacher['ensemble_s4_safety_miou_pct']:.2f}%"
    )
    print(
        f"Flagship FP32    : locked mIoU={fp32['miou_percent']:.2f}% | "
        f"safety={fp32['safety_critical_miou_percent']:.2f}% | "
        f"ECE={cal['ece_before']:.4f} -> {cal['ece_after']:.4f} (T={cal['temperature']:.2f})"
    )
    print(
        f"Direct PTQ INT8  : locked mIoU={int8['miou_percent']:.2f}% | "
        f"safety={int8['safety_critical_miou_percent']:.2f}% | "
        f"{bench['model_mib']:.2f} MiB | CPU 4T={bench['latency_ms']['p50']:.2f} ms"
    )
    print(
        f"Bootstrap 95% CI : +{boot['delta_pp']:.2f}%p "
        f"[{boot['ci_low_pp']:.2f}, {boot['ci_high_pp']:.2f}] "
        f"(p={boot['p_value_two_sided']:.4f})"
    )
    print(
        f"Generalization   : KITTI 200={kitti['miou_percent']:.2f}% (safety {kitti['safety_critical_miou_percent']:.2f}%) | "
        f"CS-C unseen-11={csc['mean_unseen_11_pct']:.2f}% | "
        f"RoadObstacle21 AUROC={obs['auroc'] * 100.0:.2f}% (FPR95={obs['fpr95'] * 100.0:.2f}%)"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify published ONNX models and stored reports.")
    parser.add_argument("--cache-dir", default=str(REPO_ROOT / "outputs" / "verified_release_models"))
    parser.add_argument("--int8-only", action="store_true", help="Check INT8 ONNX artifacts only")
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip local CPU latency timing")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", default=None, help="Optional JSON receipt output path")
    args = parser.parse_args()

    print("[1/3] Checking ONNX release checksums")
    verified = download_and_verify_models(Path(args.cache_dir), int8_only=args.int8_only)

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
            json.dumps({"release": "models", "verified_models": verified, "benchmarks": benchmarks}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Saved receipt to {out_path.resolve()}")


if __name__ == "__main__":
    main()
