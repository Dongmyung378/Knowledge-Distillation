"""Warmup + timed latency/FPS benchmarking on CPU (ONNX Runtime / PyTorch) and CUDA (L4)."""

from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .data import file_sha256
from .models import count_parameters, load_model_checkpoint


def _summarize_timings(timings_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(timings_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    mean = float(arr.mean())
    return {
        "mean": round(mean, 4),
        "p50": round(p50, 4),
        "p95": round(p95, 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "fps_p50": round(1000.0 / max(p50, 1e-9), 2),
        "fps_mean": round(1000.0 / max(mean, 1e-9), 2),
    }


def benchmark_model(
    model_path: str | Path,
    *,
    image_size: tuple[int, int] = (512, 1024),
    batch_size: int = 1,
    warmup: int = 10,
    runs: int = 50,
    device_spec: str = "cpu",
    precision: str = "fp32",
    threads: int = 4,
) -> dict[str, Any]:
    """Measure pure forward-pass latency (p50/p95 ms) and FPS under controlled conditions."""
    path = Path(model_path)
    height, width = int(image_size[0]), int(image_size[1])
    ext = path.suffix.lower()

    if ext == ".onnx":
        return _benchmark_onnx(
            path,
            image_size=(height, width),
            batch_size=batch_size,
            warmup=warmup,
            runs=runs,
            device_spec=device_spec,
            threads=threads,
        )
    if ext in {".pt", ".pth"}:
        return _benchmark_pytorch(
            path,
            image_size=(height, width),
            batch_size=batch_size,
            warmup=warmup,
            runs=runs,
            device_spec=device_spec,
            precision=precision,
            threads=threads,
        )
    raise ValueError(f"Unsupported model file for benchmarking: {path}")


@torch.no_grad()
def _benchmark_pytorch(
    path: Path,
    *,
    image_size: tuple[int, int],
    batch_size: int,
    warmup: int,
    runs: int,
    device_spec: str,
    precision: str,
    threads: int,
) -> dict[str, Any]:
    if device_spec == "cpu":
        torch.set_num_threads(int(threads))
    device = torch.device(device_spec if device_spec != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, payload = load_model_checkpoint(path, map_location=device)
    model.to(device).eval()

    x = torch.randn(batch_size, 3, image_size[0], image_size[1], device=device, dtype=torch.float32)
    use_amp = device.type == "cuda" and precision in {"bf16", "fp16"}
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16

    def step() -> None:
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _ = model(x)

    for _ in range(max(1, warmup)):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    timings_ms: list[float] = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "schema_version": 2,
        "backend": "pytorch",
        "device": str(device),
        "precision": precision,
        "threads": int(threads) if device.type == "cpu" else None,
        "host": platform.processor() or platform.machine(),
        "platform": platform.system(),
        "model_filename": path.name,
        "model_sha256": file_sha256(path),
        "model_bytes": path.stat().st_size,
        "model_mib": round(path.stat().st_size / (1024**2), 3),
        "arch": payload.get("arch"),
        "role": payload.get("role"),
        "parameter_count": count_parameters(model),
        "image_size": [image_size[0], image_size[1]],
        "batch_size": int(batch_size),
        "warmup": int(warmup),
        "runs": int(runs),
        "latency_ms": _summarize_timings(timings_ms),
    }


def _benchmark_onnx(
    path: Path,
    *,
    image_size: tuple[int, int],
    batch_size: int,
    warmup: int,
    runs: int,
    device_spec: str,
    threads: int,
) -> dict[str, Any]:
    import onnxruntime as ort

    provider = "CUDAExecutionProvider" if device_spec.startswith("cuda") else "CPUExecutionProvider"
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = int(threads)
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(path), sess_options=sess_opts, providers=[provider])
    input_name = session.get_inputs()[0].name
    x = np.random.default_rng(378).standard_normal((batch_size, 3, image_size[0], image_size[1])).astype(np.float32)

    for _ in range(max(1, warmup)):
        session.run(None, {input_name: x})

    timings_ms: list[float] = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        session.run(None, {input_name: x})
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "schema_version": 2,
        "backend": f"onnxruntime:{provider}",
        "device": device_spec,
        "precision": "int8" if "int8" in path.name.lower() else "fp32",
        "threads": int(threads) if provider == "CPUExecutionProvider" else None,
        "host": platform.processor() or platform.machine(),
        "platform": platform.system(),
        "model_filename": path.name,
        "model_sha256": file_sha256(path),
        "model_bytes": path.stat().st_size,
        "model_mib": round(path.stat().st_size / (1024**2), 3),
        "image_size": [image_size[0], image_size[1]],
        "batch_size": int(batch_size),
        "warmup": int(warmup),
        "runs": int(runs),
        "latency_ms": _summarize_timings(timings_ms),
    }


def parse_trt_layer_info(layer_info_json: str | Path) -> dict[str, Any]:
    """Parse TensorRT ``--exportLayerInfo`` JSON (TREx audit) for INT8 fusion & Reformat overhead."""
    import json

    raw = json.loads(Path(layer_info_json).read_text(encoding="utf-8"))
    layers = raw.get("Layers", raw) if isinstance(raw, dict) else raw
    if not isinstance(layers, list):
        return {"total_layers": 0, "int8_layers": 0, "reformat_layers": 0, "reformat_ratio_pct": 0.0}
    total = len(layers)
    int8_cnt = 0
    reformat_cnt = 0
    for layer in layers:
        ltype = str(layer.get("LayerType", "")).lower()
        prec = str(layer.get("Precision", "")).upper()
        if "reformat" in ltype:
            reformat_cnt += 1
        if "INT8" in prec:
            int8_cnt += 1
    return {
        "total_layers": total,
        "int8_layers": int8_cnt,
        "int8_layer_pct": round(100.0 * int8_cnt / max(1, total), 2),
        "reformat_layers": reformat_cnt,
        "reformat_ratio_pct": round(100.0 * reformat_cnt / max(1, total), 2),
    }


def benchmark_tensorrt_strongly_typed(
    onnx_path: str | Path,
    output_dir: str | Path,
    *,
    image_size: tuple[int, int] = (512, 1024),
    warmup_ms: int = 1000,
    iterations: int = 200,
    use_cuda_graph: bool = True,
) -> dict[str, Any]:
    """Build and benchmark a TensorRT 10+ --stronglyTyped engine from explicit QDQ ONNX via trtexec."""
    import re
    import shutil
    import subprocess

    trtexec = shutil.which("trtexec")
    if trtexec is None:
        return {"available": False, "reason": "trtexec not found on PATH"}

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    layer_json = out / "trt-layer-info.json"
    engine_path = out / "student-trt10.engine"
    h, w = int(image_size[0]), int(image_size[1])
    cmd = [
        trtexec,
        f"--onnx={Path(onnx_path)}",
        "--stronglyTyped",
        f"--shapes=image:1x3x{h}x{w}",
        f"--warmUp={int(warmup_ms)}",
        f"--iterations={int(iterations)}",
        f"--exportLayerInfo={layer_json}",
        f"--saveEngine={engine_path}",
    ]
    if use_cuda_graph:
        cmd.append("--useCudaGraph")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"available": True, "succeeded": False, "stderr": proc.stderr[-1500:]}

    m_med = re.search(r"GPU Compute Time:.*?median = ([0-9.]+) ms", proc.stdout)
    m_mean = re.search(r"GPU Compute Time:.*?mean = ([0-9.]+) ms", proc.stdout)
    p50_ms = float(m_med.group(1)) if m_med else None
    mean_ms = float(m_mean.group(1)) if m_mean else None
    trex = parse_trt_layer_info(layer_json) if layer_json.is_file() else {}
    return {
        "available": True,
        "succeeded": True,
        "strongly_typed": True,
        "cuda_graph": use_cuda_graph,
        "image_size": [h, w],
        "p50_ms": p50_ms,
        "mean_ms": mean_ms,
        "fps_p50": round(1000.0 / p50_ms, 2) if p50_ms and p50_ms > 0 else None,
        "trex": trex,
    }
