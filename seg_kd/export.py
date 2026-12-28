"""Plain ONNX FP32 export, train-calibrated Static INT8 (QDQ) quantization, and acceptance gating."""

from __future__ import annotations

import inspect
import json
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from .data import DrivingSegDataset, canonical_sha256, file_sha256, records_for_split
from .models import audit_quantization_friendliness, count_parameters, load_model_checkpoint


def select_calibration_records(
    manifest: Mapping[str, Any],
    *,
    count: int = 128,
    seed: int = 378,
) -> list[dict[str, Any]]:
    """Select train-only records for INT8 calibration (strictly prohibiting val/eval leakage)."""
    train_records = records_for_split(manifest, "train")
    if count < 1:
        raise ValueError("calibration count must be positive")
    rng = random.Random(seed)
    ordered = sorted(train_records, key=lambda r: r["id"])
    rng.shuffle(ordered)
    selected = ordered[: min(count, len(ordered))]
    if any(r["split"] != "train" for r in selected):
        raise ValueError("Calibration leakage detected: non-training record selected")
    return selected


class _PlainLogitsExportWrapper(torch.nn.Module):
    """Single-argument forward wrapper guaranteeing clean ONNX tracing across PyTorch versions."""

    def __init__(self, student: torch.nn.Module) -> None:
        super().__init__()
        self.student = student

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.student(image)


def export_student_onnx(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    manifest: Mapping[str, Any] | None = None,
    dataset_root: str | Path | None = None,
    image_size: tuple[int, int] = (512, 1024),
    calibration_count: int = 64,
    seed: int = 378,
    opset_version: int = 17,
    export_int8: bool = True,
    calibrate_method: str = "minmax",
    mixed_adverse_calib_ratio: float = 0.0,
    exclude_sensitive_nodes: bool = False,
) -> dict[str, Any]:
    """Export plain EdgeSegStudent to ONNX FP32 and (optionally) Static QDQ INT8.

    Verifies PyTorch vs ONNX FP32 numerical parity on sample inputs before writing
    ``export-report.json``.
    """
    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "The 'onnx' package is required for ONNX export. Install dependencies via: pip install -r requirements-l4.txt"
        ) from exc

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, payload = load_model_checkpoint(checkpoint_path, map_location="cpu")
    model.eval()
    if payload.get("role") not in {"student", "student_folded_qat"}:
        raise ValueError("export_student_onnx requires a plain student checkpoint")

    audit = audit_quantization_friendliness(model)
    height, width = int(image_size[0]), int(image_size[1])
    dummy = torch.randn(1, 3, height, width, dtype=torch.float32)

    fp32_path = out_dir / "student-fp32.onnx"
    export_module = _PlainLogitsExportWrapper(model).eval()
    # Export plain single-input / single-output graph (no projectors, no teacher).
    export_kwargs: dict[str, Any] = {
        "input_names": ["image"],
        "output_names": ["logits"],
        "opset_version": opset_version,
        "do_constant_folding": True,
        "dynamic_axes": {"image": {0: "batch"}, "logits": {0: "batch"}},
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(export_module, (dummy,), str(fp32_path), **export_kwargs)

    parity: dict[str, Any] = {"checked": False}
    int8_info: dict[str, Any] = {"exported": False, "reason": "disabled"}

    try:
        import onnxruntime as ort
    except ImportError:
        parity = {"checked": False, "reason": "onnxruntime not installed"}
        int8_info = {"exported": False, "reason": "onnxruntime not installed"}
    else:
        sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pt_logits = model(dummy).numpy()
        ort_logits = sess.run(None, {"image": dummy.numpy()})[0]
        max_abs_diff = float(np.max(np.abs(pt_logits - ort_logits)))
        argmax_agree = float(np.mean(pt_logits.argmax(axis=1) == ort_logits.argmax(axis=1)))
        if not np.isfinite(ort_logits).all():
            raise ValueError("Exported FP32 ONNX produced non-finite logits")
        parity = {
            "checked": True,
            "max_abs_logit_diff": round(max_abs_diff, 6),
            "pixel_argmax_agreement": round(argmax_agree, 6),
        }

        if export_int8:
            if manifest is None or dataset_root is None:
                int8_info = {"exported": False, "reason": "manifest and dataset_root required for train-only calibration"}
            else:
                int8_info = _quantize_onnx_static_int8(
                    fp32_path=fp32_path,
                    out_dir=out_dir,
                    manifest=manifest,
                    dataset_root=dataset_root,
                    image_size=(height, width),
                    calibration_count=calibration_count,
                    seed=seed,
                    calibrate_method=calibrate_method,
                    mixed_adverse_calib_ratio=mixed_adverse_calib_ratio,
                    exclude_sensitive_nodes=exclude_sensitive_nodes,
                )

    report = {
        "schema_version": 2,
        "source_checkpoint_sha256": file_sha256(checkpoint_path),
        "arch": payload["arch"],
        "parameter_count": count_parameters(model),
        "image_size": [height, width],
        "opset_version": opset_version,
        "quantization_audit": audit,
        "fp32": {
            "filename": fp32_path.name,
            "bytes": fp32_path.stat().st_size,
            "sha256": file_sha256(fp32_path),
            "parity": parity,
        },
        "int8": int8_info,
        "acceptance_policy": {
            "max_miou_drop_pp": 1.0,
            "max_safety_miou_drop_pp": 1.5,
            "minimum_cpu_p50_speedup": 1.20,
            "requires_smaller_file_than_fp32": True,
            "selection_split": "validation",
        },
    }
    (out_dir / "export-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _find_sensitive_onnx_conv_nodes(onnx_path: Path) -> list[str]:
    """Identify first stem Conv and final 19-class head Conv (<5% MACs) for Mixed-Precision INT8."""
    import onnx

    model = onnx.load(str(onnx_path))
    conv_nodes = [n.name for n in model.graph.node if n.op_type == "Conv" and n.name]
    if len(conv_nodes) <= 2:
        return []
    return [conv_nodes[0], conv_nodes[-1]]


def _quantize_onnx_static_int8(
    *,
    fp32_path: Path,
    out_dir: Path,
    manifest: Mapping[str, Any],
    dataset_root: str | Path,
    image_size: tuple[int, int],
    calibration_count: int,
    seed: int,
    calibrate_method: str = "minmax",
    mixed_adverse_calib_ratio: float = 0.0,
    exclude_sensitive_nodes: bool = False,
) -> dict[str, Any]:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from .augment_dg import apply_physical_adverse_dg

    chosen = select_calibration_records(manifest, count=calibration_count, seed=seed)
    dataset = DrivingSegDataset(chosen, dataset_root, image_size=image_size, training=False)
    adverse_cutoff = int(round(len(dataset) * max(0.0, min(0.5, float(mixed_adverse_calib_ratio)))))

    class _SegCalibrationReader(CalibrationDataReader):
        def __init__(self) -> None:
            self._idx = 0

        def get_next(self) -> dict[str, np.ndarray] | None:
            if self._idx >= len(dataset):
                return None
            sample = dataset[self._idx]
            idx_now = self._idx
            self._idx += 1
            tensor = sample["image"].unsqueeze(0)
            if adverse_cutoff > 0 and idx_now >= (len(dataset) - adverse_cutoff):
                tensor = apply_physical_adverse_dg(tensor, prob=1.0, fda_prob=0.0)
            img = tensor.numpy().astype(np.float32)
            return {"image": img}

        def rewind(self) -> None:
            self._idx = 0

    prep_path = out_dir / "student-fp32-prep.onnx"
    int8_path = out_dir / "student-int8.onnx"
    quant_input_path = fp32_path
    try:
        quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)
        quant_input_path = prep_path
    except Exception:
        try:
            quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
            quant_input_path = prep_path
        except Exception:
            quant_input_path = fp32_path

    method_key = str(calibrate_method).lower()
    if method_key == "entropy":
        cal_enum = CalibrationMethod.Entropy
        extra_opts: dict[str, Any] = {}
    elif method_key == "percentile":
        cal_enum = CalibrationMethod.Percentile
        extra_opts = {"CalibStridedMinMax": False, "CalibMovingAverage": False}
    else:
        cal_enum = CalibrationMethod.MinMax
        extra_opts = {}

    excluded = _find_sensitive_onnx_conv_nodes(quant_input_path) if exclude_sensitive_nodes else []
    quantize_static(
        model_input=str(quant_input_path),
        model_output=str(int8_path),
        calibration_data_reader=_SegCalibrationReader(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=cal_enum,
        nodes_to_exclude=excluded,
        extra_options=extra_opts,
    )
    if prep_path.is_file():
        prep_path.unlink()
    del dataset
    import gc as _gc
    _gc.collect()

    calib_manifest = {
        "schema_version": 3,
        "split": "train",
        "seed": seed,
        "count": len(chosen),
        "calibrate_method": method_key,
        "mixed_adverse_count": adverse_cutoff,
        "excluded_sensitive_nodes": excluded,
        "manifest_sha256": manifest["manifest_sha256"],
        "record_ids": [r["id"] for r in chosen],
        "records_sha256": canonical_sha256([r["id"] for r in chosen]),
    }
    calib_path = out_dir / "calibration-manifest.json"
    calib_path.write_text(json.dumps(calib_manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "exported": True,
        "filename": int8_path.name,
        "bytes": int8_path.stat().st_size,
        "sha256": file_sha256(int8_path),
        "quant_format": "QDQ",
        "per_channel": True,
        "calibrate_method": method_key,
        "mixed_adverse_count": adverse_cutoff,
        "excluded_sensitive_nodes": excluded,
        "calibration_count": len(chosen),
        "calibration_manifest_sha256": file_sha256(calib_path),
    }


def export_student_fp16_onnx(
    fp32_onnx_path: str | Path,
    output_fp16_path: str | Path,
    *,
    max_cloudflare_mib: float = 23.5,
    checkpoint_path: str | Path | None = None,
    image_size: tuple[int, int] = (512, 1024),
) -> dict[str, Any]:
    """Convert FP32 ONNX to a valid WebGPU FP16 ONNX graph (keep_io_types=True) and verify < 23.5 MiB."""
    import onnx

    src = Path(fp32_onnx_path)
    dst = Path(output_fp16_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    converter_used = "onnxconverter_common"

    try:
        from onnxconverter_common import float16 as onnx_fp16

        model = onnx.load(str(src))
        model_fp16 = onnx_fp16.convert_float_to_float16(model, keep_io_types=True)
        onnx.save(model_fp16, str(dst))
    except Exception:
        # Fallback: export valid FP32-I/O + FP16-body graph directly via PyTorch Cast wrapper
        if checkpoint_path is not None and Path(checkpoint_path).is_file():
            import inspect

            converter_used = "pytorch_fp16_cast_wrapper"
            pt_model, _ = load_model_checkpoint(checkpoint_path, map_location="cpu")
            pt_model = pt_model.eval().half()

            class _FP16IOWrapper(torch.nn.Module):
                def __init__(self, inner: torch.nn.Module) -> None:
                    super().__init__()
                    self.inner = inner

                def forward(self, image: torch.Tensor) -> torch.Tensor:
                    return self.inner(image.half()).float()

            dummy = torch.randn(1, 3, int(image_size[0]), int(image_size[1]), dtype=torch.float32)
            kw: dict[str, Any] = {
                "input_names": ["image"],
                "output_names": ["logits"],
                "opset_version": 17,
                "do_constant_folding": True,
                "dynamic_axes": {"image": {0: "batch"}, "logits": {0: "batch"}},
            }
            if "dynamo" in inspect.signature(torch.onnx.export).parameters:
                kw["dynamo"] = False
            torch.onnx.export(_FP16IOWrapper(pt_model).eval(), (dummy,), str(dst), **kw)
        else:
            raise RuntimeError(
                "onnxconverter-common is required for valid FP16 ONNX conversion when checkpoint_path is not provided. "
                "Install via: pip install onnxconverter-common"
            )

    ort_valid = False
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        probe = np.zeros((1, 3, int(image_size[0]), int(image_size[1])), dtype=np.float32)
        out = sess.run(None, {in_name: probe})[0]
        ort_valid = bool(np.isfinite(out).all())
    except Exception:
        ort_valid = False

    size_bytes = dst.stat().st_size
    size_mib = size_bytes / (1024.0 * 1024.0)
    return {
        "exported": True,
        "converter": converter_used,
        "ort_verified": ort_valid,
        "filename": dst.name,
        "bytes": size_bytes,
        "mib": round(size_mib, 3),
        "sha256": file_sha256(dst),
        "cloudflare_pages_25mib_safe": size_mib <= float(max_cloudflare_mib),
    }


def assess_int8_acceptance(
    fp32_val_metrics: Mapping[str, Any],
    int8_val_metrics: Mapping[str, Any],
    fp32_benchmark: Mapping[str, Any],
    int8_benchmark: Mapping[str, Any],
    *,
    max_miou_drop_pp: float = 1.0,
    max_safety_miou_drop_pp: float = 1.5,
    minimum_speedup: float = 1.20,
) -> dict[str, Any]:
    """Validation-only deployment gate for accepting INT8 over FP32."""
    if fp32_val_metrics.get("split") != "validation" or int8_val_metrics.get("split") != "validation":
        raise ValueError("INT8 acceptance gate must use validation metrics only (never locked_eval)")

    miou_drop_pp = 100.0 * (float(fp32_val_metrics["miou"]) - float(int8_val_metrics["miou"]))
    safety_drop_pp = 100.0 * (
        float(fp32_val_metrics["safety_critical_miou"]) - float(int8_val_metrics["safety_critical_miou"])
    )
    fp32_p50 = float(fp32_benchmark["latency_ms"]["p50"])
    int8_p50 = float(int8_benchmark["latency_ms"]["p50"])
    speedup = fp32_p50 / max(int8_p50, 1e-9)
    size_ratio = float(int8_benchmark["model_bytes"]) / max(1.0, float(fp32_benchmark["model_bytes"]))

    checks = {
        "miou_drop_within_limit": miou_drop_pp <= max_miou_drop_pp,
        "safety_miou_drop_within_limit": safety_drop_pp <= max_safety_miou_drop_pp,
        "file_size_smaller": int(int8_benchmark["model_bytes"]) < int(fp32_benchmark["model_bytes"]),
        "cpu_p50_speedup_met": speedup >= minimum_speedup,
    }
    accepted = all(checks.values())
    return {
        "accepted": accepted,
        "selected_format": "INT8" if accepted else "FP32",
        "checks": checks,
        "miou_drop_pp": round(miou_drop_pp, 4),
        "safety_miou_drop_pp": round(safety_drop_pp, 4),
        "cpu_p50_speedup": round(speedup, 4),
        "file_size_ratio_int8_over_fp32": round(size_ratio, 4),
        "thresholds": {
            "max_miou_drop_pp": max_miou_drop_pp,
            "max_safety_miou_drop_pp": max_safety_miou_drop_pp,
            "minimum_speedup": minimum_speedup,
        },
    }
