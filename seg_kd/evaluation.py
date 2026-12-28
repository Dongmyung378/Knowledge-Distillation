"""Frozen evaluation, 19-class & safety-critical mIoU, ECE calibration, and weather/time slicing."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from .data import canonical_sha256, file_sha256, make_dataloader, records_for_split
from .models import count_parameters, load_model_checkpoint, weights_sha256
from .taxonomy import (
    CLASS_NAMES,
    IGNORE_INDEX,
    NUM_CLASSES,
    SAFETY_CRITICAL_CLASSES,
    SAFETY_CRITICAL_INDICES,
)


class SegmentationMeter:
    """Exact confusion-matrix + ECE + attribute-slice accumulator for semantic segmentation."""

    def __init__(self, num_classes: int = NUM_CLASSES, *, ignore_index: int = IGNORE_INDEX, ece_bins: int = 15) -> None:
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.ece_bins = int(ece_bins)
        self.confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.slice_confusions: dict[str, np.ndarray] = defaultdict(
            lambda: np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        )
        self.bin_counts = np.zeros(self.ece_bins, dtype=np.int64)
        self.bin_correct = np.zeros(self.ece_bins, dtype=np.float64)
        self.bin_conf_sum = np.zeros(self.ece_bins, dtype=np.float64)
        self.image_count = 0

    def _accumulate_cm(self, cm: np.ndarray, preds: np.ndarray, targets: np.ndarray) -> None:
        valid = (targets != self.ignore_index) & (targets >= 0) & (targets < self.num_classes)
        if not np.any(valid):
            return
        t = targets[valid].astype(np.int64)
        p = preds[valid].astype(np.int64)
        idx = t * self.num_classes + p
        cm += np.bincount(idx, minlength=self.num_classes * self.num_classes).reshape(self.num_classes, self.num_classes)

    def update(
        self,
        logits: torch.Tensor | np.ndarray,
        targets: torch.Tensor | np.ndarray,
        *,
        weathers: list[str] | None = None,
        timeofdays: list[str] | None = None,
    ) -> None:
        if isinstance(logits, np.ndarray):
            logits_t = torch.from_numpy(logits).float()
        else:
            logits_t = logits.detach().float().cpu()
        if isinstance(targets, np.ndarray):
            targets_t = torch.from_numpy(targets).long()
        else:
            targets_t = targets.detach().long().cpu()

        if logits_t.shape[-2:] != targets_t.shape[-2:]:
            logits_t = F.interpolate(logits_t, size=targets_t.shape[-2:], mode="bilinear", align_corners=False)

        probs = F.softmax(logits_t, dim=1)
        conf, preds = probs.max(dim=1)

        preds_np = preds.numpy()
        targets_np = targets_t.numpy()
        conf_np = conf.numpy()

        batch_size = int(targets_np.shape[0])
        self.image_count += batch_size
        self._accumulate_cm(self.confusion, preds_np, targets_np)

        # Slice confusion matrices by weather and timeofday (e.g., daytime / night / rainy).
        for i in range(batch_size):
            if timeofdays is not None:
                key = f"timeofday:{timeofdays[i]}"
                self._accumulate_cm(self.slice_confusions[key], preds_np[i], targets_np[i])
            if weathers is not None:
                key = f"weather:{weathers[i]}"
                self._accumulate_cm(self.slice_confusions[key], preds_np[i], targets_np[i])

        # Pixel-level Expected Calibration Error (ECE) over valid pixels.
        valid = (targets_np != self.ignore_index) & (targets_np >= 0) & (targets_np < self.num_classes)
        if np.any(valid):
            v_conf = np.clip(conf_np[valid], 0.0, 1.0)
            v_corr = (preds_np[valid] == targets_np[valid]).astype(np.float64)
            bin_idx = np.minimum((v_conf * self.ece_bins).astype(np.int64), self.ece_bins - 1)
            self.bin_counts += np.bincount(bin_idx, minlength=self.ece_bins)
            self.bin_correct += np.bincount(bin_idx, weights=v_corr, minlength=self.ece_bins)
            self.bin_conf_sum += np.bincount(bin_idx, weights=v_conf, minlength=self.ece_bins)

    @torch.no_grad()
    def update_gpu(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        weathers: list[str] | None = None,
        timeofdays: list[str] | None = None,
        track_per_image_cm: list[np.ndarray] | None = None,
    ) -> None:
        """GPU-accelerated confusion & ECE update via torch.bincount (eliminates CPU sync bottleneck)."""
        logits_t = logits.detach().float()
        targets_t = targets.detach().to(device=logits_t.device, dtype=torch.long)
        if logits_t.shape[-2:] != targets_t.shape[-2:]:
            logits_t = F.interpolate(logits_t, size=targets_t.shape[-2:], mode="bilinear", align_corners=False)

        probs = F.softmax(logits_t, dim=1)
        conf, preds = probs.max(dim=1)
        valid = (targets_t != self.ignore_index) & (targets_t >= 0) & (targets_t < self.num_classes)

        batch_size = int(targets_t.shape[0])
        self.image_count += batch_size

        if bool(valid.any()):
            idx = targets_t[valid] * self.num_classes + preds[valid]
            cm_gpu = torch.bincount(idx, minlength=self.num_classes * self.num_classes).reshape(
                self.num_classes, self.num_classes
            )
            self.confusion += cm_gpu.cpu().numpy().astype(np.int64)

            v_conf = conf[valid].clamp(0.0, 1.0)
            v_corr = (preds[valid] == targets_t[valid]).float()
            bin_idx = torch.clamp((v_conf * self.ece_bins).long(), max=self.ece_bins - 1)
            self.bin_counts += torch.bincount(bin_idx, minlength=self.ece_bins).cpu().numpy().astype(np.int64)
            self.bin_correct += torch.bincount(bin_idx, weights=v_corr, minlength=self.ece_bins).cpu().numpy().astype(np.float64)
            self.bin_conf_sum += torch.bincount(bin_idx, weights=v_conf, minlength=self.ece_bins).cpu().numpy().astype(np.float64)

        need_per_image = (weathers is not None) or (timeofdays is not None) or (track_per_image_cm is not None)
        if need_per_image:
            for i in range(batch_size):
                vi = valid[i]
                if bool(vi.any()):
                    idx_i = targets_t[i][vi] * self.num_classes + preds[i][vi]
                    cm_i = (
                        torch.bincount(idx_i, minlength=self.num_classes * self.num_classes)
                        .reshape(self.num_classes, self.num_classes)
                        .cpu()
                        .numpy()
                        .astype(np.int64)
                    )
                else:
                    cm_i = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
                if track_per_image_cm is not None:
                    track_per_image_cm.append(cm_i)
                if timeofdays is not None:
                    self.slice_confusions[f"timeofday:{timeofdays[i]}"] += cm_i
                if weathers is not None:
                    self.slice_confusions[f"weather:{weathers[i]}"] += cm_i

    @staticmethod
    def _metrics_from_cm(cm: np.ndarray) -> dict[str, Any]:
        tp = np.diag(cm).astype(np.float64)
        gt = cm.sum(axis=1).astype(np.float64)
        pred = cm.sum(axis=0).astype(np.float64)
        union = gt + pred - tp
        valid_classes = union > 0
        ious = np.full(cm.shape[0], np.nan, dtype=np.float64)
        ious[valid_classes] = tp[valid_classes] / union[valid_classes]

        recalls = np.full(cm.shape[0], np.nan, dtype=np.float64)
        gt_present = gt > 0
        recalls[gt_present] = tp[gt_present] / gt[gt_present]

        total_pixels = float(cm.sum())
        pixel_acc = float(tp.sum() / total_pixels) if total_pixels > 0 else 0.0
        miou = float(np.nanmean(ious)) if np.any(valid_classes) else 0.0
        mean_acc = float(np.nanmean(recalls)) if np.any(gt_present) else 0.0

        safety_vals = [ious[idx] for idx in SAFETY_CRITICAL_INDICES if idx < len(ious) and not np.isnan(ious[idx])]
        safety_miou = float(np.mean(safety_vals)) if safety_vals else 0.0

        return {
            "miou": miou,
            "safety_critical_miou": safety_miou,
            "pixel_accuracy": pixel_acc,
            "mean_class_accuracy": mean_acc,
            "valid_pixels": int(total_pixels),
            "present_classes": int(valid_classes.sum()),
            "per_class_iou": {
                CLASS_NAMES[i]: (None if np.isnan(ious[i]) else round(float(ious[i]), 6))
                for i in range(min(cm.shape[0], len(CLASS_NAMES)))
            },
        }

    def compute(self, *, split: str = "validation") -> dict[str, Any]:
        summary = self._metrics_from_cm(self.confusion)
        total_ece_pixels = int(self.bin_counts.sum())
        if total_ece_pixels > 0:
            non_empty = self.bin_counts > 0
            bin_acc = np.zeros_like(self.bin_correct)
            bin_conf = np.zeros_like(self.bin_conf_sum)
            bin_acc[non_empty] = self.bin_correct[non_empty] / self.bin_counts[non_empty]
            bin_conf[non_empty] = self.bin_conf_sum[non_empty] / self.bin_counts[non_empty]
            weights = self.bin_counts / float(total_ece_pixels)
            ece = float(np.sum(weights * np.abs(bin_acc - bin_conf)))
        else:
            ece = 0.0

        slices = {}
        for slice_key, cm in sorted(self.slice_confusions.items()):
            if int(cm.sum()) == 0:
                continue
            s_res = self._metrics_from_cm(cm)
            slices[slice_key] = {
                "miou": round(s_res["miou"], 6),
                "safety_critical_miou": round(s_res["safety_critical_miou"], 6),
                "pixel_accuracy": round(s_res["pixel_accuracy"], 6),
                "valid_pixels": s_res["valid_pixels"],
            }

        return {
            "schema_version": 2,
            "split": split,
            "image_count": self.image_count,
            "miou": round(summary["miou"], 6),
            "miou_percent": round(summary["miou"] * 100.0, 3),
            "safety_critical_classes": list(SAFETY_CRITICAL_CLASSES),
            "safety_critical_miou": round(summary["safety_critical_miou"], 6),
            "safety_critical_miou_percent": round(summary["safety_critical_miou"] * 100.0, 3),
            "pixel_accuracy": round(summary["pixel_accuracy"], 6),
            "mean_class_accuracy": round(summary["mean_class_accuracy"], 6),
            "ece": round(ece, 6),
            "valid_pixels": summary["valid_pixels"],
            "present_classes": summary["present_classes"],
            "per_class_iou": summary["per_class_iou"],
            "slices": slices,
        }


@torch.no_grad()
def evaluate_pytorch_model(
    model: torch.nn.Module,
    dataloader,
    *,
    device: torch.device,
    split: str = "validation",
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    return_per_image_cms: bool = False,
) -> dict[str, Any]:
    model.eval()
    meter = SegmentationMeter()
    per_image_cms: list[np.ndarray] | None = [] if return_per_image_cms else None
    for batch in dataloader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"]
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(images, return_features=False) if _supports_return_features(model) else model(images)
        logits = out["logits"] if isinstance(out, dict) else out
        meter.update_gpu(
            logits,
            masks,
            weathers=list(batch["weather"]),
            timeofdays=list(batch["timeofday"]),
            track_per_image_cm=per_image_cms,
        )
    res = meter.compute(split=split)
    if return_per_image_cms and per_image_cms is not None:
        res["per_image_confusions"] = per_image_cms
    return res


def _supports_return_features(model: torch.nn.Module) -> bool:
    return hasattr(model, "feature_channels")


def evaluate_onnx_model(
    onnx_path: str | Path,
    dataloader,
    *,
    split: str = "validation",
    threads: int = 1,
    provider: str = "CPUExecutionProvider",
) -> dict[str, Any]:
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = int(threads)
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=[provider])
    input_name = session.get_inputs()[0].name

    meter = SegmentationMeter()
    for batch in dataloader:
        images = batch["image"].numpy().astype(np.float32)
        masks = batch["mask"]
        logits_np = session.run(None, {input_name: images})[0]
        meter.update(
            logits_np,
            masks,
            weathers=list(batch["weather"]),
            timeofdays=list(batch["timeofday"]),
        )
    result = meter.compute(split=split)
    result["runtime_backend"] = f"onnxruntime:{provider}"
    result["model_sha256"] = file_sha256(onnx_path)
    result["model_bytes"] = Path(onnx_path).stat().st_size
    return result


def evaluate_artifact(
    model_path: str | Path,
    manifest: Mapping[str, Any],
    dataset_root: str | Path,
    *,
    split: str = "locked_eval",
    image_size: tuple[int, int] = (512, 1024),
    batch_size: int = 4,
    num_workers: int = 0,
    device_spec: str = "cpu",
    threads: int = 1,
    freeze_path: str | Path | None = None,
) -> dict[str, Any]:
    path = Path(model_path)
    if freeze_path is not None:
        validate_evaluation_freeze(freeze_path, manifest=manifest, model_path=path)

    records = records_for_split(manifest, split)
    loader = make_dataloader(
        records,
        dataset_root,
        image_size=image_size,
        batch_size=batch_size,
        training=False,
        num_workers=num_workers,
        pin_memory=device_spec.startswith("cuda"),
    )
    if path.suffix.lower() == ".onnx":
        result = evaluate_onnx_model(path, loader, split=split, threads=threads)
    elif path.suffix.lower() in {".pt", ".pth"}:
        device = torch.device(device_spec if (device_spec != "auto") else ("cuda" if torch.cuda.is_available() else "cpu"))
        model, payload = load_model_checkpoint(path, map_location=device)
        model.to(device).eval()
        result = evaluate_pytorch_model(model, loader, device=device, split=split)
        result["runtime_backend"] = f"pytorch:{device}"
        result["model_sha256"] = file_sha256(path)
        result["weights_sha256"] = weights_sha256(model)
        result["parameter_count"] = count_parameters(model)
        result["arch"] = payload.get("arch")
        result["role"] = payload.get("role")
        result["model_bytes"] = path.stat().st_size
    else:
        raise ValueError(f"Unsupported model extension: {path.suffix}")

    result["manifest_sha256"] = manifest["manifest_sha256"]
    result["image_size"] = [int(image_size[0]), int(image_size[1])]
    if freeze_path is not None:
        result["freeze_sha256"] = file_sha256(freeze_path)
    return result


def create_evaluation_freeze(
    manifest: Mapping[str, Any],
    model_paths: Mapping[str, str | Path],
    output_path: str | Path,
    *,
    plan_path: str | Path | None = None,
    note: str = "Frozen before locked_eval or zero_shot_eval inference.",
) -> dict[str, Any]:
    """Cryptographically freeze manifest and candidate models prior to locked evaluation."""
    models_block = {}
    for label, p in sorted(model_paths.items()):
        path = Path(p)
        models_block[label] = {
            "filename": path.name,
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
    freeze = {
        "schema_version": 2,
        "dataset": manifest["dataset"],
        "manifest_sha256": manifest["manifest_sha256"],
        "inventory_sha256": manifest["inventory_sha256"],
        "plan_sha256": file_sha256(plan_path) if plan_path is not None else None,
        "models": models_block,
        "note": note,
    }
    freeze["freeze_sha256"] = canonical_sha256(freeze)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return freeze


def validate_evaluation_freeze(
    freeze_path: str | Path,
    *,
    manifest: Mapping[str, Any],
    model_path: str | Path,
) -> dict[str, Any]:
    freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    expected = canonical_sha256({k: v for k, v in freeze.items() if k != "freeze_sha256"})
    if freeze.get("freeze_sha256") != expected:
        raise ValueError("Evaluation freeze checksum mismatch")
    if freeze.get("manifest_sha256") != manifest.get("manifest_sha256"):
        raise ValueError("Manifest checksum does not match evaluation freeze")
    model_sha = file_sha256(model_path)
    recorded_shas = {entry["sha256"] for entry in freeze.get("models", {}).values()}
    if model_sha not in recorded_shas:
        raise ValueError(f"Model {Path(model_path).name} SHA-256 is not present in evaluation freeze")
    return freeze


@torch.no_grad()
def fit_temperature_scaling(
    model: torch.nn.Module,
    val_loader,
    *,
    device: torch.device,
    t_min: float = 0.40,
    t_max: float = 2.60,
    coarse_steps: int = 45,
) -> float:
    """Fit a single scalar temperature T* minimizing pixel NLL strictly on validation."""
    model.eval()
    temps = torch.linspace(float(t_min), float(t_max), int(coarse_steps), device=device)
    nll_sums = torch.zeros_like(temps)
    total_valid = 0

    for batch in val_loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        out = model(images, return_features=False) if _supports_return_features(model) else model(images)
        logits = (out["logits"] if isinstance(out, dict) else out).float()
        if logits.shape[-2:] != masks.shape[-2:]:
            logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
        valid_px = int((masks != IGNORE_INDEX).sum().item())
        if valid_px == 0:
            continue
        total_valid += valid_px
        for ti, t_val in enumerate(temps):
            nll_sums[ti] += F.cross_entropy(logits / t_val, masks, ignore_index=IGNORE_INDEX, reduction="sum")

    if total_valid == 0:
        return 1.0
    t_coarse = float(temps[int(torch.argmin(nll_sums / float(total_valid)).item())].item())

    fine_temps = torch.linspace(max(0.15, t_coarse - 0.05), t_coarse + 0.05, 11, device=device)
    fine_sums = torch.zeros_like(fine_temps)
    for batch in val_loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        out = model(images, return_features=False) if _supports_return_features(model) else model(images)
        logits = (out["logits"] if isinstance(out, dict) else out).float()
        if logits.shape[-2:] != masks.shape[-2:]:
            logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
        for ti, t_val in enumerate(fine_temps):
            fine_sums[ti] += F.cross_entropy(logits / t_val, masks, ignore_index=IGNORE_INDEX, reduction="sum")
    return round(float(fine_temps[int(torch.argmin(fine_sums).item())].item()), 4)


@torch.no_grad()
def evaluate_temperature_scaled_model(
    model: torch.nn.Module,
    dataloader,
    *,
    temperature: float,
    device: torch.device,
    split: str = "locked_eval",
) -> dict[str, Any]:
    """Compare raw (T=1.0) vs temperature-scaled (T=temperature) ECE and mIoU parity."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    model.eval()
    meter_raw = SegmentationMeter()
    meter_cal = SegmentationMeter()
    for batch in dataloader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"]
        out = model(images, return_features=False) if _supports_return_features(model) else model(images)
        logits = (out["logits"] if isinstance(out, dict) else out).float()
        weathers = list(batch["weather"])
        timeofdays = list(batch["timeofday"])
        meter_raw.update(logits, masks, weathers=weathers, timeofdays=timeofdays)
        meter_cal.update(logits / float(temperature), masks, weathers=weathers, timeofdays=timeofdays)

    raw_res = meter_raw.compute(split=split)
    cal_res = meter_cal.compute(split=split)
    return {
        "split": split,
        "temperature": round(float(temperature), 4),
        "miou_before": raw_res["miou"],
        "miou_after": cal_res["miou"],
        "ece_before": raw_res["ece"],
        "ece_after": cal_res["ece"],
        "ece_reduction_pct": round((1.0 - cal_res["ece"] / max(raw_res["ece"], 1e-9)) * 100.0, 2),
    }


def _iter_artifact_logits(
    model_path: str | Path,
    dataloader,
    *,
    device_spec: str = "cpu",
    threads: int = 4,
):
    """Yield ``(logits_float_tensor, masks_tensor, batch)`` for either `.onnx` or `.pt` models."""
    path = Path(model_path)
    if path.suffix.lower() == ".onnx":
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        session = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
        in_name = session.get_inputs()[0].name
        for batch in dataloader:
            images_np = batch["image"].numpy().astype(np.float32)
            logits_np = session.run(None, {in_name: images_np})[0]
            yield torch.from_numpy(logits_np).float(), batch["mask"], batch
    elif path.suffix.lower() in {".pt", ".pth"}:
        device = torch.device(device_spec if (device_spec != "auto") else ("cuda" if torch.cuda.is_available() else "cpu"))
        model, _ = load_model_checkpoint(path, map_location=device)
        model.to(device).eval()
        with torch.no_grad():
            for batch in dataloader:
                images = batch["image"].to(device, non_blocking=True)
                out = model(images, return_features=False) if _supports_return_features(model) else model(images)
                logits = (out["logits"] if isinstance(out, dict) else out).float().cpu()
                yield logits, batch["mask"], batch
    else:
        raise ValueError(f"Unsupported model extension: {path.suffix}")


def fit_temperature_scaling_artifact(
    model_path: str | Path,
    manifest: Mapping[str, Any],
    dataset_root: str | Path,
    *,
    split: str = "validation",
    image_size: tuple[int, int] = (384, 768),
    batch_size: int = 1,
    device_spec: str = "cpu",
    threads: int = 4,
    t_min: float = 0.40,
    t_max: float = 2.60,
    coarse_steps: int = 45,
) -> float:
    """Fit optimal temperature T* on `.onnx` or `.pt` artifacts strictly using ``validation``."""
    if split != "validation":
        raise ValueError("Temperature scaling must be fit on the validation split only")
    records = records_for_split(manifest, split)
    loader = make_dataloader(records, dataset_root, image_size=image_size, batch_size=batch_size, training=False, num_workers=0)

    temps = torch.linspace(float(t_min), float(t_max), int(coarse_steps))
    nll_sums = torch.zeros_like(temps)
    total_valid = 0
    for logits, masks, _ in _iter_artifact_logits(model_path, loader, device_spec=device_spec, threads=threads):
        if logits.shape[-2:] != masks.shape[-2:]:
            logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
        valid_px = int((masks != IGNORE_INDEX).sum().item())
        if valid_px == 0:
            continue
        total_valid += valid_px
        for ti, t_val in enumerate(temps):
            nll_sums[ti] += F.cross_entropy(logits / t_val, masks, ignore_index=IGNORE_INDEX, reduction="sum")

    if total_valid == 0:
        return 1.0
    t_coarse = float(temps[int(torch.argmin(nll_sums / float(total_valid)).item())].item())
    fine_temps = torch.linspace(max(0.15, t_coarse - 0.05), t_coarse + 0.05, 11)
    fine_sums = torch.zeros_like(fine_temps)
    for logits, masks, _ in _iter_artifact_logits(model_path, loader, device_spec=device_spec, threads=threads):
        if logits.shape[-2:] != masks.shape[-2:]:
            logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
        for ti, t_val in enumerate(fine_temps):
            fine_sums[ti] += F.cross_entropy(logits / t_val, masks, ignore_index=IGNORE_INDEX, reduction="sum")
    return round(float(fine_temps[int(torch.argmin(fine_sums).item())].item()), 4)


def evaluate_temperature_scaled_artifact(
    model_path: str | Path,
    manifest: Mapping[str, Any],
    dataset_root: str | Path,
    *,
    temperature: float,
    split: str = "locked_eval",
    image_size: tuple[int, int] = (384, 768),
    batch_size: int = 1,
    device_spec: str = "cpu",
    threads: int = 4,
) -> dict[str, Any]:
    """Evaluate raw vs temperature-scaled ECE and mIoU parity on `.onnx` or `.pt` artifacts."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    records = records_for_split(manifest, split)
    loader = make_dataloader(records, dataset_root, image_size=image_size, batch_size=batch_size, training=False, num_workers=0)
    meter_raw = SegmentationMeter()
    meter_cal = SegmentationMeter()
    for logits, masks, batch in _iter_artifact_logits(model_path, loader, device_spec=device_spec, threads=threads):
        weathers = list(batch["weather"])
        timeofdays = list(batch["timeofday"])
        meter_raw.update(logits, masks, weathers=weathers, timeofdays=timeofdays)
        meter_cal.update(logits / float(temperature), masks, weathers=weathers, timeofdays=timeofdays)
    raw_res = meter_raw.compute(split=split)
    cal_res = meter_cal.compute(split=split)
    return {
        "split": split,
        "temperature": round(float(temperature), 4),
        "miou_before": raw_res["miou"],
        "miou_after": cal_res["miou"],
        "safety_miou_before": raw_res["safety_critical_miou"],
        "safety_miou_after": cal_res["safety_critical_miou"],
        "ece_before": raw_res["ece"],
        "ece_after": cal_res["ece"],
        "ece_reduction_pct": round((1.0 - cal_res["ece"] / max(raw_res["ece"], 1e-9)) * 100.0, 2),
    }


ROBUSTNESS_MODES: tuple[str, ...] = (
    "clean",
    "night_lowlight",
    "motion_blur",
    "fog_lowcontrast",
    "sensor_noise",
)


def corrupt_pil_deterministic(pil_img, mode: str, rng: np.random.Generator):
    """Apply exact deterministic v3-max/v4-final stress-test corruption to a PIL RGB image."""
    from PIL import Image, ImageEnhance, ImageFilter

    if mode == "clean":
        return pil_img
    if mode == "night_lowlight":
        return ImageEnhance.Brightness(pil_img).enhance(0.35)
    if mode == "motion_blur":
        return pil_img.filter(ImageFilter.GaussianBlur(radius=2.0))
    if mode == "fog_lowcontrast":
        arr = np.asarray(pil_img, dtype=np.float32)
        fogged = np.clip(arr * 0.60 + 215.0 * 0.40, 0, 255).astype(np.uint8)
        return Image.fromarray(fogged)
    if mode == "sensor_noise":
        arr = np.asarray(pil_img, dtype=np.float32)
        noisy = np.clip(arr + rng.normal(0.0, 18.0, size=arr.shape), 0, 255).astype(np.uint8)
        return Image.fromarray(noisy)
    raise ValueError(f"Unsupported corruption mode: {mode!r}")


def evaluate_robustness_stress_test(
    model_path: str | Path,
    manifest: Mapping[str, Any],
    dataset_root: str | Path,
    *,
    split: str = "locked_eval",
    max_frames: int = 200,
    image_size: tuple[int, int] = (384, 768),
    seed: int = 378,
    modes: tuple[str, ...] = ROBUSTNESS_MODES,
    device_spec: str = "cpu",
    threads: int = 4,
) -> dict[str, dict[str, float]]:
    """Run the deterministic 4-corruption stress test (exact v4-final protocol) on `.onnx` or `.pt`."""
    from PIL import Image
    from torchvision.transforms import functional as TF

    from .data import IMAGENET_MEAN, IMAGENET_STD, safe_dataset_path
    from .taxonomy import map_mask_to_train_ids

    root = Path(dataset_root)
    records = records_for_split(manifest, split)[: int(max_frames)]
    h, w = int(image_size[0]), int(image_size[1])
    raw_items: list[tuple[Any, torch.Tensor]] = []
    for rec in records:
        img_rel = rec.get("image_path") or rec["image_relpath"]
        mask_rel = rec.get("mask_path") or rec["mask_relpath"]
        with Image.open(safe_dataset_path(root, img_rel)) as im:
            img = im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        with Image.open(safe_dataset_path(root, mask_rel)) as mk:
            mask_rs = mk.resize((w, h), Image.Resampling.NEAREST)
            mask_arr = map_mask_to_train_ids(np.asarray(mask_rs), rec.get("label_format", "train_id"))
        raw_items.append((img, torch.from_numpy(mask_arr.astype(np.int64)).unsqueeze(0)))

    path = Path(model_path)
    is_onnx = path.suffix.lower() == ".onnx"
    sess = None
    in_name = None
    model = None
    device = torch.device(device_spec if (device_spec != "auto") else ("cuda" if torch.cuda.is_available() else "cpu"))
    if is_onnx:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
    else:
        model, _ = load_model_checkpoint(path, map_location=device)
        model.to(device).eval()

    results: dict[str, dict[str, float]] = {}
    for mode in modes:
        rng = np.random.default_rng(seed)
        meter = SegmentationMeter()
        for img, mask_t in raw_items:
            c_img = corrupt_pil_deterministic(img, mode, rng)
            x = TF.normalize(TF.to_tensor(c_img), mean=IMAGENET_MEAN, std=IMAGENET_STD).unsqueeze(0)
            if is_onnx:
                assert sess is not None and in_name is not None
                logits = sess.run(None, {in_name: x.numpy().astype(np.float32)})[0]
            else:
                assert model is not None
                with torch.no_grad():
                    out = model(x.to(device), return_features=False) if _supports_return_features(model) else model(x.to(device))
                logits = (out["logits"] if isinstance(out, dict) else out).float().cpu()
            meter.update(logits, mask_t)
        mres = meter.compute(split=split)
        results[mode] = {
            "miou": mres["miou"],
            "safety_critical_miou": mres["safety_critical_miou"],
        }
    return results


def paired_bootstrap_miou_ci(
    cms_a: list[np.ndarray],
    cms_b: list[np.ndarray],
    *,
    num_resamples: int = 10000,
    seed: int = 378,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact paired bootstrap 95% CI for delta mIoU (B - A) via per-image confusion matrices."""
    if len(cms_a) != len(cms_b) or not cms_a:
        raise ValueError("cms_a and cms_b must be non-empty lists of identical length")
    arr_a = np.stack([np.asarray(c, dtype=np.int64) for c in cms_a], axis=0)  # [N, C, C]
    arr_b = np.stack([np.asarray(c, dtype=np.int64) for c in cms_b], axis=0)
    n_imgs = arr_a.shape[0]
    rng = np.random.default_rng(seed)

    def _cm_miou(cm: np.ndarray) -> float:
        tp = np.diag(cm).astype(np.float64)
        union = cm.sum(axis=1).astype(np.float64) + cm.sum(axis=0).astype(np.float64) - tp
        valid = union > 0
        return float(np.mean(tp[valid] / union[valid])) if np.any(valid) else 0.0

    obs_a = _cm_miou(arr_a.sum(axis=0))
    obs_b = _cm_miou(arr_b.sum(axis=0))
    obs_diff_pp = (obs_b - obs_a) * 100.0

    deltas = np.empty(int(num_resamples), dtype=np.float64)
    batch_chunk = 500
    for start in range(0, int(num_resamples), batch_chunk):
        end = min(int(num_resamples), start + batch_chunk)
        k = end - start
        idx = rng.integers(0, n_imgs, size=(k, n_imgs))
        # Vectorized confusion-matrix summation via integer weights
        counts = np.zeros((k, n_imgs), dtype=np.int64)
        for r in range(k):
            counts[r] = np.bincount(idx[r], minlength=n_imgs)
        sum_a = np.tensordot(counts, arr_a, axes=([1], [0]))  # [k, C, C]
        sum_b = np.tensordot(counts, arr_b, axes=([1], [0]))
        for r in range(k):
            deltas[start + r] = (_cm_miou(sum_b[r]) - _cm_miou(sum_a[r])) * 100.0

    lo = float(np.quantile(deltas, alpha / 2.0))
    hi = float(np.quantile(deltas, 1.0 - alpha / 2.0))
    p_value_two_sided = float(2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0)))
    return {
        "n_images": int(n_imgs),
        "num_resamples": int(num_resamples),
        "miou_a_pct": round(obs_a * 100.0, 4),
        "miou_b_pct": round(obs_b * 100.0, 4),
        "delta_pp": round(obs_diff_pp, 4),
        "ci_low_pp": round(lo, 4),
        "ci_high_pp": round(hi, 4),
        "p_value_two_sided": round(min(1.0, p_value_two_sided), 6),
        "significant_at_alpha": bool(lo > 0.0 or hi < 0.0),
    }


@torch.no_grad()
def fit_sml_statistics(
    model: torch.nn.Module,
    val_loader,
    *,
    device: torch.device,
    num_classes: int = NUM_CLASSES,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, list[float]]:
    """Fit Standardized Max Logit (SML, Jung et al. ICCV 2021) per-class (mean, std) on validation."""
    model.eval()
    count = torch.zeros(num_classes, dtype=torch.float64)
    sum_v = torch.zeros(num_classes, dtype=torch.float64)
    sum_sq = torch.zeros(num_classes, dtype=torch.float64)

    for batch in val_loader:
        images = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(images, return_features=False) if _supports_return_features(model) else model(images)
        logits = (out["logits"] if isinstance(out, dict) else out).float()
        max_l, preds = logits.max(dim=1)
        max_l_cpu = max_l.cpu().double()
        preds_cpu = preds.cpu()
        for c in range(num_classes):
            m = preds_cpu == c
            n_c = int(m.sum().item())
            if n_c > 0:
                vals = max_l_cpu[m]
                count[c] += n_c
                sum_v[c] += float(vals.sum().item())
                sum_sq[c] += float((vals * vals).sum().item())

    means = []
    stds = []
    for c in range(num_classes):
        if count[c] > 1:
            mu = float(sum_v[c] / count[c])
            var = max(float(sum_sq[c] / count[c] - mu * mu), 1e-6)
            means.append(round(mu, 6))
            stds.append(round(float(np.sqrt(var)), 6))
        else:
            means.append(0.0)
            stds.append(1.0)
    return {"class_mean": means, "class_std": stds}


def compute_ood_anomaly_score(
    logits: torch.Tensor,
    *,
    method: str = "sml",
    sml_stats: Mapping[str, list[float]] | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute pixel-wise OOD anomaly score (higher = more anomalous) for a logits tensor [B, C, H, W]."""
    x = logits.float()
    if method == "msp":
        probs = F.softmax(x / max(float(temperature), 1e-6), dim=1)
        return 1.0 - probs.max(dim=1).values
    if method == "max_logit":
        return -x.max(dim=1).values
    if method == "energy":
        t = max(float(temperature), 1e-6)
        return -t * torch.logsumexp(x / t, dim=1)
    if method == "sml":
        if sml_stats is None:
            raise ValueError("method='sml' requires validation-fitted sml_stats")
        max_l, preds = x.max(dim=1)
        mu = torch.tensor(sml_stats["class_mean"], device=x.device, dtype=torch.float32)[preds]
        sigma = torch.tensor(sml_stats["class_std"], device=x.device, dtype=torch.float32)[preds].clamp(min=1e-4)
        return -((max_l - mu) / sigma)
    raise ValueError(f"Unknown OOD scoring method: {method!r}")


def compute_ood_binary_metrics(
    anomaly_scores: np.ndarray,
    ood_labels: np.ndarray,
    *,
    max_samples: int = 2_000_000,
    seed: int = 378,
) -> dict[str, float]:
    """Compute pixel-level OOD AUROC, AP (AUPRC), and FPR@95TPR without external sklearn dependency."""
    valid = (ood_labels == 0) | (ood_labels == 1)
    scores = anomaly_scores[valid].astype(np.float64)
    labels = ood_labels[valid].astype(np.int8)
    if scores.size == 0 or labels.sum() == 0 or labels.sum() == labels.size:
        return {"auroc": 0.0, "ap": 0.0, "fpr95": 1.0, "pixels_evaluated": int(scores.size)}

    if scores.size > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(scores.size, size=max_samples, replace=False)
        scores = scores[idx]
        labels = labels[idx]

    order = np.argsort(-scores, kind="mergesort")
    y_sorted = labels[order]
    n_pos = float(y_sorted.sum())
    n_neg = float(y_sorted.size - n_pos)
    tp = np.cumsum(y_sorted, dtype=np.float64)
    fp = np.cumsum(1 - y_sorted, dtype=np.float64)
    tpr = tp / n_pos
    fpr = fp / n_neg

    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    precision = tp / np.maximum(tp + fp, 1.0)
    pos_mask = y_sorted == 1
    ap = float(precision[pos_mask].sum() / n_pos)

    idx_95 = int(np.searchsorted(tpr, 0.95, side="left"))
    fpr95 = float(fpr[min(idx_95, fpr.size - 1)])
    return {
        "auroc": round(auroc, 6),
        "ap": round(ap, 6),
        "fpr95": round(fpr95, 6),
        "pixels_evaluated": int(scores.size),
    }


def compute_aurc(confidences: np.ndarray, correct: np.ndarray, *, max_samples: int = 1_000_000, seed: int = 378) -> float:
    """Compute Area Under Risk-Coverage curve (AURC; lower = better selective prediction)."""
    c = confidences.reshape(-1).astype(np.float64)
    y = correct.reshape(-1).astype(np.float64)
    if c.size == 0:
        return 0.0
    if c.size > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(c.size, size=max_samples, replace=False)
        c = c[idx]
        y = y[idx]
    order = np.argsort(-c, kind="mergesort")
    errors = 1.0 - y[order]
    cum_risk = np.cumsum(errors) / np.arange(1, errors.size + 1, dtype=np.float64)
    return round(float(cum_risk.mean()), 6)


@torch.no_grad()
def evaluate_ood_hf_suite(
    model_or_path: Any,
    sml_stats: Mapping[str, list[float]],
    *,
    temperature: float = 1.0,
    hf_dataset_id: str = "kumuji/roadanomaly21_roadobstacle21",
    local_pairs: Mapping[str, list[tuple[np.ndarray, np.ndarray]]] | None = None,
    image_size: tuple[int, int] = (512, 1024),
    device_spec: str = "auto",
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate 4 training-free OOD anomaly detectors (MSP, MaxLogit, Energy, SML) on SMIYC splits.

    Mask convention for ``kumuji/roadanomaly21_roadobstacle21``:
    ``0 = inlier``, ``1 = anomaly/obstacle``, ``255 = void/ignore``.
    """
    from PIL import Image
    from torchvision.transforms import functional as TF

    from .taxonomy import IMAGENET_MEAN, IMAGENET_STD

    device = torch.device(device_spec if device_spec != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if isinstance(model_or_path, (str, Path)):
        model, _ = load_model_checkpoint(model_or_path, map_location=device)
    else:
        model = model_or_path
    model = model.to(device).eval()

    h, w = int(image_size[0]), int(image_size[1])
    splits_data: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    if local_pairs is not None:
        splits_data = {k: list(v) for k, v in local_pairs.items()}
    else:
        from huggingface_hub import snapshot_download

        snap_dir = Path(
            snapshot_download(
                repo_id=hf_dataset_id,
                repo_type="dataset",
                allow_patterns=[
                    "RoadAnomaly21/images/validation*",
                    "RoadAnomaly21/labels_masks/*_labels_semantic.png",
                    "RoadObstacle21/images/validation*",
                    "RoadObstacle21/labels_masks/*_labels_semantic.png",
                ],
            )
        )
        for track in ("RoadAnomaly21", "RoadObstacle21"):
            img_dir = snap_dir / track / "images"
            msk_dir = snap_dir / track / "labels_masks"
            if not img_dir.is_dir() or not msk_dir.is_dir():
                continue
            img_by_stem = {p.stem: p for p in sorted(img_dir.iterdir()) if p.is_file()}
            pairs: list[tuple[np.ndarray, np.ndarray]] = []
            for m_path in sorted(msk_dir.glob("*_labels_semantic.png")):
                if "color" in m_path.name.lower():
                    continue
                stem = m_path.name[: -len("_labels_semantic.png")]
                i_path = img_by_stem.get(stem)
                if i_path is None:
                    continue
                with Image.open(i_path) as im:
                    im_np = np.asarray(im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
                with Image.open(m_path) as mk:
                    mk_np = np.asarray(mk.resize((w, h), Image.Resampling.NEAREST), dtype=np.int32)
                if mk_np.ndim == 3:
                    mk_np = mk_np[..., 0]
                pairs.append((im_np, mk_np))
            if pairs:
                splits_data[track] = pairs

    methods = ("msp", "max_logit", "energy", "sml")
    report: dict[str, Any] = {
        "schema_version": 1,
        "dataset": hf_dataset_id if local_pairs is None else "local_ood_pairs",
        "temperature": float(temperature),
        "image_size": [h, w],
        "splits": {},
    }
    for sp_name, pairs in splits_data.items():
        all_labels: list[np.ndarray] = []
        method_scores: dict[str, list[np.ndarray]] = {m: [] for m in methods}
        for im_np, mk_np in pairs:
            x = TF.normalize(TF.to_tensor(Image.fromarray(im_np)), mean=IMAGENET_MEAN, std=IMAGENET_STD).unsqueeze(0).to(device)
            out = model(x, return_features=False) if _supports_return_features(model) else model(x)
            logits = (out["logits"] if isinstance(out, dict) else out).float()
            if logits.shape[-2:] != (h, w):
                logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
            all_labels.append(mk_np.reshape(-1))
            for m in methods:
                sc = compute_ood_anomaly_score(
                    logits, method=m, sml_stats=sml_stats if m == "sml" else None, temperature=temperature
                )
                method_scores[m].append(sc.squeeze(0).cpu().numpy().reshape(-1))
        if not all_labels:
            continue
        labels_cat = np.concatenate(all_labels, axis=0)
        sp_metrics: dict[str, Any] = {"frames": len(pairs)}
        for m in methods:
            sc_cat = np.concatenate(method_scores[m], axis=0)
            sp_metrics[m] = compute_ood_binary_metrics(sc_cat, labels_cat)
        report["splits"][sp_name] = sp_metrics

    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def generate_v5_portfolio_charts(
    summary_data: Mapping[str, Any],
    output_dir: str | Path,
) -> list[str]:
    """Generate Forest Green (#2B4C27) editorial portfolio charts with zero middle dots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cycler import cycler

    # Exact KD main color palette matching Portfolio-Cloudflare/source/scripts/project_chart_theme.py
    pal = {
        "primary": "#2B4C27",
        "primary_dark": "#1B3318",
        "secondary": "#4F7749",
        "canvas": "#F4F7F2",
        "surface": "#FFFFFF",
        "border": "#D5E0D0",
        "ink": "#182218",
        "muted": "#4D5C4C",
        "highlight_bg": "#E3EFE0",
        "series": ["#2B4C27", "#4F7749", "#64748B", "#B45309"],
    }
    plt.rcParams.update(
        {
            "figure.facecolor": pal["canvas"],
            "axes.facecolor": pal["surface"],
            "axes.edgecolor": pal["border"],
            "axes.labelcolor": pal["ink"],
            "axes.titlecolor": pal["ink"],
            "axes.titleweight": "bold",
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": cycler(color=pal["series"]),
            "grid.color": pal["border"],
            "grid.alpha": 0.65,
            "xtick.color": pal["muted"],
            "ytick.color": pal["muted"],
            "text.color": pal["ink"],
            "savefig.facecolor": pal["canvas"],
        }
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Pareto Frontier (Latency vs mIoU)
    pareto = summary_data.get("pareto_candidates", [])
    if pareto:
        fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=220)
        xs_fp32 = [float(c.get("fp32_cpu_ms", 0.0)) for c in pareto]
        ys_fp32 = [float(c.get("fp32_miou_pct", 0.0)) for c in pareto]
        xs_int8 = [float(c.get("int8_cpu_ms", 0.0)) for c in pareto]
        ys_int8 = [float(c.get("int8_miou_pct", 0.0)) for c in pareto]
        ax.scatter(xs_fp32, ys_fp32, s=85, color=pal["series"][2], label="FP32 ONNX", zorder=3)
        ax.scatter(xs_int8, ys_int8, s=110, color=pal["primary"], marker="D", label="Mixed INT8 ONNX", zorder=4)
        for c in pareto:
            ax.annotate(
                "",
                xy=(float(c.get("int8_cpu_ms", 0.0)), float(c.get("int8_miou_pct", 0.0))),
                xytext=(float(c.get("fp32_cpu_ms", 0.0)), float(c.get("fp32_miou_pct", 0.0))),
                arrowprops={"arrowstyle": "->", "color": pal["secondary"], "lw": 1.2, "alpha": 0.7},
            )
            ax.annotate(
                str(c.get("arch", "")),
                (float(c.get("int8_cpu_ms", 0.0)), float(c.get("int8_miou_pct", 0.0))),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=8.5,
                color=pal["ink"],
            )
        ax.set_xlabel("CPU Latency (ms, lower is faster)")
        ax.set_ylabel("Cityscapes Validation mIoU (%)")
        ax.set_title("Edge CNN Architecture Pareto Frontier (FP32 vs Mixed INT8)")
        ax.legend(frameon=True, facecolor=pal["surface"], edgecolor=pal["border"])
        p1 = out / "kd_v5_pareto_frontier.png"
        fig.tight_layout()
        fig.savefig(p1)
        plt.close(fig)
        saved.append(str(p1.resolve()))

    # 2. Ablation & Robustness (Seen-4 vs Unseen-11 vs BDD100K)
    ablation = summary_data.get("ablation_bars", [])
    robust = summary_data.get("robustness_bars", [])
    if ablation or robust:
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=220)
        if ablation:
            labels = [str(a["label"]) for a in ablation]
            vals = [float(a["miou_pct"]) for a in ablation]
            colors = [pal["primary"] if i == len(vals) - 1 else pal["secondary"] for i in range(len(vals))]
            bars = axes[0].bar(range(len(labels)), vals, color=colors, width=0.58)
            axes[0].set_xticks(range(len(labels)))
            axes[0].set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
            axes[0].set_ylabel("mIoU (%)")
            axes[0].set_title("Distillation Method Progression (Locked Eval)")
            for b_bar, v in zip(bars, vals):
                axes[0].text(b_bar.get_x() + b_bar.get_width() / 2.0, v + 0.4, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5)
        else:
            axes[0].axis("off")

        if robust:
            r_labels = [str(r["label"]) for r in robust]
            r_vals = [float(r["miou_pct"]) for r in robust]
            r_colors = [pal["series"][i % len(pal["series"])] for i in range(len(r_vals))]
            bars2 = axes[1].bar(range(len(r_labels)), r_vals, color=r_colors, width=0.55)
            axes[1].set_xticks(range(len(r_labels)))
            axes[1].set_xticklabels(r_labels, rotation=18, ha="right", fontsize=8.5)
            axes[1].set_ylabel("mIoU (%)")
            axes[1].set_title("Domain Generalization (Seen-4 vs Unseen-11 vs BDD100K)")
            for b_bar, v in zip(bars2, r_vals):
                axes[1].text(b_bar.get_x() + b_bar.get_width() / 2.0, v + 0.4, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5)
        else:
            axes[1].axis("off")

        p2 = out / "kd_v5_ablation_and_robustness.png"
        fig.tight_layout()
        fig.savefig(p2)
        plt.close(fig)
        saved.append(str(p2.resolve()))

    # 3. OOD Anomaly Detection & Calibration
    ood_bars = summary_data.get("ood_methods", [])
    cal = summary_data.get("calibration", {})
    if ood_bars or cal:
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=220)
        if ood_bars:
            m_labels = [str(x["method"]).upper() for x in ood_bars]
            aps = [float(x["ap"]) * 100.0 for x in ood_bars]
            fprs = [float(x["fpr95"]) * 100.0 for x in ood_bars]
            idx = np.arange(len(m_labels))
            w_bar = 0.36
            axes[0].bar(idx - w_bar / 2, aps, width=w_bar, color=pal["primary"], label="AP (higher better)")
            axes[0].bar(idx + w_bar / 2, fprs, width=w_bar, color=pal["series"][3], label="FPR@95 (lower better)")
            axes[0].set_xticks(idx)
            axes[0].set_xticklabels(m_labels)
            axes[0].set_ylabel("Score (%)")
            axes[0].set_title("Training-Free OOD Detection (RoadAnomaly / Obstacle)")
            axes[0].legend(frameon=True, facecolor=pal["surface"], edgecolor=pal["border"])
        else:
            axes[0].axis("off")

        if cal:
            c_labels = ["ECE Before TS", "ECE After TS"]
            c_vals = [float(cal.get("ece_before", 0.0)) * 100.0, float(cal.get("ece_after", 0.0)) * 100.0]
            bars_c = axes[1].bar(c_labels, c_vals, color=[pal["series"][2], pal["primary"]], width=0.46)
            axes[1].set_ylabel("Expected Calibration Error (%)")
            axes[1].set_title(f"Post-Hoc Temperature Scaling (T={cal.get('temperature', 1.0):.2f})")
            for b_bar, v in zip(bars_c, c_vals):
                axes[1].text(b_bar.get_x() + b_bar.get_width() / 2.0, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
        else:
            axes[1].axis("off")

        p3 = out / "kd_v5_ood_and_calibration.png"
        fig.tight_layout()
        fig.savefig(p3)
        plt.close(fig)
        saved.append(str(p3.resolve()))

    return saved
