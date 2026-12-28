"""Offline s4 teacher log-logit cache (EoMT-L + OneFormer-Swin-L) and online blending.

Runs each large teacher sequentially and releases GPU/host memory between passes so
caching fits within 16 GB host RAM and a single 24 GB GPU. Mask-transformer outputs
are converted into probability-weighted log-logits at stride 4 and blended with the
online SegFormer-B5 teacher during training.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .data import canonical_sha256, records_for_split, safe_dataset_path
from .losses import mask_probs_to_log_logits
from .taxonomy import NUM_CLASSES

ENSEMBLE_TEACHER_SPECS: dict[str, dict[str, Any]] = {
    "eomt_large": {
        "hf_id": "tue-mps/cityscapes_semantic_eomt_large_1024",
        "license": "MIT (code/weights); Cityscapes fine-tuning terms apply",
        "family": "eomt",
        "default_weight": 0.55,
    },
    "oneformer_swin_large": {
        "hf_id": "shi-labs/oneformer_cityscapes_swin_large",
        "license": "MIT (code/weights); Cityscapes fine-tuning terms apply",
        "family": "oneformer",
        "default_weight": 0.45,
    },
}


def compute_dynamic_online_gamma(
    crop_scales: torch.Tensor,
    is_mixed: torch.Tensor | None = None,
    *,
    gamma_min: float = 0.15,
    gamma_max: float = 0.45,
) -> torch.Tensor:
    """Compute per-sample blending weight gamma_online in [gamma_min, gamma_max].

    Increases online SegFormer-B5 logit weight when aggressive scale jitter or
    ClassMix/Copy-Paste alters local scene context relative to the full-frame offline cache.
    """
    scales = crop_scales.float()
    zoom_drift = (scales - 1.0).abs().clamp(0.0, 1.0)
    gamma = gamma_min + (gamma_max - gamma_min) * 0.65 * zoom_drift
    if is_mixed is not None:
        gamma = torch.where(is_mixed.bool(), torch.maximum(gamma, torch.full_like(gamma, gamma_max)), gamma)
    return gamma.clamp(gamma_min, gamma_max).view(-1, 1, 1, 1)


def blend_offline_and_online_s4_logits(
    offline_s4: torch.Tensor,
    online_s4: torch.Tensor,
    *,
    crop_scales: torch.Tensor,
    is_mixed: torch.Tensor | None = None,
    gamma_min: float = 0.15,
    gamma_max: float = 0.45,
) -> torch.Tensor:
    """Blend offline ensemble s4 log-logits with online SegFormer-B5 s4 logits in probability space.

    Blending in probability space (followed by ``log(p + eps)``) removes cross-architecture logit
    scale mismatch while preserving exact cross-channel ``argmax`` for Presence-Masked CWD and
    calibrated class probabilities for ACAM spatial error weighting. Spatial Z-score standardization
    is applied later inside ``channel_wise_kd_loss``.
    """
    off_p = F.softmax(offline_s4.float(), dim=1)
    on = online_s4.float()
    if on.shape[-2:] != off_p.shape[-2:]:
        on = F.interpolate(on, size=off_p.shape[-2:], mode="bilinear", align_corners=False)
    on_p = F.softmax(on, dim=1)
    gamma = compute_dynamic_online_gamma(
        crop_scales.to(device=off_p.device),
        is_mixed.to(device=off_p.device) if is_mixed is not None else None,
        gamma_min=gamma_min,
        gamma_max=gamma_max,
    )
    blended_p = ((1.0 - gamma) * off_p + gamma * on_p).clamp(min=1e-6)
    blended_p = blended_p / blended_p.sum(dim=1, keepdim=True)
    return torch.log(blended_p)


def _extract_maskformer_semantic_scores(
    class_queries_logits: torch.Tensor,
    masks_queries_logits: torch.Tensor,
    *,
    num_classes: int = NUM_CLASSES,
) -> torch.Tensor:
    """Project mask-classification query outputs into non-negative per-class semantic scores [B, C, H, W]."""
    class_probs = F.softmax(class_queries_logits.float(), dim=-1)
    if class_probs.shape[-1] == num_classes + 1:
        class_probs = class_probs[..., :-1]
    elif class_probs.shape[-1] > num_classes:
        class_probs = class_probs[..., :num_classes]
    mask_probs = masks_queries_logits.float().sigmoid()
    return torch.einsum("bqc,bqhw->bchw", class_probs, mask_probs)


def _infer_single_teacher_s4(
    family: str,
    hf_id: str,
    records: Sequence[Mapping[str, Any]],
    dataset_root: Path,
    *,
    cache_size_s4: tuple[int, int] = (128, 256),
    device: torch.device,
    use_flip_tta: bool = True,
    tta_scales: Sequence[float] = (1.0,),
    save_dir: Path | None = None,
) -> dict[str, torch.Tensor]:
    """Run one heavy HF universal segmentation teacher and stream FP16 s4 log-logits directly to disk."""
    from transformers import AutoImageProcessor

    if family == "eomt":
        from transformers import EomtForUniversalSegmentation

        processor = AutoImageProcessor.from_pretrained(hf_id)
        model = EomtForUniversalSegmentation.from_pretrained(hf_id, low_cpu_mem_usage=True)
    elif family == "oneformer":
        from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor

        processor = OneFormerProcessor.from_pretrained(hf_id)
        model = OneFormerForUniversalSegmentation.from_pretrained(hf_id, low_cpu_mem_usage=True)
    else:
        raise ValueError(f"Unsupported teacher family: {family!r}")

    model = model.to(device).eval()
    results: dict[str, torch.Tensor] = {}
    amp_ok = device.type == "cuda" and torch.cuda.is_bf16_supported()
    scales = tuple(float(s) for s in tta_scales) if tta_scales else (1.0,)
    total_n = len(records)
    t_start = time.perf_counter()

    def _forward_one(pil_img: Image.Image) -> torch.Tensor:
        if family == "oneformer":
            inputs = processor(images=pil_img, task_inputs=["semantic"], return_tensors="pt")
        else:
            inputs = processor(images=pil_img, return_tensors="pt")
        patch_offsets = inputs.pop("patch_offsets", None)
        model_inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        if patch_offsets is not None and family == "eomt":
            model_inputs["patch_offsets"] = patch_offsets
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
            outputs = model(**model_inputs)
        scores = _extract_maskformer_semantic_scores(
            outputs.class_queries_logits, outputs.masks_queries_logits, num_classes=NUM_CLASSES
        )
        out_offsets = getattr(outputs, "patch_offsets", None) or patch_offsets
        if family == "eomt" and out_offsets and scores.shape[0] > 1 and hasattr(processor, "merge_image_patches"):
            # Official EoMT patch stitching for 2:1 Cityscapes aspect ratio (do_split_image=True)
            proc_size = getattr(processor, "size", {"shortest_edge": 1024})
            patch_hw = int(proc_size.get("shortest_edge", 1024)) if isinstance(proc_size, dict) else 1024
            scores_up = F.interpolate(scores.float(), size=(patch_hw, patch_hw), mode="bilinear", align_corners=False)
            merged_list = processor.merge_image_patches(
                scores_up,
                out_offsets,
                target_sizes=[cache_size_s4],
                size=proc_size,
            )
            scores_s4 = merged_list[0].unsqueeze(0)
        else:
            if scores.shape[0] != 1:
                scores = scores[:1]
            scores_s4 = F.interpolate(scores, size=cache_size_s4, mode="bilinear", align_corners=False)
        return scores_s4

    try:
        for idx, rec in enumerate(records, start=1):
            img_path = safe_dataset_path(dataset_root, rec["image_path"])
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
            orig_w, orig_h = rgb.size
            acc: torch.Tensor | None = None
            n_views = 0
            for sc_factor in scales:
                if abs(sc_factor - 1.0) < 1e-3:
                    view_img = rgb
                else:
                    sw = max(64, int(round(orig_w * sc_factor / 32.0)) * 32)
                    sh = max(64, int(round(orig_h * sc_factor / 32.0)) * 32)
                    view_img = rgb.resize((sw, sh), Image.Resampling.BILINEAR)
                sc = _forward_one(view_img)
                acc = sc if acc is None else (acc + sc)
                n_views += 1
                if use_flip_tta:
                    sc_flip = _forward_one(view_img.transpose(Image.FLIP_LEFT_RIGHT))
                    acc = acc + torch.flip(sc_flip, dims=[-1])
                    n_views += 1
            assert acc is not None
            mean_scores = acc / float(max(1, n_views))
            log_logits = mask_probs_to_log_logits(mean_scores).squeeze(0).cpu().to(torch.float16)
            if save_dir is not None:
                key = rec["id"].replace(":", "__").replace("/", "_")
                tmp_f = save_dir / f"{key}.pt.tmp"
                torch.save(log_logits, tmp_f)
                tmp_f.replace(save_dir / f"{key}.pt")
            else:
                results[rec["id"]] = log_logits
            if idx == 1 or idx % 100 == 0 or idx == total_n:
                el = time.perf_counter() - t_start
                eta_m = (el / idx) * (total_n - idx) / 60.0
                print(
                    f"[Teacher {family}] {idx}/{total_n} ({100.0 * idx / max(total_n, 1):.1f}%) "
                    f"| elapsed={el / 60.0:.1f}m | eta={eta_m:.1f}m",
                    flush=True,
                )
    finally:
        del model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def build_offline_ensemble_s4_cache(
    manifest: Mapping[str, Any],
    dataset_root: str | Path,
    cache_dir: str | Path,
    *,
    teachers: Sequence[str] = ("eomt_large", "oneformer_swin_large"),
    splits: Sequence[str] = ("train", "validation"),
    cache_size_s4: tuple[int, int] = (128, 256),
    device_spec: str = "auto",
    use_flip_tta: bool = True,
    tta_scales: Sequence[float] = (0.75, 1.0, 1.25),
) -> dict[str, Any]:
    """Build FP16 s4 offline log-logit cache sequentially (safe inside 16 GB Colab Enterprise RAM).

    Each teacher writes intermediate temp shards to disk and frees RAM/VRAM completely
    before the next teacher loads, then blends per-teacher probabilities and stores
    calibrated log-probabilities ``log(p + eps)`` so cross-channel ``argmax`` and class
    probabilities remain exact. Spatial Z-score standardization runs inside CWD loss only.
    """
    out = Path(cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(dataset_root)
    device = torch.device(device_spec if device_spec != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))

    all_records: list[dict[str, Any]] = []
    for sp in splits:
        all_records.extend(records_for_split(manifest, sp))
    if not all_records:
        raise ValueError(f"No records found for splits={splits}")

    teacher_list = list(teachers)
    weights = [float(ENSEMBLE_TEACHER_SPECS[t]["default_weight"]) for t in teacher_list]
    w_sum = sum(weights)
    norm_weights = [w / w_sum for w in weights]

    per_teacher_dirs: list[Path] = []
    for t_name in teacher_list:
        spec = ENSEMBLE_TEACHER_SPECS[t_name]
        t_dir = out / f"_tmp_{t_name}"
        t_dir.mkdir(parents=True, exist_ok=True)
        per_teacher_dirs.append(t_dir)
        pending = []
        for rec in all_records:
            key = rec["id"].replace(":", "__").replace("/", "_")
            if not (t_dir / f"{key}.pt").is_file():
                pending.append(rec)
        if pending:
            _infer_single_teacher_s4(
                family=spec["family"],
                hf_id=spec["hf_id"],
                records=pending,
                dataset_root=root,
                cache_size_s4=cache_size_s4,
                device=device,
                use_flip_tta=use_flip_tta,
                tta_scales=tta_scales,
                save_dir=t_dir,
            )
            gc.collect()

    # Blend per-teacher s4 probabilities in probability space, store calibrated log-probabilities,
    # and clean up temporary shards. Spatial Z-score runs strictly inside channel_wise_kd_loss.
    written = 0
    for rec in all_records:
        key = rec["id"].replace(":", "__").replace("/", "_")
        final_path = out / f"{key}.pt"
        if not final_path.is_file():
            blended_prob = None
            for w_t, t_dir in zip(norm_weights, per_teacher_dirs):
                t_map = torch.load(t_dir / f"{key}.pt", map_location="cpu", weights_only=True).float()
                t_prob = torch.softmax(t_map, dim=0)
                blended_prob = t_prob * w_t if blended_prob is None else blended_prob + t_prob * w_t
            assert blended_prob is not None
            blended_prob = blended_prob.clamp(min=1e-6)
            blended_prob = blended_prob / blended_prob.sum(dim=0, keepdim=True)
            blended_log = torch.log(blended_prob)
            torch.save(blended_log.to(torch.float16), final_path)
        written += 1

    # Free temporary per-teacher shards to protect Colab Enterprise disk quota.
    for t_dir in per_teacher_dirs:
        for f in t_dir.glob("*.pt"):
            f.unlink(missing_ok=True)
        try:
            t_dir.rmdir()
        except OSError:
            pass

    meta = {
        "schema_version": 4,
        "manifest_sha256": manifest["manifest_sha256"],
        "teachers": {t: ENSEMBLE_TEACHER_SPECS[t] for t in teacher_list},
        "weights": dict(zip(teacher_list, [round(w, 4) for w in norm_weights])),
        "splits": list(splits),
        "cache_size_s4": list(cache_size_s4),
        "use_flip_tta": bool(use_flip_tta),
        "tta_scales": [float(s) for s in tta_scales],
        "record_count": written,
        "logit_space": "mask_prob_log_ensemble_prob_space",
    }
    meta["cache_meta_sha256"] = canonical_sha256(meta)
    (out / "cache-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def evaluate_offline_s4_cache(
    manifest: Mapping[str, Any],
    dataset_root: str | Path,
    cache_dir: str | Path,
    *,
    split: str = "validation",
    image_size: tuple[int, int] = (512, 1024),
) -> dict[str, Any]:
    """Evaluate cached FP16 s4 ensemble log-logits on validation/locked_eval for Gate B verification."""
    from .evaluation import SegmentationMeter
    from .taxonomy import map_mask_to_train_ids

    root = Path(dataset_root)
    c_dir = Path(cache_dir)
    records = records_for_split(manifest, split)
    h, w = int(image_size[0]), int(image_size[1])
    meter = SegmentationMeter()
    evaluated = 0
    for rec in records:
        key = rec["id"].replace(":", "__").replace("/", "_")
        c_path = c_dir / f"{key}.pt"
        if not c_path.is_file():
            continue
        t_s4 = torch.load(c_path, map_location="cpu", weights_only=True).float().unsqueeze(0)
        with Image.open(safe_dataset_path(root, rec["mask_path"])) as mk:
            m_arr = map_mask_to_train_ids(
                np.asarray(mk.resize((w, h), Image.Resampling.NEAREST)),
                rec.get("label_format", "train_id"),
            )
        mask_t = torch.from_numpy(m_arr.astype(np.int64)).unsqueeze(0)
        meter.update(t_s4, mask_t)
        evaluated += 1
    if evaluated == 0:
        raise FileNotFoundError(f"No cached s4 tensors found for split={split!r} in {c_dir}")
    res = meter.compute(split=split)
    res["cached_frames_evaluated"] = evaluated
    return res
