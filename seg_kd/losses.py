"""Dense semantic segmentation KD losses in strict FP32 (BF16 AMP-safe).

Supported distillation objectives:
- ``baseline``: Supervised CE (+ optional Dice) only.
- ``pixel_kl``: Masked pixel-wise logit KL divergence * T^2.
- ``cwd``: Channel-wise Knowledge Distillation (Shu et al., ICCV 2021) over spatial maps.
- ``cwd_feat``: Logit CWD + Multi-scale projected feature CWD alignment.
- ``cwd_safety``: Safety-critical class-weighted Logit CWD + Feature CWD.
- ``pm_cwd``: Presence-Masked Channel-wise KD (zeroes absent rare-class noise).
- ``pm_cwd_ls``: Presence-Masked + Logit-Standardized CWD (CVPR 2024 scale-invariant).
- ``pm_cwd_mgd``: Logit-Standardized PM-CWD + Masked Generative Distillation (s8/s16/s32).
- ``full_kd``: OHEM-CE + Dice + Lovasz-Softmax + Boundary BCE/Dice + Logit-Std PM-CWD (+ optional MGD).
"""

from __future__ import annotations

from typing import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .taxonomy import IGNORE_INDEX, NUM_CLASSES, safety_channel_weights

VALID_KD_METHODS: tuple[str, ...] = (
    "baseline",
    "pixel_kl",
    "cwd",
    "cwd_feat",
    "cwd_safety",
    "pm_cwd",
    "pm_cwd_ls",
    "pm_cwd_mgd",
    "full_kd",
)


def mask_probs_to_log_logits(
    semantic_scores: torch.Tensor,
    *,
    eps: float = 1e-6,
    temperature_scale: float = 1.0,
) -> torch.Tensor:
    """Convert mask-classification semantic sums (EoMT / OneFormer) into calibrated log-logits.

    Query-based mask transformers project ``einsum(softmax(class)[...,:-1], sigmoid(mask))``,
    yielding unnormalized non-negative scores in ``[0, ~1.5]`` rather than raw logits.
    Normalizing per pixel and taking ``log(p + eps)`` restores true logit space before KD.
    """
    scores = semantic_scores.float().clamp(min=0.0)
    denom = scores.sum(dim=1, keepdim=True).clamp(min=eps)
    probs = (scores / denom).clamp(min=eps)
    probs = probs / probs.sum(dim=1, keepdim=True)
    log_logits = torch.log(probs)
    if temperature_scale != 1.0:
        log_logits = log_logits * float(temperature_scale)
    return log_logits


def logit_standardize_spatial(
    x: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Z-score standardize logits per sample and channel across valid spatial positions.

    Implements scale-invariant Logit Standardization (Sun et al., CVPR 2024) for dense
    spatial channel-wise distillation so heterogeneous ViT teachers and compact CNN
    students align relational structure without magnitude conflict.
    """
    t = x.float()
    b, c, h, w = t.shape
    flat = t.reshape(b, c, h * w)
    if valid_mask is not None:
        m = valid_mask.bool()
        if m.shape[-2:] != (h, w):
            m = F.adaptive_max_pool2d(m.float().unsqueeze(1), output_size=(h, w)).squeeze(1) > 0.5
        m_flat = m.reshape(b, 1, h * w).float()
        denom = m_flat.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mean = (flat * m_flat).sum(dim=-1, keepdim=True) / denom
        var = (((flat - mean) ** 2) * m_flat).sum(dim=-1, keepdim=True) / denom
        std = torch.sqrt(var.clamp(min=0.0) + eps)
        normed = (flat - mean) / std
        normed = normed * m_flat
        return normed.reshape(b, c, h, w)
    mean = flat.mean(dim=-1, keepdim=True)
    std = flat.std(dim=-1, keepdim=True, unbiased=False).clamp(min=eps)
    return ((flat - mean) / std).reshape(b, c, h, w)


def compute_class_presence_mask(
    targets: torch.Tensor,
    num_classes: int = NUM_CLASSES,
    *,
    teacher_logits: torch.Tensor | None = None,
    min_pixels: int = 1,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Compute per-image [B, C] boolean presence mask from GT targets (and optional teacher argmax).

    Eliminates absent rare-class spatial noise in Channel-wise KD (e.g., images with zero
    truck/bus/train pixels no longer receive spurious uniform-distribution gradients).
    """
    b = int(targets.shape[0])
    device = targets.device
    valid = (targets != ignore_index) & (targets >= 0) & (targets < num_classes)
    presence = torch.zeros((b, num_classes), dtype=torch.bool, device=device)

    for i in range(b):
        v = valid[i]
        if bool(v.any()):
            counts = torch.bincount(targets[i][v].long(), minlength=num_classes)
            presence[i] = counts >= int(min_pixels)

    if teacher_logits is not None:
        t_preds = teacher_logits.detach().argmax(dim=1)
        if t_preds.shape[-2:] != targets.shape[-2:]:
            valid_t = F.interpolate(valid.float().unsqueeze(1), size=t_preds.shape[-2:], mode="nearest").squeeze(1) > 0.5
        else:
            valid_t = valid
        for i in range(b):
            vt = valid_t[i]
            if bool(vt.any()):
                t_counts = torch.bincount(t_preds[i][vt].long().clamp(0, num_classes - 1), minlength=num_classes)
                presence[i] = presence[i] | (t_counts >= max(4, int(min_pixels)))
    return presence


def supervised_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    logits_f32 = logits.float()
    weight = class_weights.float().to(logits_f32.device) if class_weights is not None else None
    valid = targets != ignore_index
    if not bool(valid.any()):
        return logits_f32.sum() * 0.0
    return F.cross_entropy(logits_f32, targets.long(), weight=weight, ignore_index=ignore_index)


def ohem_cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
    thresh: float = 0.7,
    min_kept_ratio: float = 0.1,
) -> torch.Tensor:
    """Online Hard Example Mining (OHEM) cross-entropy over valid pixels in strict FP32."""
    logits_f32 = logits.float()
    valid = targets != ignore_index
    if not bool(valid.any()):
        return logits_f32.sum() * 0.0
    per_pixel = F.cross_entropy(logits_f32, targets.long(), ignore_index=ignore_index, reduction="none")
    valid_losses = per_pixel[valid]
    num_valid = int(valid_losses.numel())
    min_kept = max(1, int(round(num_valid * float(min_kept_ratio))))
    loss_thresh = -float(torch.log(torch.tensor(max(min(float(thresh), 0.9999), 1e-4))).item())
    hard_mask = valid_losses >= loss_thresh
    if int(hard_mask.sum().item()) >= min_kept:
        return valid_losses[hard_mask].mean()
    topk_vals, _ = torch.topk(valid_losses, k=min(min_kept, num_valid), largest=True, sorted=False)
    return topk_vals.mean()


def multiclass_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Soft multiclass Dice loss computed over valid pixels present in the batch."""
    logits_f32 = logits.float()
    num_classes = logits_f32.shape[1]
    valid = targets != ignore_index
    if not bool(valid.any()):
        return logits_f32.sum() * 0.0

    probs = F.softmax(logits_f32, dim=1)
    safe_targets = targets.long().clamp(0, num_classes - 1)
    one_hot = F.one_hot(safe_targets, num_classes=num_classes).permute(0, 3, 1, 2).float()

    mask = valid.unsqueeze(1).float()
    probs = probs * mask
    one_hot = one_hot * mask

    dims = (0, 2, 3)
    intersection = (probs * one_hot).sum(dim=dims)
    denom = probs.sum(dim=dims) + one_hot.sum(dim=dims)
    present = one_hot.sum(dim=dims) > 0
    if not bool(present.any()):
        return logits_f32.sum() * 0.0
    dice = (2.0 * intersection[present] + smooth) / (denom[present] + smooth)
    return 1.0 - dice.mean()


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1.0 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union.clamp(min=1e-6)
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_softmax_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
    only_present: bool = True,
    max_spatial_size: tuple[int, int] | None = (128, 256),
) -> torch.Tensor:
    """Lovasz-Softmax direct IoU surrogate loss (Berman et al., CVPR 2018) in strict FP32.

    Computes the Lovasz sort at native s4 spatial resolution (at most 128x256) so 512x1024
    upsampled maps avoid sorting 16x duplicated bilinear pixels (~18x faster, ~16x less VRAM).
    """
    logits_f32 = logits.float()
    if max_spatial_size is not None and (
        logits_f32.shape[-2] > max_spatial_size[0] or logits_f32.shape[-1] > max_spatial_size[1]
    ):
        logits_f32 = F.interpolate(logits_f32, size=max_spatial_size, mode="bilinear", align_corners=False)
        targets = F.interpolate(targets.float().unsqueeze(1), size=max_spatial_size, mode="nearest").squeeze(1).long()
    valid = targets != ignore_index
    if not bool(valid.any()):
        return logits_f32.sum() * 0.0
    num_classes = logits_f32.shape[1]
    probs = F.softmax(logits_f32, dim=1)
    probs_flat = probs.permute(0, 2, 3, 1)[valid]  # [N_valid, C]
    labels_flat = targets[valid].long()

    losses = []
    for c in range(num_classes):
        fg = (labels_flat == c).float()
        if only_present and float(fg.sum().item()) == 0.0:
            continue
        errors = (fg - probs_flat[:, c]).abs()
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        fg_sorted = fg[perm]
        losses.append(torch.dot(errors_sorted, _lovasz_grad(fg_sorted)))
    if not losses:
        return logits_f32.sum() * 0.0
    return torch.stack(losses).mean()


def extract_semantic_boundary(
    targets: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
    kernel_size: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract morphological class-transition binary boundary map and valid mask."""
    valid = (targets != ignore_index).float().unsqueeze(1)
    pad = kernel_size // 2
    t_safe = targets.masked_fill(targets == ignore_index, 0).float().unsqueeze(1)
    dilated = F.max_pool2d(t_safe, kernel_size=kernel_size, stride=1, padding=pad)
    eroded = -F.max_pool2d(-t_safe, kernel_size=kernel_size, stride=1, padding=pad)
    valid_min = -F.max_pool2d(-valid, kernel_size=kernel_size, stride=1, padding=pad)
    boundary = ((dilated != eroded).float() * valid_min).squeeze(1)
    return boundary, valid_min.squeeze(1)


def boundary_bce_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Boundary-aware probability gradient loss encouraging crisp object contours."""
    logits_f32 = logits.float()
    gt_boundary, valid_b = extract_semantic_boundary(targets, ignore_index=ignore_index)
    if float(valid_b.sum().item()) <= 0.0 or float(gt_boundary.sum().item()) <= 0.0:
        return logits_f32.sum() * 0.0

    probs = F.softmax(logits_f32, dim=1)
    # Approximate predicted class transition magnitude via local probability L1 variation.
    prob_dil = F.max_pool2d(probs, kernel_size=3, stride=1, padding=1)
    prob_ero = -F.max_pool2d(-probs, kernel_size=3, stride=1, padding=1)
    pred_edge = (0.5 * (prob_dil - prob_ero).sum(dim=1)).clamp(1e-5, 1.0 - 1e-5)

    vb = valid_b > 0.5
    pe = pred_edge[vb]
    gt = gt_boundary[vb]
    bce = F.binary_cross_entropy(pe, gt)
    inter = (pe * gt).sum()
    dice = 1.0 - (2.0 * inter + smooth) / (pe.sum() + gt.sum() + smooth)
    return 0.5 * bce + 0.5 * dice


def pixel_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    temperature: float = 4.0,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Masked pixel-wise Teacher -> Student KL divergence scaled by T^2."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    s = student_logits.float()
    t = teacher_logits.detach().float()
    if s.shape[-2:] != t.shape[-2:]:
        s = F.interpolate(s, size=t.shape[-2:], mode="bilinear", align_corners=False)

    t_log_p = F.log_softmax(t / temperature, dim=1)
    s_log_p = F.log_softmax(s / temperature, dim=1)
    kl_map = (t_log_p.exp() * (t_log_p - s_log_p)).sum(dim=1)  # [B, H, W]

    if valid_mask is not None:
        mask = valid_mask.float()
        if mask.shape[-2:] != kl_map.shape[-2:]:
            mask = F.interpolate(mask.unsqueeze(1), size=kl_map.shape[-2:], mode="nearest").squeeze(1)
        denom = mask.sum()
        if float(denom.item()) <= 0.0:
            return s.sum() * 0.0
        kl = (kl_map * mask).sum() / denom
    else:
        kl = kl_map.mean()
    return kl * (temperature**2)


def channel_wise_kd_loss(
    student_map: torch.Tensor,
    teacher_map: torch.Tensor,
    *,
    temperature: float = 4.0,
    valid_mask: torch.Tensor | None = None,
    channel_weights: torch.Tensor | None = None,
    presence_mask: torch.Tensor | None = None,
    logit_standardize: bool = False,
    adaptive_error_mask: bool = False,
    adaptive_gamma: float = 0.75,
) -> torch.Tensor:
    """Channel-wise Knowledge Distillation (Shu et al., ICCV 2021) over spatial locations.

    Upgrades over vanilla CWD:
    - ``presence_mask`` (``[B, C]`` bool): masks out absent classes per image so rare-class
      channels (``truck/bus/train``) do not suffer uniform-noise amplification.
    - ``logit_standardize`` (bool): applies CVPR 2024 spatial Z-score Logit Standardization
      prior to softmax so heterogeneous ViT/MaskFormer teachers match CNN scale cleanly.
    - ``adaptive_error_mask`` (bool): ACAM-style spatial difficulty upweighting focusing CWD
      capacity on spatial regions where student vs teacher class probabilities disagree most.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    s = student_map.float()
    t = teacher_map.detach().float()
    if s.shape[-2:] != t.shape[-2:]:
        s = F.interpolate(s, size=t.shape[-2:], mode="bilinear", align_corners=False)

    b, c, h, w = t.shape
    spatial_weight_flat: torch.Tensor | None = None
    if adaptive_error_mask:
        with torch.no_grad():
            t_cls_p = F.softmax(t / temperature, dim=1)
            s_cls_p = F.softmax(s.detach() / temperature, dim=1)
            err = 0.5 * (t_cls_p - s_cls_p).abs().sum(dim=1)  # [B, H, W] in [0, 1]
            err_mean = err.mean(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            w_sp = 1.0 + float(adaptive_gamma) * (err / err_mean).clamp(max=3.0)
            w_sp = w_sp / w_sp.mean(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            spatial_weight_flat = w_sp.reshape(b, 1, h * w)

    if logit_standardize:
        s = logit_standardize_spatial(s, valid_mask=valid_mask)
        t = logit_standardize_spatial(t, valid_mask=valid_mask)

    s_flat = s.reshape(b, c, h * w) / temperature
    t_flat = t.reshape(b, c, h * w) / temperature

    sample_keep = torch.ones((b,), dtype=torch.bool, device=t.device)
    if valid_mask is not None:
        mask = valid_mask.bool()
        if mask.shape[-2:] != (h, w):
            mask = F.adaptive_max_pool2d(mask.float().unsqueeze(1), output_size=(h, w)).squeeze(1) > 0.5
        mask_flat = mask.reshape(b, 1, h * w)
        sample_valid = mask_flat.any(dim=-1)  # [B, 1]
        sample_keep = sample_valid.squeeze(-1)
        if not bool(sample_keep.any()):
            return s.sum() * 0.0
        neg_inf = torch.finfo(torch.float32).min / 2.0
        safe_mask = mask_flat.clone()
        empty_batch = ~sample_keep
        if bool(empty_batch.any()):
            safe_mask[empty_batch, :, 0] = True
        s_masked = s_flat.masked_fill(~safe_mask, neg_inf)
        t_masked = t_flat.masked_fill(~safe_mask, neg_inf)
        t_log_p = F.log_softmax(t_masked, dim=-1)
        s_log_p = F.log_softmax(s_masked, dim=-1)
        t_p = t_log_p.exp().masked_fill(~safe_mask, 0.0)
        diff = (t_log_p - s_log_p).masked_fill(~safe_mask, 0.0)
        if spatial_weight_flat is not None:
            kl_bc = (t_p * diff * spatial_weight_flat).sum(dim=-1)  # [B, C]
        else:
            kl_bc = (t_p * diff).sum(dim=-1)  # [B, C]
    else:
        t_log_p = F.log_softmax(t_flat, dim=-1)
        s_log_p = F.log_softmax(s_flat, dim=-1)
        term = t_log_p.exp() * (t_log_p - s_log_p)
        if spatial_weight_flat is not None:
            term = term * spatial_weight_flat
        kl_bc = term.sum(dim=-1)  # [B, C]

    kl_bc = kl_bc[sample_keep]
    weights = torch.ones_like(kl_bc)
    if channel_weights is not None:
        w_c = channel_weights.float().to(kl_bc.device)
        if w_c.numel() != c:
            raise ValueError(f"channel_weights length {w_c.numel()} != channels {c}")
        weights = weights * w_c.unsqueeze(0)
    if presence_mask is not None:
        pm = presence_mask.to(device=kl_bc.device, dtype=torch.float32)[sample_keep]
        if pm.shape != kl_bc.shape:
            raise ValueError(f"presence_mask shape {tuple(pm.shape)} != expected {tuple(kl_bc.shape)}")
        weights = weights * pm

    row_sums = weights.sum(dim=-1)
    valid_rows = row_sums > 0.0
    if not bool(valid_rows.any()):
        return s.sum() * 0.0
    norm_w = weights[valid_rows] / row_sums[valid_rows].unsqueeze(-1)
    kl = (kl_bc[valid_rows] * norm_w).sum(dim=-1).mean()
    return kl * (temperature**2)


def feature_cosine_loss(
    student_map: torch.Tensor,
    teacher_map: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Masked spatial cosine distance (1 - cos) between projected student and teacher features."""
    s = student_map.float()
    t = teacher_map.detach().float()
    if s.shape[-2:] != t.shape[-2:]:
        s = F.interpolate(s, size=t.shape[-2:], mode="bilinear", align_corners=False)
    cos = F.cosine_similarity(s, t, dim=1, eps=1e-6)
    loss_map = 1.0 - cos
    if valid_mask is not None:
        mask = valid_mask.bool()
        if mask.shape[-2:] != loss_map.shape[-2:]:
            mask = F.adaptive_max_pool2d(mask.float().unsqueeze(1), output_size=loss_map.shape[-2:]).squeeze(1) > 0.5
        denom = mask.float().sum()
        if float(denom.item()) <= 0.0:
            return s.sum() * 0.0
        return (loss_map * mask.float()).sum() / denom
    return loss_map.mean()


class MGDFeatureGenerator(nn.Module):
    """Training-only Masked Generative Distillation block (Yang et al., ECCV 2022).

    Randomly masks spatial locations of projected student features and trains a lightweight
    2-conv generator to reconstruct the teacher's full feature map, forcing contextual
    reasoning rather than brittle pixel-level copying. Discarded after training.
    """

    def __init__(self, student_channels: int, teacher_channels: int, *, mask_ratio: float = 0.65) -> None:
        super().__init__()
        self.mask_ratio = float(mask_ratio)
        self.align = nn.Conv2d(student_channels, teacher_channels, kernel_size=1, bias=False)
        self.gen = nn.Sequential(
            nn.Conv2d(teacher_channels, teacher_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(teacher_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(teacher_channels, teacher_channels, kernel_size=3, padding=1, bias=True),
        )

    def forward(self, student_feat: torch.Tensor) -> torch.Tensor:
        aligned = self.align(student_feat)
        if self.training and self.mask_ratio > 0.0:
            b, _, h, w = aligned.shape
            keep = (torch.rand((b, 1, h, w), device=aligned.device, dtype=aligned.dtype) >= self.mask_ratio).to(aligned.dtype)
            aligned = aligned * keep
        return self.gen(aligned)


class MGDProjectorBank(nn.Module):
    """Multi-stage MGD generator bank over (s8, s16, s32); discarded at deployment."""

    def __init__(
        self,
        student_channels: Mapping[str, int],
        teacher_channels: Mapping[str, int],
        *,
        stages: Sequence[str] = ("s8", "s16", "s32"),
        mask_ratio: float = 0.65,
    ) -> None:
        super().__init__()
        self.stages = tuple(stages)
        self.generators = nn.ModuleDict()
        for stage in self.stages:
            if stage not in student_channels or stage not in teacher_channels:
                raise ValueError(f"Missing stage {stage!r} in student/teacher channels")
            self.generators[stage] = MGDFeatureGenerator(
                int(student_channels[stage]), int(teacher_channels[stage]), mask_ratio=mask_ratio
            )

    def forward(self, student_features: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {stage: self.generators[stage](student_features[stage]) for stage in self.stages}


def mgd_reconstruction_loss(
    reconstructed_student: torch.Tensor,
    teacher_map: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalized L2 reconstruction loss between MGD-generated student and teacher features."""
    s = reconstructed_student.float()
    t = teacher_map.detach().float()
    if s.shape[-2:] != t.shape[-2:]:
        s = F.interpolate(s, size=t.shape[-2:], mode="bilinear", align_corners=False)
    s_n = F.normalize(s, p=2, dim=1, eps=1e-6)
    t_n = F.normalize(t, p=2, dim=1, eps=1e-6)
    mse_map = (s_n - t_n).pow(2).sum(dim=1)
    if valid_mask is not None:
        mask = valid_mask.bool()
        if mask.shape[-2:] != mse_map.shape[-2:]:
            mask = F.adaptive_max_pool2d(mask.float().unsqueeze(1), output_size=mse_map.shape[-2:]).squeeze(1) > 0.5
        denom = mask.float().sum()
        if float(denom.item()) <= 0.0:
            return s.sum() * 0.0
        return (mse_map * mask.float()).sum() / denom
    return mse_map.mean()


class SegmentationDistillationLoss(nn.Module):
    """Unified, strictly FP32 loss module supporting baseline and distillation ablations."""

    def __init__(
        self,
        method: str = "cwd",
        *,
        temperature: float = 4.0,
        lambda_dice: float = 0.25,
        lambda_lovasz: float = 0.0,
        lambda_boundary: float = 0.0,
        lambda_logit_kd: float = 3.0,
        lambda_feat_kd: float = 1.5,
        lambda_aux: float = 0.4,
        feature_stages: Sequence[str] = ("s8", "s16", "s32"),
        safety_boost: float = 2.0,
        use_ohem: bool = False,
        ohem_thresh: float = 0.7,
        ohem_min_kept_ratio: float = 0.1,
        presence_mask_cwd: bool | None = None,
        logit_standardize: bool | None = None,
        adaptive_error_mask: bool | None = None,
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        super().__init__()
        if method not in VALID_KD_METHODS:
            raise ValueError(f"Unknown KD method {method!r}. Expected one of {VALID_KD_METHODS}")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.method = method
        self.temperature = float(temperature)
        self.lambda_dice = float(lambda_dice)
        self.lambda_lovasz = float(lambda_lovasz if lambda_lovasz > 0 else (0.30 if method == "full_kd" else 0.0))
        self.lambda_boundary = float(lambda_boundary if lambda_boundary > 0 else (0.20 if method == "full_kd" else 0.0))
        self.lambda_logit_kd = float(lambda_logit_kd)
        self.lambda_feat_kd = float(lambda_feat_kd)
        self.lambda_aux = float(lambda_aux)
        self.feature_stages = tuple(feature_stages)
        self.safety_boost = float(safety_boost)
        self.use_ohem = bool(use_ohem or method == "full_kd")
        self.ohem_thresh = float(ohem_thresh)
        self.ohem_min_kept_ratio = float(ohem_min_kept_ratio)
        self.presence_mask_cwd = (
            bool(presence_mask_cwd)
            if presence_mask_cwd is not None
            else (method in {"pm_cwd", "pm_cwd_ls", "pm_cwd_mgd", "full_kd"})
        )
        self.logit_standardize = (
            bool(logit_standardize)
            if logit_standardize is not None
            else (method in {"pm_cwd_ls", "pm_cwd_mgd", "full_kd"})
        )
        self.adaptive_error_mask = (
            bool(adaptive_error_mask)
            if adaptive_error_mask is not None
            else (method == "full_kd")
        )
        self.ignore_index = int(ignore_index)

    def forward(
        self,
        student_logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        teacher_logits: torch.Tensor | None = None,
        student_logits_s4: torch.Tensor | None = None,
        teacher_logits_s4: torch.Tensor | None = None,
        projected_student_features: Mapping[str, torch.Tensor] | None = None,
        teacher_features: Mapping[str, torch.Tensor] | None = None,
        aux_logits: Sequence[torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        device = student_logits.device
        zero = student_logits.float().sum() * 0.0
        valid_mask = targets != self.ignore_index

        ch_weights = (
            safety_channel_weights(self.safety_boost, device=device)
            if self.method == "cwd_safety"
            else None
        )
        if self.use_ohem:
            hard_loss = ohem_cross_entropy_loss(
                student_logits,
                targets,
                ignore_index=self.ignore_index,
                thresh=self.ohem_thresh,
                min_kept_ratio=self.ohem_min_kept_ratio,
            )
        else:
            hard_loss = supervised_ce_loss(
                student_logits,
                targets,
                ignore_index=self.ignore_index,
                class_weights=None,
            )
        dice_loss = (
            multiclass_dice_loss(student_logits, targets, ignore_index=self.ignore_index)
            if self.lambda_dice > 0
            else zero
        )
        lovasz_loss = (
            lovasz_softmax_loss(student_logits, targets, ignore_index=self.ignore_index)
            if self.lambda_lovasz > 0
            else zero
        )
        boundary_loss = (
            boundary_bce_dice_loss(student_logits, targets, ignore_index=self.ignore_index)
            if self.lambda_boundary > 0
            else zero
        )

        aux_loss = zero
        if aux_logits:
            aux_terms = []
            for a_logits in aux_logits:
                if a_logits.shape[-2:] != targets.shape[-2:]:
                    a_up = F.interpolate(a_logits.float(), size=targets.shape[-2:], mode="bilinear", align_corners=False)
                else:
                    a_up = a_logits.float()
                aux_terms.append(supervised_ce_loss(a_up, targets, ignore_index=self.ignore_index))
            aux_loss = torch.stack(aux_terms).mean()

        logit_kd = zero
        feat_kd = zero

        if self.method != "baseline":
            # Prefer native s4 maps when both are provided (16x cheaper & ~2.5 GiB less VRAM).
            s_kd_map = student_logits_s4 if (student_logits_s4 is not None and teacher_logits_s4 is not None) else student_logits
            t_kd_map = teacher_logits_s4 if (student_logits_s4 is not None and teacher_logits_s4 is not None) else teacher_logits
            if t_kd_map is None:
                raise ValueError(f"Method {self.method!r} requires teacher_logits (or teacher_logits_s4)")

            if self.method == "pixel_kl":
                logit_kd = pixel_kl_loss(
                    s_kd_map,
                    t_kd_map,
                    temperature=self.temperature,
                    valid_mask=valid_mask,
                )
            else:
                pmask = (
                    compute_class_presence_mask(
                        targets,
                        num_classes=int(s_kd_map.shape[1]),
                        teacher_logits=t_kd_map,
                        ignore_index=self.ignore_index,
                    )
                    if self.presence_mask_cwd
                    else None
                )
                logit_kd = channel_wise_kd_loss(
                    s_kd_map,
                    t_kd_map,
                    temperature=self.temperature,
                    valid_mask=valid_mask,
                    channel_weights=ch_weights,
                    presence_mask=pmask,
                    logit_standardize=self.logit_standardize,
                    adaptive_error_mask=self.adaptive_error_mask,
                )

        if self.method in {"cwd_feat", "cwd_safety"}:
            if projected_student_features is None or teacher_features is None:
                raise ValueError(f"Method {self.method!r} requires projected_student_features and teacher_features")
            stage_losses = []
            for stage in self.feature_stages:
                if stage not in projected_student_features or stage not in teacher_features:
                    raise ValueError(f"Missing feature stage {stage!r} for feature distillation")
                cwd_f = channel_wise_kd_loss(
                    projected_student_features[stage],
                    teacher_features[stage],
                    temperature=self.temperature,
                    valid_mask=valid_mask,
                )
                cos_f = feature_cosine_loss(
                    projected_student_features[stage],
                    teacher_features[stage],
                    valid_mask=valid_mask,
                )
                stage_losses.append(0.5 * cwd_f + 0.5 * cos_f)
            feat_kd = torch.stack(stage_losses).mean()
        elif self.method in {"pm_cwd_mgd", "full_kd"} and projected_student_features is not None and teacher_features is not None:
            stage_losses = []
            for stage in self.feature_stages:
                if stage in projected_student_features and stage in teacher_features:
                    stage_losses.append(
                        mgd_reconstruction_loss(
                            projected_student_features[stage],
                            teacher_features[stage],
                            valid_mask=valid_mask,
                        )
                    )
            if stage_losses:
                feat_kd = torch.stack(stage_losses).mean()

        total = (
            hard_loss
            + self.lambda_dice * dice_loss
            + self.lambda_lovasz * lovasz_loss
            + self.lambda_boundary * boundary_loss
            + (self.lambda_aux * aux_loss if aux_logits else zero)
            + (self.lambda_logit_kd * logit_kd if self.method != "baseline" else zero)
            + (self.lambda_feat_kd * feat_kd if feat_kd is not zero else zero)
        )
        return {
            "loss": total,
            "hard_loss": hard_loss.detach(),
            "dice_loss": dice_loss.detach(),
            "lovasz_loss": lovasz_loss.detach(),
            "boundary_loss": boundary_loss.detach(),
            "aux_loss": aux_loss.detach(),
            "logit_kd_loss": logit_kd.detach(),
            "feature_kd_loss": feat_kd.detach(),
        }
