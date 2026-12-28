"""Pure PyTorch and NumPy domain generalization transforms and Cityscapes-C corruptions.

Implements deterministic augmentations and corruption benchmarks without external
image-corruption packages:
- Physical adverse-weather transforms (rain, depth-aware fog, night noise and glare,
  directional motion blur, road shadows).
- Fourier Domain Adaptation (FDA, Yang & Soatto, CVPR 2020) via ``torch.fft.rfft2``.
- MixStyle feature-level style mixing (Zhou et al., ICLR 2021; training-only).
- Cityscapes-C 15 corruptions x 5 severities split into 4 seen-similar and 11 unseen modes.
"""

from __future__ import annotations

import io
import math
import random
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F

from .taxonomy import IMAGENET_MEAN, IMAGENET_STD

CITYSCAPES_C_SEEN_SIMILAR: tuple[str, ...] = (
    "gaussian_noise",
    "shot_noise",
    "fog",
    "motion_blur",
)

CITYSCAPES_C_STRICTLY_UNSEEN: tuple[str, ...] = (
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "zoom_blur",
    "frost",
    "snow",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
)

CITYSCAPES_C_ALL: tuple[str, ...] = CITYSCAPES_C_SEEN_SIMILAR + CITYSCAPES_C_STRICTLY_UNSEEN


def _denorm_rgb(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = torch.tensor(IMAGENET_MEAN, device=images.device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device, dtype=torch.float32).view(1, 3, 1, 1)
    rgb = (images.float() * std + mean).clamp(0.0, 1.0)
    return rgb, mean, std


def apply_gpu_photometric_jitter(
    images: torch.Tensor,
    *,
    brightness: float = 0.25,
    contrast: float = 0.25,
    saturation: float = 0.25,
    prob: float = 0.85,
) -> torch.Tensor:
    """Vectorized GPU photometric jitter eliminating CPU PIL ImageEnhance bottleneck on 4-vCPU VMs."""
    if prob <= 0.0:
        return images
    b = int(images.shape[0])
    device = images.device
    orig_dtype = images.dtype
    is_cl = images.is_contiguous(memory_format=torch.channels_last)
    rgb, mean, std = _denorm_rgb(images)

    apply_mask = (torch.rand((b, 1, 1, 1), device=device) < float(prob)).float()
    b_fac = 1.0 + (torch.rand((b, 1, 1, 1), device=device) * 2.0 - 1.0) * float(brightness) * apply_mask
    c_fac = 1.0 + (torch.rand((b, 1, 1, 1), device=device) * 2.0 - 1.0) * float(contrast) * apply_mask
    s_fac = 1.0 + (torch.rand((b, 1, 1, 1), device=device) * 2.0 - 1.0) * float(saturation) * apply_mask

    x = (rgb * b_fac).clamp(0.0, 1.0)
    x_mean = x.mean(dim=(-2, -1), keepdim=True)
    x = ((x - x_mean) * c_fac + x_mean).clamp(0.0, 1.0)
    luma_w = torch.tensor([0.2989, 0.5870, 0.1140], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    gray = (x * luma_w).sum(dim=1, keepdim=True)
    x = (gray + (x - gray) * s_fac).clamp(0.0, 1.0)

    normed = ((x - mean) / std).to(dtype=orig_dtype)
    if is_cl:
        normed = normed.to(memory_format=torch.channels_last)
    return normed


def apply_fda_batch(
    images: torch.Tensor,
    *,
    beta: float = 0.04,
    prob: float = 0.35,
) -> torch.Tensor:
    """Fourier Domain Adaptation (swap low-frequency amplitude spectrum across batch partners)."""
    b, _, h, w = images.shape
    if b < 2 or prob <= 0.0 or beta <= 0.0:
        return images
    orig_dtype = images.dtype
    is_cl = images.is_contiguous(memory_format=torch.channels_last)
    rgb, mean, std = _denorm_rgb(images)
    out = rgb.clone()

    bh = max(1, int(round(h * beta)))
    bw = max(1, int(round(w * beta)))
    fft_all = torch.fft.rfft2(rgb, dim=(-2, -1))
    amp_all = torch.abs(fft_all)
    pha_all = torch.angle(fft_all)

    for i in range(b):
        if random.random() >= prob:
            continue
        j = (i + random.randint(1, b - 1)) % b
        amp_mix = amp_all[i].clone()
        lam = random.uniform(0.3, 0.8)
        amp_mix[:, :bh, :bw] = (1.0 - lam) * amp_all[i, :, :bh, :bw] + lam * amp_all[j, :, :bh, :bw]
        amp_mix[:, -bh:, :bw] = (1.0 - lam) * amp_all[i, :, -bh:, :bw] + lam * amp_all[j, :, -bh:, :bw]
        rebuilt = torch.polar(amp_mix, pha_all[i])
        out[i] = torch.fft.irfft2(rebuilt, s=(h, w), dim=(-2, -1)).clamp(0.0, 1.0)

    normed = ((out - mean) / std).to(dtype=orig_dtype)
    if is_cl:
        normed = normed.to(memory_format=torch.channels_last)
    return normed


def apply_physical_adverse_dg(
    images: torch.Tensor,
    *,
    prob: float = 0.35,
    fda_prob: float = 0.25,
) -> torch.Tensor:
    """Apply 5 GPU-native physical driving weather/sensor corruptions + optional FDA."""
    if prob <= 0.0 and fda_prob <= 0.0:
        return images
    if fda_prob > 0.0:
        images = apply_fda_batch(images, beta=0.04, prob=fda_prob)
    if prob <= 0.0:
        return images

    b, _, h, w = images.shape
    device = images.device
    orig_dtype = images.dtype
    is_cl = images.is_contiguous(memory_format=torch.channels_last)
    rgb, mean, std = _denorm_rgb(images)
    out = rgb.clone()

    yy = torch.linspace(0.0, 1.0, h, device=device, dtype=torch.float32).view(1, 1, h, 1)
    xx = torch.linspace(0.0, 1.0, w, device=device, dtype=torch.float32).view(1, 1, 1, w)

    for i in range(b):
        if random.random() >= prob:
            continue
        mode = random.choices(
            ("depth_fog", "rain_wet", "night_glare", "motion_blur", "road_shadow"),
            weights=(0.24, 0.20, 0.24, 0.16, 0.16),
            k=1,
        )[0]
        x = out[i : i + 1]
        if mode == "depth_fog":
            # Stronger atmospheric scattering near the horizon band (y ~ 0.35-0.55)
            horizon = random.uniform(0.35, 0.55)
            depth_proxy = torch.exp(-((yy - horizon) ** 2) / (2.0 * 0.22**2))
            beta_fog = random.uniform(0.25, 0.75)
            t_map = torch.exp(-beta_fog * (0.4 + 0.6 * depth_proxy))
            airlight = random.uniform(0.72, 0.94)
            x = (x * t_map + airlight * (1.0 - t_map)).clamp(0.0, 1.0)
        elif mode == "rain_wet":
            # Wet darkened contrast + thin slanted rain streaks
            x = (x.pow(random.uniform(1.05, 1.25)) * random.uniform(0.75, 0.92)).clamp(0.0, 1.0)
            streak_seed = (torch.rand((1, 1, h // 4, w), device=device) > random.uniform(0.985, 0.994)).float()
            streaks = F.interpolate(streak_seed, size=(h, w), mode="bilinear", align_corners=False)
            k_len = random.choice((7, 11))
            kern = torch.eye(k_len, device=device, dtype=torch.float32).view(1, 1, k_len, k_len) / float(k_len)
            if random.random() < 0.5:
                kern = torch.flip(kern, dims=[-1])
            streaks = F.conv2d(F.pad(streaks, (k_len // 2,) * 4, mode="reflect"), kern)
            intensity = random.uniform(0.35, 0.75)
            x = (x + streaks * intensity).clamp(0.0, 1.0)
        elif mode == "night_glare":
            gain = random.uniform(0.22, 0.58)
            gamma = random.uniform(1.10, 1.45)
            base_dark = x.pow(gamma) * gain
            # Poisson-Gaussian sensor noise (signal-dependent shot + read noise)
            shot_std = torch.sqrt(base_dark.clamp(min=1e-4)) * random.uniform(0.03, 0.08)
            read_std = random.uniform(0.015, 0.065)
            x = base_dark + torch.randn_like(base_dark) * (shot_std + read_std)
            # Optional oncoming headlight glare bloom near horizon
            if random.random() < 0.55:
                cx = random.uniform(0.15, 0.85)
                cy = random.uniform(0.40, 0.65)
                rad = random.uniform(0.04, 0.11)
                bloom = torch.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rad**2)))
                x = x + bloom * random.uniform(0.35, 0.75)
            x = x.clamp(0.0, 1.0)
        elif mode == "motion_blur":
            k = random.choice((5, 7, 9))
            if random.random() < 0.65:
                kern = torch.ones((3, 1, 1, k), device=device, dtype=torch.float32) / float(k)
                x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), kern, groups=3)
            else:
                kern = torch.ones((3, 1, k, k), device=device, dtype=torch.float32) / float(k * k)
                x = F.conv2d(F.pad(x, (k // 2, k // 2, k // 2, k // 2), mode="reflect"), kern, groups=3)
            x = x.clamp(0.0, 1.0)
        else:
            # Directional road/building cast shadow polygon approximation
            angle = random.uniform(-math.pi / 3, math.pi / 3)
            offset = random.uniform(0.2, 0.8)
            plane = (xx - 0.5) * math.cos(angle) + (yy - offset) * math.sin(angle)
            softness = random.uniform(0.015, 0.06)
            shadow_mask = torch.sigmoid(plane / softness)
            atten = random.uniform(0.35, 0.68)
            x = (x * (atten + (1.0 - atten) * shadow_mask)).clamp(0.0, 1.0)
        out[i : i + 1] = x

    normed = ((out - mean) / std).to(dtype=orig_dtype)
    if is_cl:
        normed = normed.to(memory_format=torch.channels_last)
    return normed


class MixStyleModule(nn.Module):
    """Training-only MixStyle (Zhou et al., ICLR 2021) — strictly identity at eval/export (0 ms)."""

    def __init__(self, p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = float(p)
        self.alpha = float(alpha)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0.0 or x.shape[0] < 2 or random.random() > self.p:
            return x
        b = x.shape[0]
        mu = x.mean(dim=(2, 3), keepdim=True)
        var = x.var(dim=(2, 3), keepdim=True, unbiased=False)
        sig = (var + self.eps).sqrt()
        x_normed = (x - mu) / sig
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((b, 1, 1, 1)).to(device=x.device, dtype=x.dtype)
        perm = torch.randperm(b, device=x.device)
        mu_mix = lam * mu + (1.0 - lam) * mu[perm]
        sig_mix = lam * sig + (1.0 - lam) * sig[perm]
        return x_normed * sig_mix + mu_mix


def corrupt_cityscapes_c(
    rgb_uint8: np.ndarray,
    corruption: str,
    severity: int = 3,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Deterministic pure-NumPy/SciPy/Pillow Cityscapes-C corruption (15 modes x severity 1..5)."""
    if corruption not in CITYSCAPES_C_ALL:
        raise ValueError(f"Unknown Cityscapes-C corruption {corruption!r}. Valid: {CITYSCAPES_C_ALL}")
    if not 1 <= int(severity) <= 5:
        raise ValueError("severity must be in 1..5")
    s = int(severity) - 1
    gen = rng if rng is not None else np.random.default_rng(378)
    img = rgb_uint8.astype(np.float32) / 255.0
    h, w, _ = img.shape

    if corruption == "gaussian_noise":
        c = (0.04, 0.08, 0.12, 0.18, 0.26)[s]
        out = img + gen.normal(0.0, c, size=img.shape).astype(np.float32)
    elif corruption == "shot_noise":
        c = (60.0, 25.0, 12.0, 5.0, 3.0)[s]
        out = gen.poisson(np.clip(img, 0.0, 1.0) * c).astype(np.float32) / c
    elif corruption == "impulse_noise":
        c = (0.02, 0.04, 0.07, 0.12, 0.18)[s]
        out = img.copy()
        r = gen.random((h, w))
        out[r < c / 2.0] = 0.0
        out[(r >= c / 2.0) & (r < c)] = 1.0
    elif corruption == "defocus_blur":
        sigma = (1.0, 1.8, 2.6, 3.6, 4.8)[s]
        out = np.stack([ndimage.gaussian_filter(img[..., ch], sigma=sigma) for ch in range(3)], axis=-1)
    elif corruption == "glass_blur":
        sigma, max_delta = ((0.6, 1), (0.8, 2), (1.0, 2), (1.2, 3), (1.5, 4))[s]
        blurred = np.stack([ndimage.gaussian_filter(img[..., ch], sigma=sigma) for ch in range(3)], axis=-1)
        dy = gen.integers(-max_delta, max_delta + 1, size=(h, w))
        dx = gen.integers(-max_delta, max_delta + 1, size=(h, w))
        yy = np.clip(np.arange(h)[:, None] + dy, 0, h - 1)
        xx = np.clip(np.arange(w)[None, :] + dx, 0, w - 1)
        out = blurred[yy, xx]
    elif corruption == "motion_blur":
        k = (5, 9, 13, 19, 25)[s]
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        out = np.stack([ndimage.convolve(img[..., ch], kernel, mode="reflect") for ch in range(3)], axis=-1)
    elif corruption == "zoom_blur":
        factors = (
            np.linspace(1.0, 1.06, 4),
            np.linspace(1.0, 1.11, 5),
            np.linspace(1.0, 1.16, 6),
            np.linspace(1.0, 1.21, 7),
            np.linspace(1.0, 1.27, 8),
        )[s]
        acc = np.zeros_like(img)
        for zf in factors:
            nh, nw = max(1, int(round(h / zf))), max(1, int(round(w / zf)))
            y0, x0 = (h - nh) // 2, (w - nw) // 2
            crop = Image.fromarray(np.clip(img[y0 : y0 + nh, x0 : x0 + nw] * 255.0, 0, 255).astype(np.uint8))
            acc += np.asarray(crop.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        out = acc / float(len(factors))
    elif corruption == "fog":
        alpha = (0.18, 0.30, 0.42, 0.55, 0.68)[s]
        noise = ndimage.gaussian_filter(gen.normal(0.5, 0.25, size=(h, w)).astype(np.float32), sigma=max(h, w) / 20.0)
        noise = np.clip(noise, 0.2, 1.0)[..., None]
        fog_layer = 0.85 * noise + 0.15
        out = img * (1.0 - alpha) + fog_layer * alpha
    elif corruption == "frost":
        alpha = (0.15, 0.25, 0.35, 0.46, 0.58)[s]
        crystal = ndimage.gaussian_filter(gen.uniform(0.65, 1.0, size=(h, w, 3)).astype(np.float32), sigma=2.0)
        crystal[..., 2] = np.clip(crystal[..., 2] * 1.08, 0.0, 1.0)
        out = img * (1.0 - alpha) + crystal * alpha
    elif corruption == "snow":
        dens, bright = ((0.015, 0.45), (0.03, 0.55), (0.05, 0.65), (0.08, 0.75), (0.12, 0.85))[s]
        flakes = (gen.random((h, w)) < dens).astype(np.float32)
        flakes = ndimage.gaussian_filter(flakes, sigma=1.1)
        flakes = np.clip(flakes * 3.5, 0.0, 1.0)[..., None]
        out = img * (1.0 - 0.15 * (s + 1) / 5.0) + flakes * bright
    elif corruption == "brightness":
        delta = (0.10, 0.20, 0.30, 0.42, 0.55)[s]
        out = img + delta
    elif corruption == "contrast":
        factor = (0.72, 0.56, 0.42, 0.30, 0.20)[s]
        means = img.mean(axis=(0, 1), keepdims=True)
        out = (img - means) * factor + means
    elif corruption == "elastic_transform":
        alpha_e, sig_e = ((8.0, 6.0), (14.0, 6.0), (22.0, 6.0), (32.0, 6.0), (45.0, 6.0))[s]
        dy = ndimage.gaussian_filter(gen.uniform(-1.0, 1.0, size=(h, w)), sigma=sig_e) * alpha_e
        dx = ndimage.gaussian_filter(gen.uniform(-1.0, 1.0, size=(h, w)), sigma=sig_e) * alpha_e
        yy = np.clip(np.arange(h)[:, None] + dy, 0, h - 1)
        xx = np.clip(np.arange(w)[None, :] + dx, 0, w - 1)
        out = np.stack([ndimage.map_coordinates(img[..., ch], [yy, xx], order=1, mode="reflect") for ch in range(3)], axis=-1)
    elif corruption == "pixelate":
        scale = (0.65, 0.50, 0.38, 0.28, 0.20)[s]
        nh, nw = max(4, int(round(h * scale))), max(4, int(round(w * scale)))
        pil = Image.fromarray(rgb_uint8)
        small = pil.resize((nw, nh), Image.Resampling.BOX)
        out = np.asarray(small.resize((w, h), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
    elif corruption == "jpeg_compression":
        q = (45, 30, 20, 12, 7)[s]
        buf = io.BytesIO()
        Image.fromarray(rgb_uint8).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        out = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    else:
        raise ValueError(f"Unhandled corruption: {corruption}")

    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def evaluate_cityscapes_c_suite(
    model_or_path: Any,
    manifest: dict[str, Any],
    dataset_root: str | Any,
    *,
    split: str = "locked_eval",
    corruptions: tuple[str, ...] = CITYSCAPES_C_ALL,
    severities: tuple[int, ...] = (1, 2, 3, 4, 5),
    max_frames: int = 100,
    image_size: tuple[int, int] = (512, 1024),
    batch_size: int = 8,
    device_spec: str = "auto",
    seed: int = 378,
) -> dict[str, Any]:
    """Evaluate a PyTorch model or checkpoint across Cityscapes-C split into Seen-4 vs Unseen-11."""
    from pathlib import Path
    from torchvision.transforms import functional as TF

    from .data import records_for_split, safe_dataset_path
    from .evaluation import SegmentationMeter, _supports_return_features
    from .models import load_model_checkpoint
    from .taxonomy import map_mask_to_train_ids

    device = torch.device(device_spec if device_spec != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if isinstance(model_or_path, (str, Path)):
        model, _ = load_model_checkpoint(model_or_path, map_location=device)
    else:
        model = model_or_path
    model = model.to(device).eval()

    root = Path(dataset_root)
    records = records_for_split(manifest, split)[: int(max_frames)]
    h, w = int(image_size[0]), int(image_size[1])
    raw_imgs: list[np.ndarray] = []
    raw_masks: list[torch.Tensor] = []
    for rec in records:
        with Image.open(safe_dataset_path(root, rec["image_path"])) as im:
            raw_imgs.append(np.asarray(im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8))
        with Image.open(safe_dataset_path(root, rec["mask_path"])) as mk:
            arr = map_mask_to_train_ids(np.asarray(mk.resize((w, h), Image.Resampling.NEAREST)), rec.get("label_format", "train_id"))
            raw_masks.append(torch.from_numpy(arr.astype(np.int64)))

    per_corruption: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for corr in corruptions:
            sev_mious: dict[str, float] = {}
            for sev in severities:
                rng = np.random.default_rng(seed + sev * 997)
                meter = SegmentationMeter()
                for start in range(0, len(raw_imgs), batch_size):
                    end = min(len(raw_imgs), start + batch_size)
                    xs = []
                    for k in range(start, end):
                        c_np = corrupt_cityscapes_c(raw_imgs[k], corr, severity=sev, rng=rng)
                        t = TF.normalize(TF.to_tensor(Image.fromarray(c_np)), mean=IMAGENET_MEAN, std=IMAGENET_STD)
                        xs.append(t)
                    xb = torch.stack(xs, dim=0).to(device, non_blocking=True)
                    mb = torch.stack(raw_masks[start:end], dim=0).to(device, non_blocking=True)
                    out = model(xb, return_features=False) if _supports_return_features(model) else model(xb)
                    logits = out["logits"] if isinstance(out, dict) else out
                    meter.update_gpu(logits, mb)
                sev_mious[f"s{sev}"] = meter.compute(split=split)["miou"]
            sev_mious["mean_miou"] = round(float(np.mean(list(sev_mious.values()))), 6)
            per_corruption[corr] = sev_mious

    seen_vals = [per_corruption[c]["mean_miou"] for c in CITYSCAPES_C_SEEN_SIMILAR if c in per_corruption]
    unseen_vals = [per_corruption[c]["mean_miou"] for c in CITYSCAPES_C_STRICTLY_UNSEEN if c in per_corruption]
    all_vals = [v["mean_miou"] for v in per_corruption.values()]
    return {
        "split": split,
        "frames": len(raw_imgs),
        "severities": list(severities),
        "mean_all_miou": round(float(np.mean(all_vals)), 6) if all_vals else 0.0,
        "mean_seen_similar_4_miou": round(float(np.mean(seen_vals)), 6) if seen_vals else 0.0,
        "mean_strictly_unseen_11_miou": round(float(np.mean(unseen_vals)), 6) if unseen_vals else 0.0,
        "per_corruption": per_corruption,
    }
