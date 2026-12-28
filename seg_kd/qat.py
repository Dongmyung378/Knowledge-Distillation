"""Conv-BN folded quantization-aware training helpers (ModelOpt or Folded-LSQ fallback)."""

from __future__ import annotations

import copy
import importlib.util
import inspect
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval


def fold_conv_bn_module(module: nn.Module) -> nn.Module:
    """Return a deep copy of ``module`` with all Sequential Conv2d+BatchNorm2d pairs folded."""
    folded = copy.deepcopy(module).eval()
    _fold_recursive(folded)
    return folded


def _bn_replacement_after_fold(bn_mod: nn.BatchNorm2d) -> nn.Module:
    """Preserve integrated drop/act inside timm BatchNormAct2d when folding Conv+BN."""
    has_act = hasattr(bn_mod, "act") and isinstance(getattr(bn_mod, "act"), nn.Module)
    has_drop = hasattr(bn_mod, "drop") and isinstance(getattr(bn_mod, "drop"), nn.Module)
    if has_act or has_drop:
        parts: list[nn.Module] = []
        if has_drop and not isinstance(bn_mod.drop, nn.Identity):
            parts.append(bn_mod.drop)
        if has_act and not isinstance(bn_mod.act, nn.Identity):
            parts.append(bn_mod.act)
        if not parts:
            return nn.Identity()
        return parts[0] if len(parts) == 1 else nn.Sequential(*parts)
    return nn.Identity()


_CONV_BN_ATTR_PAIRS: tuple[tuple[str, str], ...] = (
    ("conv", "bn"),
    ("conv", "bn1"),
    ("conv_stem", "bn1"),
    ("conv_exp", "bn1"),
    ("conv_pw", "bn1"),
    ("conv_dw", "bn2"),
    ("conv_pwl", "bn2"),
    ("conv_pwl", "bn3"),
    ("conv1", "bn1"),
    ("conv2", "bn2"),
    ("conv3", "bn3"),
)


def _fold_recursive(mod: nn.Module) -> None:
    if isinstance(mod, nn.Sequential):
        children = list(mod.named_children())
        i = 0
        while i < len(children) - 1:
            name_a, mod_a = children[i]
            name_b, mod_b = children[i + 1]
            if isinstance(mod_a, nn.Conv2d) and isinstance(mod_b, nn.BatchNorm2d):
                fused = fuse_conv_bn_eval(mod_a, mod_b)
                setattr(mod, name_a, fused)
                setattr(mod, name_b, _bn_replacement_after_fold(mod_b))
                i += 2
                continue
            _fold_recursive(mod_a)
            i += 1
        if i == len(children) - 1:
            _fold_recursive(children[i][1])
        return

    # Fold standard PyTorch & timm Conv+BN / Conv+BatchNormAct2d attribute pairs.
    for c_attr, b_attr in _CONV_BN_ATTR_PAIRS:
        if hasattr(mod, c_attr) and hasattr(mod, b_attr):
            c_mod = getattr(mod, c_attr)
            b_mod = getattr(mod, b_attr)
            if isinstance(c_mod, nn.Conv2d) and isinstance(b_mod, nn.BatchNorm2d):
                setattr(mod, c_attr, fuse_conv_bn_eval(c_mod, b_mod))
                setattr(mod, b_attr, _bn_replacement_after_fold(b_mod))

    for child in mod.children():
        _fold_recursive(child)


def _lsq_grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    y = x
    y_grad = x * scale
    return (y - y_grad).detach() + y_grad


def _lsq_round_ste(x: torch.Tensor) -> torch.Tensor:
    return (torch.round(x) - x).detach() + x


class FoldedLSQConv2d(nn.Module):
    """Activation (per-tensor) + Weight (per-output-channel) LSQ fake-quantized Conv2d wrapper."""

    def __init__(self, conv: nn.Conv2d, *, bits: int = 8) -> None:
        super().__init__()
        self.conv = copy.deepcopy(conv)
        self.bits = int(bits)
        self.qmin = -(2 ** (self.bits - 1))
        self.qmax = (2 ** (self.bits - 1)) - 1

        with torch.no_grad():
            w = self.conv.weight.detach()
            reduce_dims = tuple(range(1, w.ndim))
            w_init = (w.abs().amax(dim=reduce_dims, keepdim=True) / float(self.qmax)).clamp(min=1e-5)
        self.w_scale = nn.Parameter(w_init)
        self.a_scale = nn.Parameter(torch.tensor(0.05, dtype=w.dtype, device=w.device))
        self.register_buffer("_act_initialized", torch.tensor(False))

    def _quantize_weight(self, w: torch.Tensor) -> torch.Tensor:
        g = 1.0 / ((w.numel() * self.qmax) ** 0.5)
        s = _lsq_grad_scale(self.w_scale.abs().clamp(min=1e-6), g)
        q = _lsq_round_ste((w / s).clamp(self.qmin, self.qmax))
        return q * s

    def _quantize_activation(self, x: torch.Tensor) -> torch.Tensor:
        if not bool(self._act_initialized.item()):
            with torch.no_grad():
                amax = float(x.detach().abs().amax().item())
                init_s = max(amax / float(self.qmax), 1e-5)
                self.a_scale.data.fill_(init_s)
                self._act_initialized.fill_(True)
        g = 1.0 / ((x.numel() * self.qmax) ** 0.5)
        s = _lsq_grad_scale(self.a_scale.abs().clamp(min=1e-6), g)
        q = _lsq_round_ste((x / s).clamp(self.qmin, self.qmax))
        return q * s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self._quantize_activation(x)
        w_q = self._quantize_weight(self.conv.weight)
        return F.conv2d(
            x_q,
            w_q,
            self.conv.bias,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )


def wrap_folded_lsq(model: nn.Module, *, exclude_head_names: tuple[str, ...] = ("fuse_head.2",)) -> nn.Module:
    """Fold all Conv-BN pairs and wrap eligible Conv2d layers with Activation+Weight LSQ."""
    folded = fold_conv_bn_module(model)

    def _replace(parent: nn.Module, prefix: str = "") -> None:
        for name, child in list(parent.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Conv2d):
                if any(ex in full for ex in exclude_head_names):
                    continue
                setattr(parent, name, FoldedLSQConv2d(child, bits=8))
            else:
                _replace(child, full)

    _replace(folded)
    return folded


def unwrap_folded_lsq(model: nn.Module) -> nn.Module:
    """Strip LSQ wrappers back to plain folded Conv2d layers for clean FP32/INT8 export."""
    plain = copy.deepcopy(model)

    def _restore(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, FoldedLSQConv2d):
                setattr(parent, name, copy.deepcopy(child.conv))
            else:
                _restore(child)

    _restore(plain)
    return plain


def is_modelopt_available() -> bool:
    return importlib.util.find_spec("modelopt") is not None


def prepare_qat_model(
    model: nn.Module,
    calibration_loader,
    *,
    device: torch.device,
    prefer_modelopt: bool = True,
    calib_batches: int = 8,
) -> tuple[nn.Module, str]:
    """Prepare a pre-folded QAT model using nvidia-modelopt (primary) or Folded-LSQ (fallback)."""
    folded = fold_conv_bn_module(model).to(device)
    if prefer_modelopt and is_modelopt_available():
        try:
            import modelopt.torch.quantization as mtq

            def _calib_loop(mod: nn.Module) -> None:
                mod.eval()
                with torch.no_grad():
                    for idx, batch in enumerate(calibration_loader):
                        if idx >= calib_batches:
                            break
                        x = batch["image"].to(device, non_blocking=True)
                        mod(x)

            qcfg = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
            q_model = mtq.quantize(folded, qcfg, forward_loop=_calib_loop)
            return q_model, "nvidia_modelopt_int8_qdq"
        except Exception:
            pass

    lsq_model = wrap_folded_lsq(folded).to(device)
    lsq_model.eval()
    with torch.no_grad():
        for idx, batch in enumerate(calibration_loader):
            if idx >= max(1, min(2, calib_batches)):
                break
            lsq_model(batch["image"].to(device, non_blocking=True))
    return lsq_model, "folded_lsq_act_weight"


def export_modelopt_qdq_onnx(
    qat_model: nn.Module,
    output_path: str | Path,
    *,
    image_size: tuple[int, int] = (512, 1024),
    opset_version: int = 18,
    prefer_dynamo: bool = True,
) -> dict[str, Any]:
    """Export ModelOpt QDQ-instrumented model to ONNX for TensorRT 10 --stronglyTyped."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    device = next(qat_model.parameters()).device
    dummy = torch.randn(1, 3, int(image_size[0]), int(image_size[1]), device=device, dtype=torch.float32)
    qat_model.eval()

    has_dynamo = "dynamo" in inspect.signature(torch.onnx.export).parameters
    exporter_used = "legacy"
    if prefer_dynamo and has_dynamo:
        try:
            torch.onnx.export(
                qat_model,
                (dummy,),
                str(dest),
                dynamo=True,
                opset_version=opset_version,
                input_names=["image"],
                output_names=["logits"],
            )
            exporter_used = "dynamo"
        except Exception:
            torch.onnx.export(
                qat_model,
                (dummy,),
                str(dest),
                dynamo=False,
                opset_version=min(opset_version, 17),
                do_constant_folding=True,
                input_names=["image"],
                output_names=["logits"],
                dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
            )
            exporter_used = "legacy_fallback"
    else:
        torch.onnx.export(
            qat_model,
            (dummy,),
            str(dest),
            opset_version=min(opset_version, 17),
            do_constant_folding=True,
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        )
    return {
        "exported": dest.is_file(),
        "path": str(dest.resolve()),
        "bytes": dest.stat().st_size if dest.is_file() else 0,
        "exporter": exporter_used,
        "opset_version": opset_version,
    }
