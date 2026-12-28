"""Pure Conv-BN-ReLU real-time driving segmentation backbones (DDRNet-23-slim & PIDNet-S).

Both architectures are implemented cleanly in pure PyTorch with zero Squeeze-and-Excitation
(SE), zero LayerNorm, and zero Multi-Head Attention so static QDQ INT8 and TensorRT 10
``--stronglyTyped`` quantization fuse every Conv-BN-ReLU cleanly.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicResBlock(nn.Module):
    """Standard residual block with Conv(bias=False) -> BN -> ReLU layout."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, *, no_relu: bool = False) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.no_relu = bool(no_relu)
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + identity
        return out if self.no_relu else self.relu(out)


class BottleneckBlock(nn.Module):
    """Expansion-2 bottleneck block (DDRNet/PIDNet style) with strict Conv-BN-ReLU ordering."""

    expansion: int = 2

    def __init__(self, in_ch: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        out_ch = planes * self.expansion
        self.conv1 = nn.Conv2d(in_ch, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, out_ch, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


class DDRNet23SlimBackbone(nn.Module):
    """Dual-resolution CNN backbone inspired by DDRNet-23-slim (Hong et al., 2021).

    Maintains a high-resolution s8 spatial branch alongside bilateral fusion with s16/s32
    context branches, emitting a 4-stage pyramid ``[s4, s8, s16, s32]`` for LiteFPN-v2.
    """

    def __init__(self, base_planes: int = 32) -> None:
        super().__init__()
        c = int(base_planes)
        self.channels = [c, c * 2, c * 4, c * 16]  # [32, 64, 128, 512]
        self.stem = nn.Sequential(
            nn.Conv2d(3, c, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(BasicResBlock(c, c), BasicResBlock(c, c))
        self.layer2 = nn.Sequential(BasicResBlock(c, c * 2, stride=2), BasicResBlock(c * 2, c * 2))

        # Deep semantic branch (s16 -> s32)
        self.layer3 = nn.Sequential(BasicResBlock(c * 2, c * 4, stride=2), BasicResBlock(c * 4, c * 4))
        self.layer4 = nn.Sequential(BasicResBlock(c * 4, c * 8, stride=2), BasicResBlock(c * 8, c * 8))
        self.layer5 = nn.Sequential(BottleneckBlock(c * 8, c * 8, stride=1))  # out = c*16

        # High-resolution detail branch (stays at s8)
        self.layer3_hi = nn.Sequential(BasicResBlock(c * 2, c * 2), BasicResBlock(c * 2, c * 2))
        self.layer4_hi = nn.Sequential(BasicResBlock(c * 2, c * 2), BasicResBlock(c * 2, c * 2))

        # Bilateral fusion projections (strict Conv-BN, no Sigmoid/SE)
        self.down3 = nn.Sequential(
            nn.Conv2d(c * 2, c * 4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c * 4),
        )
        self.up3 = nn.Sequential(
            nn.Conv2d(c * 4, c * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(c * 2),
        )
        self.down4 = nn.Sequential(
            nn.Conv2d(c * 2, c * 4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(c * 4, c * 8, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c * 8),
        )
        self.up4 = nn.Sequential(
            nn.Conv2d(c * 8, c * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(c * 2),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        s4 = self.layer1(self.stem(x))
        s8_init = self.layer2(s4)

        x_lo = self.layer3(s8_init)
        x_hi = self.layer3_hi(s8_init)
        # Bilateral fusion 1
        x_lo_f = self.relu(x_lo + self.down3(x_hi))
        x_hi_f = self.relu(x_hi + F.interpolate(self.up3(x_lo), size=x_hi.shape[-2:], mode="bilinear", align_corners=False))

        s16 = x_lo_f
        x_lo2 = self.layer4(x_lo_f)
        x_hi2 = self.layer4_hi(x_hi_f)
        # Bilateral fusion 2
        x_lo2_f = self.relu(x_lo2 + self.down4(x_hi2))
        s8 = self.relu(x_hi2 + F.interpolate(self.up4(x_lo2), size=x_hi2.shape[-2:], mode="bilinear", align_corners=False))
        s32 = self.layer5(x_lo2_f)
        return [s4, s8, s16, s32]


class PIDNetSBackbone(nn.Module):
    """Triple-branch (Proportional/Integral/Derivative) CNN backbone inspired by PIDNet-S (CVPR 2023).

    Uses pure Conv-BN-ReLU blocks without Sigmoid attention gates so static INT8 quantization
    avoids activation-range distortion while retaining explicit high-res detail and boundary paths.
    """

    def __init__(self, base_planes: int = 32) -> None:
        super().__init__()
        c = int(base_planes)
        self.channels = [c, c * 2, c * 4, c * 16]  # [32, 64, 128, 512]
        self.stem = nn.Sequential(
            nn.Conv2d(3, c, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(BasicResBlock(c, c), BasicResBlock(c, c))
        self.layer2 = nn.Sequential(BasicResBlock(c, c * 2, stride=2), BasicResBlock(c * 2, c * 2))

        # I-branch (deep global context: s16 -> s32)
        self.i_layer3 = nn.Sequential(BasicResBlock(c * 2, c * 4, stride=2), BasicResBlock(c * 4, c * 4), BasicResBlock(c * 4, c * 4))
        self.i_layer4 = nn.Sequential(BasicResBlock(c * 4, c * 8, stride=2), BasicResBlock(c * 8, c * 8), BasicResBlock(c * 8, c * 8))
        self.i_layer5 = nn.Sequential(BottleneckBlock(c * 8, c * 8, stride=1))

        # P-branch (high-res spatial detail at s8)
        self.p_layer3 = nn.Sequential(BasicResBlock(c * 2, c * 2), BasicResBlock(c * 2, c * 2))
        self.p_layer4 = nn.Sequential(BasicResBlock(c * 2, c * 2), BasicResBlock(c * 2, c * 2))

        # D-branch (boundary detail at s8, fused additively for INT8 stability)
        self.d_layer3 = nn.Sequential(BasicResBlock(c * 2, c, stride=1))
        self.d_layer4 = nn.Sequential(BasicResBlock(c, c, stride=1))
        self.d_to_p = nn.Sequential(
            nn.Conv2d(c, c * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(c * 2),
        )
        self.i3_to_p = nn.Sequential(
            nn.Conv2d(c * 4, c * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(c * 2),
        )
        self.i4_to_p = nn.Sequential(
            nn.Conv2d(c * 8, c * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(c * 2),
        )
        self.p_to_i4 = nn.Sequential(
            nn.Conv2d(c * 2, c * 4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(c * 4, c * 8, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c * 8),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        s4 = self.layer1(self.stem(x))
        s8_0 = self.layer2(s4)

        x_i3 = self.i_layer3(s8_0)
        x_p3 = self.p_layer3(s8_0)
        x_d3 = self.d_layer3(s8_0)

        x_p3 = self.relu(x_p3 + F.interpolate(self.i3_to_p(x_i3), size=x_p3.shape[-2:], mode="bilinear", align_corners=False))
        x_i4 = self.relu(self.i_layer4(x_i3) + self.p_to_i4(x_p3))
        x_p4 = self.p_layer4(x_p3)
        x_d4 = self.d_layer4(x_d3)

        s8 = self.relu(
            x_p4
            + self.d_to_p(x_d4)
            + F.interpolate(self.i4_to_p(x_i4), size=x_p4.shape[-2:], mode="bilinear", align_corners=False)
        )
        s32 = self.i_layer5(x_i4)
        return [s4, s8, x_i3, s32]
