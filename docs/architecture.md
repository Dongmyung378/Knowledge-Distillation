# Architecture

[한국어](architecture.ko.md) | [Back to README](../README.md)

## Pipeline Overview

```text
Offline stride-4 cache (EoMT-L + OneFormer-Swin-L, 90.34% val mIoU)
                           +
Online teacher (SegFormer-B5, 84.61M, 87.58% val mIoU, 2-sample micro-batch)
                           |
      Probability-space log-logit blending + MGD (s8 / s16 / s32)
                           v
    Student: MobileNetV4-Medium + FPN-128 + SPPM (7.94M, 91 Conv, 0 SE/LN)
                           |
     Direct Mixed-Precision Static INT8 (8.31 MiB) / WebGPU FP16 (15.17 MiB)
```

## 1. Teacher Ensemble

- **Offline stride-4 cache (`seg_kd/teachers.py`)**: Runs `EoMT-L` (`tue-mps/cityscapes_semantic_eomt_large_1024`) and `OneFormer-Swin-L` (`shi-labs/oneformer_cityscapes_swin_large`) sequentially with horizontal-flip TTA, releasing GPU and host memory between models so caching fits inside 16 GB RAM. Mask-transformer outputs are converted to calibrated probabilities before weighted averaging (`0.55 / 0.45`) and stored as compact FP16 `s4` (`128x256`) log-logits.
- **Online teacher (`SegFormer-B5`)**: Fine-tuned for 6 epochs at `512x1024` (`val mIoU 87.58%`). During student training, the online teacher runs in 2-sample micro-batches under `no_grad` + `bf16` to keep peak L4 VRAM near `16.2 GiB`, supplying fresh logits under random crops, ClassMix, and Copy-Paste as well as `s8 / s16 / s32` features for MGD.

## 2. Quantization-Clean Student (`MobileNetV4-Medium + SPPM`)

- **Backbone**: `mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k` (`timm`), selected after the 4-backbone Gate D comparison against `HGNetV2-B2/B1/B0`.
- **Decoder (`seg_kd/models.py`)**: Lightweight FPN (`fpn_dim = 128`) with a Simple Pyramid Pooling Module (`SPPM`). `SPPM` uses global `mean` plus fixed-kernel `avg_pool2d` (`2x2`, `4x4`) instead of dynamic `adaptive_avg_pool2d`, guaranteeing clean TorchScript and Dynamo ONNX opset-17 export.
- **Quantization audit**: Verified automatically before export (`91 Conv`, `0 Squeeze-and-Excitation`, `0 Sigmoid`, `0 LayerNorm`, `0 HardSwish`). Training-only auxiliary heads and MixStyle layers are stripped from the exported inference graph (`0 ms` deployment overhead).

## 3. Export Targets (`seg_kd/export.py`)

- **Direct Mixed-Precision Static QDQ INT8 (`8.31 MiB`)**: Per-channel weights with `MinMax` activation calibration over 64 mixed clean/adverse training frames (`75%` clean, `25%` adverse). Only the input stem (`/student/encoder/conv_stem/Conv`) and final segmentation head (`/student/decoder/fuse_head/fuse_head.2/Conv`) remain in FP32.
- **WebGPU FP16 (`15.17 MiB`)**: Converted from the WiSE-FT FP32 ONNX graph via `onnxconverter_common` and verified with ONNX Runtime (`99.93%` pixel argmax parity on random stress inputs, well below the `25 MiB` static web asset limit).
