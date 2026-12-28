# Driving Semantic Segmentation Knowledge Distillation

[한국어](README.ko.md) | [Results](docs/results.md) | [Architecture](docs/architecture.md) | [Methodology](docs/methodology-and-decisions.md) | [Reproduction](docs/reproduction.md)

![Driving Semantic Segmentation Knowledge Distillation Summary](assets/figures/en/kd-thumbnail.svg)

Cross-architecture knowledge distillation for urban road-scene semantic segmentation on Cityscapes (19 classes, `512x1024`). A 3-teacher ensemble (`EoMT-L` + `OneFormer-Swin-L` + `SegFormer-B5`) is distilled into a quantization-clean `MobileNetV4-Medium + SPPM` edge CNN (`7.94M` parameters, `8.31 MiB` ONNX INT8) with zero Squeeze-and-Excitation, LayerNorm, or HardSwish layers.

## Key Results

All headline numbers come from a single SHA-256 frozen pass on the Cityscapes `locked_eval` split (`500` images, `512x1024`) and public external test sets.

| Metric | Flagship FP32 (`WiSE-FT`) | Direct Mixed-PTQ INT8 | Notes |
| --- | ---: | ---: | --- |
| Cityscapes `locked_eval` mIoU (`512x1024`) | **73.70%** | **73.06%** (`-0.65%p`) | `+2.48%p` vs `71.22%` baseline (`p < 0.0001`) |
| Safety 6-class mIoU | **65.79%** | **65.42%** (`-0.37%p`) | Exceeds v4 84.6M SegFormer-B5 (`65.57%`) |
| Model size / CPU 4T p50 (`512x1024`) | `30.22 MiB` | **`8.31 MiB` / `40.8 ms`** | `24.5 FPS` CPU, `38.9x` smaller than teacher |
| `384x768` parity vs v4 (`locked_eval`) | **71.11%** (`+2.60%p`) | `68.56%` (`22.3 ms`, `44.9 FPS`) | Only backbone to pass Gate D (`1.71x` speedup) |
| KITTI Semantics Zero-Shot (`200` frames) | **57.63%** (`45.31%` safety) | | `+6.31%p` mIoU and `+12.22%p` safety over v4 |
| Cityscapes-C 15x5 (`100` frames) | **50.16%** unseen-11 / `48.55%` all-15 | | `fog 71.16%`, `contrast 71.26%`, `frost 66.22%` |
| SMIYC OOD Detection (MSP, `T=0.88`) | **98.49% AUROC** (`RoadObstacle21`) | | `FPR@95 = 5.50%`, `RoadAnomaly21 = 76.87%` |
| Validation-Only Calibration (`T*=0.88`) | **ECE `0.0130 -> 0.0028`** (`-78.5%`) | `0.0136` raw | `0.00%p` mIoU change, `AURC = 0.0044` |

## Visual Summary

| 4-Backbone Static INT8 Pareto Selection (Gate D) | Progression and Out-of-Domain Generalization |
| :---: | :---: |
| ![4-Backbone Pareto](assets/figures/kd-v5-pareto-frontier.png) | ![Progression and DG](assets/figures/kd-v5-progression-and-dg.png) |

| SMIYC OOD Detection and Calibration | 19-Class Locked Eval (FP32 vs Direct INT8) |
| :---: | :---: |
| ![OOD and Calibration](assets/figures/kd-v5-ood-and-calibration.png) | ![19-Class IoU](assets/figures/kd-v5-per-class.png) |

## What Actually Worked (and What Did Not)

- **Multi-teacher probability-space blending**: Combining offline `EoMT-L + OneFormer-Swin-L` stride-4 predictions (`90.34%` val mIoU, `84.83%` safety) with online `SegFormer-B5` (`87.58%`) gave a clean supervision ceiling while staying under 16 GB host RAM.
- **Presence-masked logit-standardized CWD + MGD + Lovasz**: Zeroing absent classes in channel-wise distillation and pairing with OHEM CE, Lovasz-Softmax at stride 4, boundary loss, and masked feature distillation raised `locked_eval` mIoU by `+2.48%p` (`95% CI [+1.77, +3.31]`, `p < 0.0001`).
- **4-backbone Gate D audit**: `HGNetV2-B2` reached higher FP32 validation mIoU (`74.46%` at `512x1024`), but lost `-2.95%p` under static INT8 and ran `2.23x` slower (`49.7 ms`). Only `MobileNetV4-Medium` passed Gate D (`-0.76%p` drop, `1.71x` speedup, `22.3 ms` at `384x768`).
- **Direct Mixed-Precision PTQ beat post-hoc QAT**: Fine-tuning the `WiSE-FT` weight-averaged checkpoint with pre-folded QAT drifted to `69.69%` (`-4.02%p`). Running Direct Mixed-Precision Static PTQ (`MinMax` on 64 mixed clean/adverse train frames, keeping stem and final head in FP32) preserved **`73.06%` mIoU** (`-0.65%p`) and **`65.42%` safety** (`-0.37%p`).

## Quick Verification

Verify the published `v5.0-models` ONNX artifacts (SHA-256 checksums and CPU latency) without downloading datasets or retraining:

```bash
pip install -r requirements-l4.txt
python scripts/verify_release_models.py --release v5
python -m unittest discover -s tests -v
```

Published release files ([`v5.0-models`](https://github.com/Dongmyung378/Knowledge-Distillation/releases/tag/v5.0-models)):
- `v5-mobilenetv4-medium-wiseft-int8.onnx` (`8.31 MiB`, `73.06%` locked mIoU, `40.8 ms` CPU 4T at `512x1024`)
- `v5-mobilenetv4-medium-wiseft-webgpu-fp16.onnx` (`15.17 MiB`, WebGPU-ready FP16)
- `v5-mobilenetv4-medium-wiseft-fp32.onnx` (`30.22 MiB`, `73.70%` locked mIoU)
- `v5-hgnetv2-b2-int8.onnx` (`7.45 MiB`, Pareto runner-up reference)

## Repository Layout

```text
seg_kd/              Core package (models, losses, teachers, augment_dg, qat, export, evaluation)
configs/             L4 experiment protocol (l4-plan-v5.json)
notebooks/           Clean reproducible L4 notebook (driving_seg_kd_l4.ipynb)
scripts/             Release verifier, figure generator, notebook builder, study runner
reports/             Frozen v3, v4, and v5 JSON reports (final-summary.json, reports/v5/)
docs/                Bilingual EN and KO technical docs
tests/               22 CPU unit and pipeline smoke tests
```

## License

Code is released under the MIT License. Pretrained backbone weights follow their respective MIT / Apache-2.0 licenses, and Cityscapes fine-tuned weights remain subject to Cityscapes non-commercial academic evaluation terms.
