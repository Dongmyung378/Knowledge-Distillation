# Driving Semantic Segmentation Knowledge Distillation

[한국어](README.ko.md) | [Results](docs/results.md) | [Architecture](docs/architecture.md) | [Methodology](docs/methodology-and-decisions.md) | [Reproduction](docs/reproduction.md)

![Driving Semantic Segmentation Knowledge Distillation Summary](assets/figures/en/kd-thumbnail.svg)

Urban driving semantic segmentation on Cityscapes (19 classes, `512x1024`) distilled from a 3-teacher ensemble (`EoMT-L` + `OneFormer-Swin-L` + `SegFormer-B5`, `90.34%` val ceiling) into a quantization-clean `MobileNetV4-Medium + SPPM` edge CNN (`7.94M` parameters, **`8.31 MiB`** ONNX INT8, **`40.8 ms`** CPU 4T).

## Core Engineering Highlights

1. **Multi-teacher supervision inside 16 GB RAM and honest attribution**: `EoMT-L` and `OneFormer-Swin-L` are cached sequentially at stride 4 in probability space (`90.34%` val mIoU, `84.83%` safety) and blended with 2-sample micro-batched online `SegFormer-B5` (`87.58%`). In the same-40-epoch `512x1024` ablation, KD improved safety 6-class mIoU (`62.73% -> 63.61%`, `+0.88%p`) and calibration (`ECE 0.0195 -> 0.0148`) while overall mIoU trailed slightly (`70.45%` vs `70.88%`) before full convergence; combining KD with 65-epoch domain generalization (`RCS / ClassMix / Copy-Paste`) and `WiSE-FT` lifted `locked_eval` by **`+2.48%p`** over the 40-epoch baseline (`71.22% -> 73.70%`, `95% CI [+1.77, +3.31]`, `p < 0.0001`). Isolated same-schedule KD gains were verified in our v3/v4 controlled runs (`+1.36%p` mIoU and `+2.35%p` safety on `MobileNetV4-Medium`; 3/3 wins and `+1.88%p` safety on 3-seed `MobileNetV4-Small`).
2. **Hardware-aware 4-backbone selection (Gate D)**: `HGNetV2-B2` scored higher in FP32 (`74.46%` at `512x1024`), yet lost `-2.95%p` after static INT8 quantization and ran `2.23x` slower on CPU (`49.7 ms`). Only `MobileNetV4-Medium + SPPM` (`91 Conv`, `0 SE / LayerNorm / HardSwish`) passed Gate D (`-0.76%p` drop, `1.71x` speedup, `22.3 ms` = `44.9 FPS` at `384x768`).
3. **Direct Mixed-Precision Static PTQ over post-hoc QAT (`+3.37%p`)**: Fine-tuning the `WiSE-FT` weight-averaged checkpoint (`alpha = 0.35`, `73.70%` FP32) with 12-epoch pre-folded QAT moved weights out of the flat basin down to `69.69%` (`-4.02%p`). Running Direct Mixed-Precision Static PTQ directly on the `WiSE-FT` checkpoint (keeping only stem and final conv in FP32, `MinMax` on 64 mixed clean/adverse train frames) preserved **`73.06%` mIoU** (`-0.65%p`) and **`65.42%` safety** (`-0.37%p`).
4. **Zero-overhead calibration and real OOD reliability**: Validation-only temperature scaling (`T* = 0.88`) cuts `locked_eval` ECE by **`78.5%`** (`0.0130 -> 0.0028`, `0.00%p` mIoU loss). The same calibrated softmax confidence reaches **`98.49%` AUROC** and **`5.50%` FPR@95** on real SMIYC `RoadObstacle21` without an extra OOD head, while zero-shot `KITTI 200` reaches **`57.63%`** (`+6.31%p` vs v4).

## Key Results (`locked_eval`, 500 Images, SHA-256 Frozen)

| Benchmark | Flagship FP32 (`WiSE-FT`) | Direct Mixed-PTQ INT8 | Key Takeaway |
| --- | ---: | ---: | --- |
| Cityscapes `512x1024` mIoU | **73.70%** | **73.06%** (`-0.65%p`) | Full v5 pipeline `+2.48%p` vs 40ep baseline (`71.22%`, `p < 0.0001`) |
| Safety 6-class mIoU | **65.79%** | **65.42%** (`-0.37%p`) | FP32 beats v4 84.6M SegFormer-B5 (`65.57%`) |
| Size and CPU 4T p50 (`512x1024`) | `30.22 MiB` | **`8.31 MiB` / `40.8 ms`** | `24.5 FPS` CPU (`38.9x` smaller than teacher) |
| `384x768` parity vs v4 | **71.11%** (`+2.60%p`) | `68.56%` (`22.3 ms`, `44.9 FPS`) | Sole Gate D winner (`1.71x` CPU speedup) |
| KITTI Semantics Zero-Shot (`200` imgs) | **57.63%** (`45.31%` safety) | | `+6.31%p` mIoU and `+12.22%p` safety over v4 |
| Cityscapes-C 15x5 (`100` imgs) | **50.16%** unseen-11 / `48.55%` all-15 | | `fog 71.16%`, `contrast 71.26%`, `frost 66.22%` |
| Real SMIYC OOD (MSP, `T=0.88`) | **98.49% AUROC** (`RoadObstacle21`) | | `FPR@95 = 5.50%`, `RoadAnomaly21 = 76.87%` |
| Validation Temperature Calibration | **ECE `0.0130 -> 0.0028`** (`-78.5%`) | `0.0136` raw | `0.00%p` mIoU change, `AURC = 0.0044` |

## Visual Evidence

| 4-Backbone Static INT8 Pareto (Gate D) | Progression and Out-of-Domain Transfer |
| :---: | :---: |
| ![4-Backbone Pareto](assets/figures/en/kd-v5-pareto-frontier.png) | ![Progression and Generalization](assets/figures/en/kd-v5-progression-and-dg.png) |

| Real SMIYC OOD and Calibration | 19-Class Locked Eval (FP32 vs Direct INT8) |
| :---: | :---: |
| ![OOD and Calibration](assets/figures/en/kd-v5-ood-and-calibration.png) | ![19-Class IoU](assets/figures/en/kd-v5-per-class.png) |

## Core Stack

- **Training and distillation**: Python, PyTorch (BF16), `timm`, Hugging Face Transformers
- **Deployment and verification**: ONNX, ONNX Runtime (QDQ INT8 / WebGPU FP16), NumPy, `unittest`

## Quick Verification

Verify the published [`v5.0-models`](https://github.com/Dongmyung378/Knowledge-Distillation/releases/tag/v5.0-models) ONNX checksums and local 4-thread CPU speed without downloading datasets:

```bash
pip install -r requirements-l4.txt
python scripts/verify_release_models.py --release v5
python -m unittest discover -s tests -v
```

Published release files ([`v5.0-models`](https://github.com/Dongmyung378/Knowledge-Distillation/releases/tag/v5.0-models)):
- `v5-mobilenetv4-medium-wiseft-int8.onnx` (`8.31 MiB`, `73.06%` locked mIoU, `40.8 ms` CPU 4T at `512x1024`)
- `v5-mobilenetv4-medium-wiseft-webgpu-fp16.onnx` (`15.17 MiB`, WebGPU-ready FP16)
- `v5-mobilenetv4-medium-wiseft-fp32.onnx` (`30.22 MiB`, `73.70%` locked mIoU)
- `v5-hgnetv2-b2-int8.onnx` (`7.45 MiB`, Gate D comparison reference)

## Repository Layout

```text
seg_kd/              Core package (models, losses, teachers, augment_dg, qat, export, evaluation)
configs/             L4 experiment plan (l4-plan-v5.json)
notebooks/           Clean reproducible L4 notebook (driving_seg_kd_l4.ipynb)
scripts/             Release verifier, bilingual chart generator, notebook builder
reports/             Frozen v3, v4, and v5 JSON reports (final-summary.json, reports/v5/)
docs/                Bilingual EN and KO technical documentation
tests/               22 CPU unit and end-to-end smoke tests
```

## License

Code is released under the MIT License. Pretrained backbones follow their MIT / Apache-2.0 licenses, and Cityscapes fine-tuned weights follow Cityscapes non-commercial academic evaluation terms.
