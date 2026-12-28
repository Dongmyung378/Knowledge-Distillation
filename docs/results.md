# Results

[한국어](results.ko.md) | [Back to README](../README.md)

All reported figures come from the frozen JSON reports in [`reports/`](../reports/) and [`reports/final-summary.json`](../reports/final-summary.json). Total NVIDIA L4 GPU runtime across all phases was `33.59 hours`.

## 1. Main Locked Evaluation (Cityscapes `512x1024`, 500 Images)

| Model | Params | Size | mIoU | Safety 6-Class | Pixel Acc | ECE | CPU 4T p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`MobileNetV4-Medium`, 40 ep, no KD/DG) | `7.94M` | `30.22 MiB` | `71.22%` | | | | |
| **Flagship FP32 (`WiSE-FT`)** | `7.94M` | `30.22 MiB` | **73.70%** | **65.79%** | `95.27%` | `0.0130` (`0.0028` cal) | |
| **Direct Mixed-PTQ INT8** | `7.94M` | **`8.31 MiB`** | **73.06%** | **65.42%** | `95.07%` | `0.0136` | **`40.80 ms` (`24.5 FPS`)** |
| Post-hoc QAT INT8 (negative result) | `7.90M` | `8.35 MiB` | `69.69%` | `61.42%` | `94.71%` | `0.0179` | |
| Same flagship at `384x768` | `7.94M` | `30.22 MiB` | `71.11%` | `61.24%` | `94.64%` | `0.0147` | |

- **Paired Bootstrap 95% CI (500 images, 10,000 resamples, full pipeline vs 40-epoch Baseline `71.22%`)**: **`+2.48%p`**, 95% CI **`[+1.77%p, +3.31%p]`**, **`p < 0.0001`**. Note: this compares the full pipeline (`KD + 65ep + DG + WiSE-FT`) against the 40-epoch no-KD baseline; a separate 65-epoch `DG + WiSE-FT` no-KD control was not run.
- **Same-40-epoch controlled KD ablation (`512x1024` validation)**: `baseline` `70.88%` (safety `62.73%`, ECE `0.0195`) vs `pm_cwd_ls` `69.84%` (safety `62.01%`) vs `full_kd` `70.45%` (**safety `63.61%`, `+0.88%p`**, **ECE `0.0148`, `-24%`**). At 40 epochs with strong supervised losses, distillation primarily improved safety-critical classes and probability calibration before full convergence.
- **3-Seed DG Validation (`378 / 379 / 380`, 65 epochs)**: `mIoU = 71.64% ± 1.12%` (`72.90%`, `70.76%`, `71.25%`), `safety = 64.98% ± 0.75%` (`65.84%`, `64.43%`, `64.68%`).

## 2. Gate B, Gate C, and 4-Backbone Pareto (Gate D)

- **Gate B (Teacher Ceiling on Validation)**: Offline `EoMT-L + OneFormer-Swin-L` stride-4 cache reached **`90.34%` mIoU** (`84.83%` safety) vs online `SegFormer-B5` **`87.58%`** (`+2.77%p`, pass threshold `>= +2.0%p`).
- **Gate C (40-epoch Loss Ablation on Validation)**: `pm_cwd_ls` (`69.84%`, safety `62.01%`) vs `full_kd` (`70.45%`, safety `63.61%`, `+0.61%p` mIoU and `+1.60%p` safety -> `full_kd` selected).

| Backbone (55 ep, `full_kd`) | Params | `512` Val FP32 | `384` Val FP32 | `384` Val INT8 | PTQ Drop | `384` CPU INT8 | Speedup | Gate D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`MobileNetV4-Medium`** | `7.94M` | `71.91%` | `69.32%` | **`68.56%`** | **`-0.76%p`** | **`22.26 ms` (`44.9 FPS`)** | **`1.71x`** | **Pass** |
| `HGNetV2-B2` | `7.18M` | `74.46%` | `72.85%` | `69.90%` | `-2.95%p` | `49.72 ms` (`20.1 FPS`) | `1.31x` | Blocked |
| `HGNetV2-B1` | `3.03M` | `72.96%` | `70.86%` | `66.89%` | `-3.97%p` | `40.08 ms` (`25.0 FPS`) | `1.08x` | Blocked |
| `HGNetV2-B0` | `2.44M` | `71.68%` | `69.05%` | `65.64%` | `-3.40%p` | `30.84 ms` (`32.4 FPS`) | `1.05x` | Blocked |

## 3. Zero-Shot Transfer, Corruption Stress, Calibration, and OOD

- **KITTI Semantics Zero-Shot (`200` frames, `512x1024`)**: **`57.63%` mIoU**, **`45.31%` safety**, `89.59%` pixel accuracy.
- **Cityscapes-C 15x5 (`100` frames, severities 1 to 5)**: `48.55%` all-15 mean, **`50.16%` strictly unseen-11 mean** (`elastic 72.89%`, `contrast 71.26%`, `brightness 70.51%`, `frost 66.22%`, `defocus 61.11%`), `44.13%` seen-4 mean (`fog 71.16%`, `motion_blur 56.95%`).
- **Validation-Only Temperature Scaling (`T* = 0.88`)**: `locked_eval ECE` drops from **`0.0130` to `0.0028`** (`-78.5%`) with `0.00%p` mIoU change and selective prediction `AURC = 0.0044`.
- **Real SMIYC OOD Detection (Training-Free MSP, `T = 0.88`)**:

| SMIYC Split | Frames | MSP AUROC | MSP AP | MSP FPR@95 | SML AUROC | MaxLogit AUROC | Energy AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `RoadObstacle21` | `30` | **98.49%** | **46.22%** | **5.50%** | `73.52%` | `59.41%` | `42.78%` |
| `RoadAnomaly21` | `10` | **76.87%** | **37.58%** | `64.95%` | `69.25%` | `58.16%` | `51.79%` |

## 4. Per-Class Locked Evaluation IoU (`512x1024`)

![19-Class Per-Class IoU](../assets/figures/en/kd-per-class.png)

Safety-critical classes (`person 76.46% / 76.03%`, `bicycle 71.52% / 71.16%`, `traffic_sign 70.46% / 69.91%`, `traffic_light 61.13% / 60.44%`, `motorcycle 57.80% / 57.78%`, `rider 57.36% / 57.19%`) lose only `-0.37%p` on average after Direct Mixed-Precision INT8 quantization. Rare heavy vehicles also hold strong scores (`bus 82.87%`, `truck 73.81%`, `train 71.00%`).
