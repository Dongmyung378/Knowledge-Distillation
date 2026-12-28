# Methodology and Engineering Decisions

[한국어](methodology-and-decisions.ko.md) | [Back to README](../README.md)

This page records the concrete engineering issues found during L4 training and export, along with the measured decision taken for each one.

## 1. Split Policy and Freeze Protocol

- **Group-disjoint Cityscapes splits**: The Hugging Face `Chris1/cityscapes` train split (`2,975` frames) is partitioned into 18 contiguous sequence groups (`15` train groups = `2,480` frames, `3` validation groups = `495` frames). The official `500`-frame validation set stays untouched as `locked_eval`.
- **Label mapping check**: Raw `Chris1/cityscapes` masks store Cityscapes `labelId` (`0..33`), not `trainId` (`0..18`). Mapping via `map_mask_to_train_ids(..., label_format="label_id")` is verified by unit test `test_gate_b_regression_cityscapes_label_id_and_prob_space_teacher_blending`.
- **Single-pass freeze**: Manifest, plan, and checkpoint SHA-256 hashes are written to `evaluation-freeze-v5.json` before `locked_eval` runs. All model selection (Gate B, Gate C, Gate D, `WiSE-FT` alpha, and temperature `T*`) uses `validation` only.

## 2. Distillation Loss Tuning

- **Probability-space teacher blending**: Spatially Z-scoring individual mask-transformer logits before summing corrupted class calibration. Converting each teacher to probabilities before weighted blending lifted Gate B validation mIoU to **`90.34%`** (`84.83%` safety).
- **Scale balance for PM-CWD-LS**: With `T = 4.0` and `lambda_logit_kd = 1.0`, standardized channel-wise KD contributed only `~0.07` against `~1.0` OHEM CE. Setting `T = 1.5` and `lambda_logit_kd = 4.0` balanced CE and KD `1:1`.
- **Stride-4 Lovasz-Softmax**: Computing Lovasz-Softmax at `s4` (`128x256`) instead of full `512x1024` reduced VRAM by `~3.5 GiB` and sped up the loss by `~18x` with identical loss magnitude (`0.9473` vs `0.9474`).
- **Honest attribution of KD vs full-pipeline gain**: In the 40-epoch Phase C controlled run (`512x1024`), `v5_full` (`70.45%`) did not yet exceed the strongly supervised `baseline` (`70.88%`) on overall mIoU (`-0.43%p`) because extra KD regularization slows early convergence, though it immediately improved safety 6-class mIoU (`62.73% -> 63.61%`, `+0.88%p`) and calibration (`ECE 0.0195 -> 0.0148`). Because we did not run a 65-epoch `DG + WiSE-FT` no-KD control in v5, the final `+2.48%p` (`71.22% -> 73.70%`) is reported strictly as the full v5 pipeline gain (`KD + 65ep + DG + WiSE-FT`), while isolated same-schedule KD gains are referenced from our v3/v4 controlled runs (`+1.36%p` mIoU, `+2.35%p` safety, 3/3 seed wins).

## 3. Why `MobileNetV4-Medium` Beat `HGNetV2-B2`

`HGNetV2-B2` achieved higher FP32 validation mIoU (`74.46%` vs `71.91%` at `512x1024`), but static INT8 calibration exposed two deployment problems at `384x768`:
1. Accuracy dropped `-2.95%p` (`72.85% -> 69.90%`), failing the `<= 1.5%p` Gate D threshold.
2. CPU 4-thread latency remained `49.72 ms` (`2.23x` slower than `MobileNetV4-Medium` INT8 at `22.26 ms`).

`MobileNetV4-Medium` was the only candidate to pass both Gate D thresholds (`-0.76%p` drop, `1.71x` CPU speedup).

## 4. Why Direct Mixed-Precision PTQ Replaced Post-Hoc QAT

After domain generalization and `WiSE-FT` weight averaging (`alpha = 0.35`, `73.70%` FP32 `locked_eval`), running 12 epochs of post-hoc pre-folded QAT moved weights out of the averaged basin and dropped `locked_eval` mIoU to `69.69%` (`-4.02%p`).

Switching to **Direct Mixed-Precision Static PTQ** directly on `student-1profile-wiseft.pt` (64 mixed clean/adverse frames, `MinMax` calibration to stay under 16 GB host RAM, stem and final conv excluded from INT8) recovered **`+3.37%p`**, reaching **`73.06%` mIoU** (`-0.65%p`) and **`65.42%` safety** (`-0.37%p`) at `8.31 MiB` and `40.80 ms` (`512x1024` CPU 4T).

## 5. Calibration and Training-Free OOD

Fitting a single scalar temperature `T* = 0.88` on `validation` reduced `locked_eval` ECE by `78.5%` (`0.0130 -> 0.0028`) with zero accuracy loss and zero latency cost. Using the same calibrated softmax confidence (`1 - max p`), training-free MSP reached **`98.49%` AUROC** and **`5.50%` FPR@95** on SMIYC `RoadObstacle21` without training an extra OOD head or using outlier exposure data.
