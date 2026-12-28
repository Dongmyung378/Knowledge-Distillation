# Reproduction Guide

[한국어](reproduction.ko.md) | [Back to README](../README.md)

## 1. Verify Published Models on Any CPU (2 Minutes)

Downloads the `v5.0-models` ONNX files from GitHub Releases, verifies every SHA-256 hash against [`reports/v5/release-models-v5.json`](../reports/v5/release-models-v5.json), benchmarks 4-thread CPU latency, and prints the frozen v5 summary.

```bash
git clone https://github.com/Dongmyung378/Knowledge-Distillation.git
cd Knowledge-Distillation
pip install -r requirements-l4.txt
python scripts/verify_release_models.py --release v5
```

To verify the legacy v3/v4 `384x768` release artifacts:

```bash
python scripts/verify_release_models.py --release v4
```

## 2. Run CPU Unit and Pipeline Smoke Tests

```bash
python -m unittest discover -s tests -v
```

This runs all 22 tests covering label mapping, probability-space teacher blending, presence-masked CWD, OHEM/Lovasz/MGD finite gradients under BF16, ONNX-safe `SPPM` export, folded Conv-BN equivalence, WiSE-FT, bootstrap CI, and Cityscapes-C corruptions.

## 3. Full L4 GPU Reproduction (Notebook)

Open [`notebooks/driving_seg_kd_l4.ipynb`](../notebooks/driving_seg_kd_l4.ipynb) on an NVIDIA L4 runtime (`24 GiB VRAM`, `>= 16 GiB RAM`, `>= 50 GiB` working disk) and set:

```python
RUN_MODE = "train_full"
```

The notebook runs all stages sequentially with checkpoint resumption:
1. Cityscapes group-disjoint materialization + dHash check + KITTI Semantics download
2. Sequential offline stride-4 cache (`EoMT-L` + `OneFormer-Swin-L`) + online `SegFormer-B5` fine-tuning (Gate B)
3. 40-epoch loss ablation (Gate C) + 4-backbone Pareto INT8 evaluation (Gate D)
4. 65-epoch domain generalization + `WiSE-FT` alpha selection + Direct Mixed-PTQ INT8 / WebGPU FP16 export
5. Frozen `locked_eval` (`512x1024` and `384x768`), paired bootstrap 95% CI, validation temperature scaling, KITTI zero-shot, Cityscapes-C 15x5, and SMIYC OOD

## 4. Regenerate Figures from Stored Reports

```bash
python scripts/generate_v5_figures.py
```

Rebuilds all 4 Forest Green (`#2B4C27`) PNG charts and bilingual KO/EN `1200x760` summary SVGs directly from `reports/v5/v5-final-summary.json` and `reports/final-summary.json`.
