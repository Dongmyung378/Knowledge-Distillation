# 자율주행 세그멘테이션 지식 증류 (Driving Segmentation KD)

[English](README.md) | [실험 결과](docs/results.ko.md) | [아키텍처](docs/architecture.ko.md) | [설계와 의사결정](docs/methodology-and-decisions.ko.md) | [재현 가이드](docs/reproduction.ko.md)

![자율주행 세그멘테이션 지식 증류 요약 카드](assets/figures/kd-thumbnail.svg)

Cityscapes 19클래스(`512x1024`) 도심 주행 장면에서 3-교사 앙상블(`EoMT-L` + `OneFormer-Swin-L` + `SegFormer-B5`, 검증 상한 `90.34%`)을 정적 양자화 친화형 `MobileNetV4-Medium + SPPM` 경량 CNN(`7.94M` 파라미터, **`8.31 MiB`** ONNX INT8, CPU 4T **`40.8 ms`**)으로 증류한 프로젝트입니다.

## 핵심 설계와 검증 포인트

1. **16 GB RAM 제약 안의 3-교사 앙상블과 순수 KD 대 전체 파이프라인 분리 보고**: `EoMT-L`과 `OneFormer-Swin-L`을 확률 공간에서 순차 캐싱(`s4` 검증 `90.34%`, 안전 `84.83%`)하고 온라인 `SegFormer-B5`(`87.58%`)를 2샘플 마이크로배치로 결합했습니다. `512x1024` 동일 40에폭 통제 비교에서는 강한 지도학습 손실과 KD 정규화 특성상 전체 mIoU는 수렴 전(`70.45%` vs `70.88%`)이었고 순수 40에폭 KD 효과는 <strong>안전 6클래스(62.73% -> 63.61%, +0.88%p)와 확률 보정(ECE 0.0195 -> 0.0148)</strong>에 집중되었습니다. 이후 65에폭 도메인 일반화(`RCS / ClassMix / Copy-Paste`)와 `WiSE-FT`를 결합한 v5 전체 파이프라인은 40에폭 베이스라인(`71.22%`) 대비 <strong>+2.48%p</strong> (`95% CI [+1.77, +3.31]`, `p < 0.0001`) 상승했습니다. 동일 조건 순수 KD 단독 효과는 이전 v3/v4 통제 실험(`MobileNetV4-Medium` mIoU `+1.36%p`, 안전 `+2.35%p` / 3시드 `MobileNetV4-Small` 3/3 승, 안전 `+1.88%p`)에서 분리 검증했습니다.
2. **하드웨어 실측 기반 4-백본 선정 (Gate D)**: `HGNetV2-B2`는 `512x1024` FP32 검증 정확도(`74.46%`)가 더 높았지만 정적 INT8에서 `-2.95%p` 하락하고 CPU 지연이 `49.7 ms`(`2.23배` 느림)로 차단되었습니다. SE, LayerNorm, HardSwish가 0개인 `MobileNetV4-Medium + SPPM`만 손실(`-0.76%p`)과 CPU 가속(`1.71배`, `384x768 22.3 ms` = `44.9 FPS`) 기준을 모두 통과했습니다.
3. **사후 QAT 대비 Direct 혼합 정밀도 PTQ의 `+3.37%p` 우위**: 도메인 일반화와 `WiSE-FT` 병합(`alpha = 0.35`, FP32 `73.70%`) 뒤에 사후 QAT를 추가하자 병합 분지에서 이탈하며 `69.69%`(`-4.02%p`)로 하락했습니다. 대신 `WiSE-FT` 가중치에 첫 스템과 최종 헤드만 FP32로 남긴 Direct 혼합 정밀도 정적 PTQ(`MinMax`, 64장 clean/악천후 혼합 보정)를 적용해 **`73.06%` mIoU**(`-0.65%p`)와 **안전 `65.42%`**(`-0.37%p`)를 지켰습니다.
4. **추가 지연 없는 안전 신뢰성 검증**: 검증셋에서만 맞춘 온도 보정(`T* = 0.88`)으로 `locked_eval` ECE를 <strong>78.5%</strong> 줄였습니다(`0.0130 -> 0.0028`, mIoU 손실 `0.00%p`). 같은 보정 확률(MSP)만으로 별도 OOD 헤드 없이 실제 SMIYC `RoadObstacle21`에서 <strong>AUROC 98.49%</strong>, <strong>FPR@95 5.50%</strong>를 달성했고, KITTI 200장 제로샷은 <strong>57.63%</strong>(v4 대비 `+6.31%p`, 안전 `+12.22%p`)로 상승했습니다.

## 핵심 결과 (`locked_eval` 500장, SHA-256 동결)

| 평가 항목 | Flagship FP32 (`WiSE-FT`) | Direct Mixed-PTQ INT8 | 핵심 해석 |
| --- | ---: | ---: | --- |
| Cityscapes `512x1024` mIoU | **73.70%** | **73.06%** (`-0.65%p`) | 40ep 베이스라인(`71.22%`) 대비 전체 파이프라인 `+2.48%p` (`p < 0.0001`) |
| 안전 핵심 6클래스 mIoU | **65.79%** | **65.42%** (`-0.37%p`) | FP32가 v4 84.6M SegFormer-B5 교사(`65.57%`) 추월 |
| 모델 용량 및 CPU 4T p50 (`512x1024`) | `30.22 MiB` | **`8.31 MiB` / `40.8 ms`** | CPU `24.5 FPS`, 교사 대비 `38.9배` 용량 축소 |
| v4 동일 해상도 비교 (`384x768`) | **71.11%** (`+2.60%p`) | `68.56%` (`22.3 ms`, `44.9 FPS`) | 4-백본 중 Gate D 단독 통과 (`1.71배` 가속) |
| KITTI Semantics 제로샷 (`200`장) | **57.63%** (안전 `45.31%`) | | v4 대비 mIoU `+6.31%p`, 안전 `+12.22%p` |
| Cityscapes-C 15x5 (`100`장) | **미학습 11종 `50.16%`** / 전체 `48.55%` | | 안개 `71.16%`, 대비 `71.26%`, 서리 `66.22%` |
| 실제 SMIYC OOD 탐지 (MSP, `T=0.88`) | **AUROC 98.49%** (`RoadObstacle21`) | | `FPR@95 = 5.50%`, `RoadAnomaly21 = 76.87%` |
| 검증 전용 확률 보정 (`T*=0.88`) | **ECE `0.0130 -> 0.0028`** (`-78.5%`) | 보정 전 `0.0136` | mIoU 변화 `0.00%p`, `AURC = 0.0044` |

## 주요 그래프

| 4-백본 정적 INT8 파레토 (Gate D) | 성능 추이와 도메인 일반화 |
| :---: | :---: |
| ![4-백본 파레토](assets/figures/kd-v5-pareto-frontier.png) | ![성능 추이와 일반화](assets/figures/kd-v5-progression-and-dg.png) |

| 실제 SMIYC OOD와 확률 보정 | 19클래스 Locked Eval (FP32 대 Direct INT8) |
| :---: | :---: |
| ![OOD와 보정](assets/figures/kd-v5-ood-and-calibration.png) | ![19클래스 IoU](assets/figures/kd-v5-per-class.png) |

## 핵심 사용 기술

- **학습 및 증류**: Python, PyTorch (BF16), `timm`, Hugging Face Transformers
- **배포 및 검증**: ONNX, ONNX Runtime (QDQ INT8 / WebGPU FP16), NumPy, `unittest`

## 빠른 검증

데이터셋 다운로드나 재학습 없이 공개 [`v5.0-models`](https://github.com/Dongmyung378/Knowledge-Distillation/releases/tag/v5.0-models) ONNX 체크섬과 4스레드 CPU 속도를 바로 검증할 수 있습니다.

```bash
pip install -r requirements-l4.txt
python scripts/verify_release_models.py --release v5
python -m unittest discover -s tests -v
```

공개 릴리즈 파일 ([`v5.0-models`](https://github.com/Dongmyung378/Knowledge-Distillation/releases/tag/v5.0-models)):
- `v5-mobilenetv4-medium-wiseft-int8.onnx` (`8.31 MiB`, `locked_eval 73.06%`, `512x1024` CPU 4T `40.8 ms`)
- `v5-mobilenetv4-medium-wiseft-webgpu-fp16.onnx` (`15.17 MiB`, 브라우저 WebGPU용 FP16)
- `v5-mobilenetv4-medium-wiseft-fp32.onnx` (`30.22 MiB`, `locked_eval 73.70%`)
- `v5-hgnetv2-b2-int8.onnx` (`7.45 MiB`, Gate D 비교 참조 모델)

## 저장소 구성

```text
seg_kd/              핵심 패키지 (모델, 손실, 교사 캐시, 도메인 일반화, QAT, ONNX 내보내기, 평가)
configs/             L4 실험 설정 파일 (l4-plan-v5.json)
notebooks/           재현용 L4 노트북 (driving_seg_kd_l4.ipynb)
scripts/             릴리즈 검증, 한영 차트 생성, 노트북 빌더
reports/             동결된 v3, v4, v5 JSON 리포트 (final-summary.json, reports/v5/)
docs/                한영 기술 문서
tests/               22개 CPU 단위 및 파이프라인 스모크 테스트
```

## 라이선스

코드는 MIT 라이선스를 따릅니다. 사전학습 백본은 각 MIT / Apache-2.0 라이선스를 따르며, Cityscapes 파인튜닝 가중치는 Cityscapes 비상업적 학술 평가 약관이 적용됩니다.
