# 자율주행 세그멘테이션 지식 증류 (Driving Semantic Segmentation KD)

[English](README.md) | [실험 결과](docs/results.ko.md) | [아키텍처](docs/architecture.ko.md) | [설계와 의사결정](docs/methodology-and-decisions.ko.md) | [재현 가이드](docs/reproduction.ko.md)

![자율주행 세그멘테이션 지식 증류 요약 카드](assets/figures/kd-thumbnail.svg)

Cityscapes 19클래스(`512x1024`) 도심 주행 장면을 대상으로 한 이종 아키텍처 지식 증류 프로젝트입니다. 3-교사 앙상블(`EoMT-L` + `OneFormer-Swin-L` + `SegFormer-B5`)의 지식을 SE, LayerNorm, HardSwish가 전혀 없는 정적 양자화 친화형 `MobileNetV4-Medium + SPPM` 경량 CNN(`7.94M` 파라미터, `8.31 MiB` ONNX INT8)으로 증류했습니다.

## 핵심 결과

모든 대표 수치는 SHA-256으로 사전 동결된 Cityscapes `locked_eval`(`500`장, `512x1024`) 1회 평가와 공개 외부 벤치마크 결과입니다.

| 항목 | Flagship FP32 (`WiSE-FT`) | Direct Mixed-PTQ INT8 | 비고 |
| --- | ---: | ---: | --- |
| Cityscapes `locked_eval` mIoU (`512x1024`) | **73.70%** | **73.06%** (`-0.65%p`) | `71.22%` 베이스라인 대비 `+2.48%p` (`p < 0.0001`) |
| 안전 핵심 6클래스 mIoU | **65.79%** | **65.42%** (`-0.37%p`) | v4 84.6M SegFormer-B5 교사(`65.57%`) 추월 |
| 모델 용량 및 CPU 4T p50 (`512x1024`) | `30.22 MiB` | **`8.31 MiB` / `40.8 ms`** | CPU `24.5 FPS`, 교사 대비 `38.9배` 축소 |
| v4 동일 해상도 비교 (`384x768`) | **71.11%** (`+2.60%p`) | `68.56%` (`22.3 ms`, `44.9 FPS`) | 4-백본 중 Gate D 단독 통과 (`1.71배` 가속) |
| KITTI Semantics 제로샷 (`200`장) | **57.63%** (안전 `45.31%`) | | v4 대비 mIoU `+6.31%p`, 안전 `+12.22%p` |
| Cityscapes-C 15x5 (`100`장) | **미학습 11종 `50.16%`** / 전체 `48.55%` | | 안개 `71.16%`, 대비 `71.26%`, 서리 `66.22%` |
| SMIYC OOD 이상 탐지 (MSP, `T=0.88`) | **AUROC 98.49%** (`RoadObstacle21`) | | `FPR@95 = 5.50%`, `RoadAnomaly21 = 76.87%` |
| 검증 전용 온도 보정 (`T*=0.88`) | **ECE `0.0130 -> 0.0028`** (`-78.5%`) | 보정 전 `0.0136` | mIoU 손실 `0.00%p`, `AURC = 0.0044` |

## 주요 그래프

| 4-백본 정적 INT8 파레토 선정 (Gate D) | 성능 추이와 도메인 일반화 |
| :---: | :---: |
| ![4-백본 파레토](assets/figures/kd-v5-pareto-frontier.png) | ![성능 추이와 일반화](assets/figures/kd-v5-progression-and-dg.png) |

| SMIYC OOD 탐지와 확률 보정 | 19클래스 Locked Eval (FP32 vs Direct INT8) |
| :---: | :---: |
| ![OOD와 보정](assets/figures/kd-v5-ood-and-calibration.png) | ![19클래스 IoU](assets/figures/kd-v5-per-class.png) |

## 실제로 효과가 있었던 선택과 버린 선택

- **확률 공간 3-교사 앙상블**: 오프라인 `EoMT-L + OneFormer-Swin-L` stride-4 캐시(`90.34%` val mIoU, 안전 `84.83%`)와 온라인 `SegFormer-B5`(`87.58%`)를 확률 공간에서 결합해 16 GB 호스트 RAM 한계 안에서 높은 교사 상한을 확보했습니다.
- **Presence-Masked 로짓 표준화 CWD + MGD + Lovasz**: 이미지에 없는 희소 클래스의 노이즈를 마스킹하고 OHEM CE, stride-4 Lovasz-Softmax, 경계 손실, MGD를 조합해 베이스라인 대비 `+2.48%p` (`95% CI [+1.77, +3.31]`, `p < 0.0001`) 상승을 확인했습니다.
- **4-백본 Gate D 실측 검증**: `HGNetV2-B2`는 `512x1024` FP32 검증 정확도(`74.46%`)는 높았지만, 정적 INT8에서 `-2.95%p` 하락하고 CPU 지연이 `49.7 ms`(`2.23배` 느림)로 차단되었습니다. `MobileNetV4-Medium`만 정확도 손실(`-0.76%p`)과 CPU 가속(`1.71배`, `22.3 ms`) 기준을 모두 통과했습니다.
- **Direct Mixed-Precision PTQ가 사후 QAT를 압도**: `WiSE-FT`로 병합한 체크포인트에 사후 QAT를 추가 학습하자 병합 분지가 흔들리며 `69.69%`(`-4.02%p`)로 하락했습니다. 반면 `WiSE-FT` 가중치에 직접 혼합 정밀도 정적 PTQ(stem과 최종 head만 FP32 유지, 64장 clean/악천후 혼합 보정)를 적용하자 **`73.06%` mIoU**(`-0.65%p`), **안전 `65.42%`**(`-0.37%p`)를 지켰습니다.

## 빠른 검증

데이터셋 다운로드나 재학습 없이 공개된 `v5.0-models` ONNX 모델의 SHA-256 해시와 CPU 추론 속도를 바로 검증할 수 있습니다.

```bash
pip install -r requirements-l4.txt
python scripts/verify_release_models.py --release v5
python -m unittest discover -s tests -v
```

공개 릴리즈 파일 ([`v5.0-models`](https://github.com/Dongmyung378/Knowledge-Distillation/releases/tag/v5.0-models)):
- `v5-mobilenetv4-medium-wiseft-int8.onnx` (`8.31 MiB`, `locked_eval 73.06%`, `512x1024` CPU 4T `40.8 ms`)
- `v5-mobilenetv4-medium-wiseft-webgpu-fp16.onnx` (`15.17 MiB`, 브라우저 WebGPU용 FP16)
- `v5-mobilenetv4-medium-wiseft-fp32.onnx` (`30.22 MiB`, `locked_eval 73.70%`)
- `v5-hgnetv2-b2-int8.onnx` (`7.45 MiB`, 파레토 비교 참조 모델)

## 저장소 구성

```text
seg_kd/              핵심 패키지 (모델, 손실, 교사 캐시, 도메인 일반화, QAT, ONNX 내보내기, 평가)
configs/             L4 실험 설정 파일 (l4-plan-v5.json)
notebooks/           재현용 L4 노트북 (driving_seg_kd_l4.ipynb)
scripts/             릴리즈 검증, 그래프 생성, 노트북 빌더, 학습 실행 스크립트
reports/             동결된 v3, v4, v5 실험 JSON 리포트 (final-summary.json, reports/v5/)
docs/                한영 기술 문서
tests/               22개 CPU 단위 및 파이프라인 스모크 테스트
```

## 라이선스

코드는 MIT 라이선스를 따릅니다. 사전학습 백본은 각 MIT / Apache-2.0 라이선스를 따르며, Cityscapes 파인튜닝 가중치는 Cityscapes 비상업적 학술 평가 약관이 적용됩니다.
