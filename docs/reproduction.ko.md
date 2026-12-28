# 재현 가이드

[English](reproduction.md) | [README로 돌아가기](../README.ko.md)

## 1. 일반 CPU에서 공개 모델 즉시 검증 (약 2분)

GitHub Release `v5.0-models`의 ONNX 파일을 내려받아 [`reports/v5/release-models-v5.json`](../reports/v5/release-models-v5.json)과 SHA-256 해시를 대조하고 4스레드 CPU 추론 지연과 동결 요약 지표를 출력합니다.

```bash
git clone https://github.com/Dongmyung378/Knowledge-Distillation.git
cd Knowledge-Distillation
pip install -r requirements-l4.txt
python scripts/verify_release_models.py --release v5
```

이전 v3/v4 `384x768` 릴리즈 모델을 검증하려면 아래 명령을 사용합니다.

```bash
python scripts/verify_release_models.py --release v4
```

## 2. CPU 단위 및 파이프라인 스모크 테스트

```bash
python -m unittest discover -s tests -v
```

라벨 매핑, 확률 공간 교사 블렌딩, Presence-Masked CWD, BF16 환경 손실 유한성, ONNX 호환 `SPPM` 내보내기, Conv-BN 폴딩, WiSE-FT, 부트스트랩 신뢰구간, Cityscapes-C 15종 등 22개 테스트를 검증합니다.

## 3. L4 GPU 전체 재학습 (노트북)

NVIDIA L4 런타임(`VRAM 24 GiB`, `RAM 16 GiB 이상`, `작업 디스크 50 GiB 이상`)에서 [`notebooks/driving_seg_kd_l4.ipynb`](../notebooks/driving_seg_kd_l4.ipynb)을 열고 첫 셀의 실행 모드를 변경한 뒤 순서대로 실행합니다.

```python
RUN_MODE = "train_full"
```

노트북은 체크포인트 이어하기를 지원하며 아래 순서로 진행됩니다.
1. Cityscapes 그룹 분리 생성, dHash 누수 검사, KITTI Semantics 준비
2. 순차 오프라인 stride-4 캐시(`EoMT-L` + `OneFormer-Swin-L`) 및 온라인 `SegFormer-B5` 파인튜닝 (Gate B)
3. 40에폭 손실 비교 (Gate C) 및 4-백본 INT8 파레토 평가 (Gate D)
4. 65에폭 도메인 일반화 학습, `WiSE-FT` 가중치 병합, Direct 혼합 정밀도 INT8 및 WebGPU FP16 내보내기
5. 동결 `locked_eval`(`512x1024`, `384x768`), Paired Bootstrap 95% CI, 온도 보정, KITTI 제로샷, Cityscapes-C 15x5, SMIYC OOD 평가

## 4. 저장된 JSON 리포트에서 그래프 재생성

```bash
python scripts/generate_v5_figures.py
```

`reports/v5/v5-final-summary.json`과 `reports/final-summary.json`에서 Forest Green(`#2B4C27`) 4종 PNG 그래프와 한영 `1200x760` 요약 SVG를 재생성합니다.
