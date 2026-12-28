# 아키텍처

[English](architecture.md) | [README로 돌아가기](../README.ko.md)

## 전체 파이프라인

```text
오프라인 stride-4 캐시 (EoMT-L + OneFormer-Swin-L, 검증 mIoU 90.34%)
                           +
온라인 교사 (SegFormer-B5, 84.61M, 검증 mIoU 87.58%, 2샘플 마이크로배치)
                           |
           확률 공간 로그-로짓 블렌딩 + MGD (s8 / s16 / s32)
                           v
   학생 모델: MobileNetV4-Medium + FPN-128 + SPPM (7.94M, 91 Conv, SE/LN 0개)
                           |
     Direct 혼합 정밀도 정적 INT8 (8.31 MiB) / WebGPU FP16 (15.17 MiB)
```

## 1. 3-교사 앙상블

- **오프라인 stride-4 캐시 (`seg_kd/teachers.py`)**: `EoMT-L`(`tue-mps/cityscapes_semantic_eomt_large_1024`)과 `OneFormer-Swin-L`(`shi-labs/oneformer_cityscapes_swin_large`)을 좌우 반전 TTA로 순차 추론하고 모델 사이에 GPU와 호스트 메모리를 해제해 16 GB RAM 안에서 캐싱을 완료합니다. 마스크 트랜스포머 출력을 확률로 변환해 가중 평균(`0.55 / 0.45`)한 뒤 FP16 `s4`(`128x256`) 로그-로짓으로 저장합니다.
- **온라인 교사 (`SegFormer-B5`)**: `512x1024`에서 6에폭 파인튜닝(`val mIoU 87.58%`) 후 학생 학습 중 `no_grad` + `bf16` 2샘플 마이크로배치로 실행해 피크 VRAM을 `16.2 GiB` 수준으로 유지합니다. 랜덤 크롭이나 ClassMix/Copy-Paste 상황의 최신 로짓과 MGD용 `s8 / s16 / s32` 피처를 제공합니다.

## 2. 양자화 친화형 학생 모델 (`MobileNetV4-Medium + SPPM`)

- **백본**: 4-백본 Gate D 비교(`HGNetV2-B2/B1/B0` 대비)에서 유일하게 통과한 `mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k`(`timm`)을 사용합니다.
- **디코더 (`seg_kd/models.py`)**: `fpn_dim = 128` 경량 FPN과 `SPPM` 컨텍스트 모듈을 결합했습니다. `SPPM`은 동적 `adaptive_avg_pool2d` 대신 전역 `mean`과 고정 커널 `avg_pool2d`(`2x2`, `4x4`)를 사용해 ONNX opset-17 변환 시 그래프 오류가 발생하지 않습니다.
- **양자화 사전 감사**: 내보내기 전 자동 검증을 수행합니다(`Conv 91개`, `SE 0개`, `Sigmoid 0개`, `LayerNorm 0개`, `HardSwish 0개`). 학습 전용 보조 헤드와 MixStyle은 추론 그래프에서 완전히 제거됩니다.

## 3. 배포 산출물 (`seg_kd/export.py`)

- **Direct 혼합 정밀도 정적 QDQ INT8 (`8.31 MiB`)**: 채널별 가중치 양자화와 64장 혼합 학습 프레임(`clean 75%`, `악천후 25%`) 기반 `MinMax` 활성화 보정을 적용했습니다. 민감도가 큰 첫 스템(`/student/encoder/conv_stem/Conv`)과 최종 헤드(`/student/decoder/fuse_head/fuse_head.2/Conv`) 두 레이어만 FP32로 유지합니다.
- **WebGPU FP16 (`15.17 MiB`)**: WiSE-FT FP32 ONNX에서 `onnxconverter_common`으로 변환하고 ONNX Runtime 검증을 마쳤습니다(`25 MiB` 정적 웹 배포 제한 충족).
