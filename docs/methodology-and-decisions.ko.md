# 설계와 의사결정

[English](methodology-and-decisions.md) | [README로 돌아가기](../README.ko.md)

L4 실제 학습과 양자화 내보내기 과정에서 발생한 문제와 실측 근거에 기반한 의사결정을 정리했습니다.

## 1. 데이터 분할과 사전 동결 원칙

- **시퀀스 그룹 분리 Cityscapes**: Hugging Face `Chris1/cityscapes` train(`2,975`장)을 18개 연속 시퀀스 그룹으로 나눠 `15`개(`2,480`장)를 학습, `3`개(`495`장)를 검증으로 분리했습니다. 공식 validation `500`장은 `locked_eval`로 끝까지 격리했습니다.
- **라벨 매핑 검증**: `Chris1/cityscapes` 원본 마스크는 `trainId`(`0..18`)가 아니라 `labelId`(`0..33`) 형식입니다. `map_mask_to_train_ids(..., label_format="label_id")` 변환을 적용하고 회귀 단위 테스트로 고정했습니다.
- **사전 동결**: `locked_eval` 추론 전 매니페스트, 설정, 체크포인트의 SHA-256을 `evaluation-freeze-v5.json`에 기록했습니다. 모든 모델 선택(Gate B/C/D, `WiSE-FT` alpha, 온도 `T*`)은 `validation`만 사용했습니다.

## 2. 증류 손실 튜닝

- **확률 공간 교사 블렌딩**: 마스크 트랜스포머 개별 로짓을 공간 Z-정규화한 뒤 더하면 클래스 스케일이 깨졌습니다. 확률로 변환해 가중 평균한 뒤 로그를 취하자 Gate B 검증 mIoU가 **`90.34%`**(안전 `84.83%`)로 정상화되었습니다.
- **PM-CWD-LS 손실 균형**: `T = 4.0`, `lambda_logit_kd = 1.0` 설정에서는 로짓 KD 항이 `~0.07`로 OHEM CE(`~1.0`)에 비해 너무 작았습니다. `T = 1.5`, `lambda_logit_kd = 4.0`으로 조정해 CE와 KD 기여도를 `1:1` 수준으로 맞췄습니다.
- **Stride-4 Lovasz-Softmax**: `512x1024` 전체 해상도 대신 `s4`(`128x256`)에서 정렬 계산을 수행해 손실 값은 동일하게 유지하면서(`0.9473` vs `0.9474`) VRAM을 `~3.5 GiB` 줄이고 속도를 `~18배` 개선했습니다.

## 3. `HGNetV2-B2` 대신 `MobileNetV4-Medium`을 채택한 이유

`HGNetV2-B2`는 `512x1024` FP32 검증 정확도(`74.46%` vs `71.91%`)가 더 높았지만, `384x768` 정적 INT8 평가에서 두 가지 배포 제약에 걸렸습니다.
1. 정적 INT8에서 `-2.95%p` 하락해(`72.85% -> 69.90%`) Gate D 기준(`<= 1.5%p`)을 넘었습니다.
2. CPU 4스레드 지연이 `49.72 ms`로 `MobileNetV4-Medium` INT8(`22.26 ms`)보다 `2.23배` 느렸습니다.

`MobileNetV4-Medium`은 정확도 보존(`-0.76%p`)과 CPU 가속(`1.71배`)을 모두 충족한 유일한 백본이었습니다.

## 4. 사후 QAT를 버리고 Direct 혼합 정밀도 PTQ를 선택한 이유

도메인 일반화 학습과 `WiSE-FT` 가중치 병합(`alpha = 0.35`, FP32 `73.70%`) 뒤에 12에폭 사후 QAT를 추가하자 병합 분지에서 이탈하며 `locked_eval`이 `69.69%`(`-4.02%p`)로 떨어졌습니다.

대신 `student-1profile-wiseft.pt`에 직접 **Direct 혼합 정밀도 정적 PTQ**(64장 clean/악천후 혼합 보정, 16 GB 호스트 RAM을 지키는 `MinMax` 보정, 첫 스템과 최종 헤드 FP32 유지)를 적용해 **`+3.37%p`를 복원**했습니다. 최종 INT8 모델은 **`8.31 MiB`**, **`73.06%` mIoU**(`-0.65%p`), **안전 `65.42%`**(`-0.37%p`), `512x1024` CPU 4T `40.80 ms`를 기록했습니다.

## 5. 확률 보정과 추가 헤드 없는 OOD 탐지

검증셋에서만 맞춘 단일 스칼라 온도 `T* = 0.88`로 `locked_eval` ECE를 `78.5%`(`0.0130 -> 0.0028`) 줄였습니다. 추가 연산이나 mIoU 손실이 전혀 없으며, 같은 보정 확률(`1 - max p`)을 쓴 MSP가 별도 OOD 학습 없이 실제 SMIYC `RoadObstacle21`에서 <strong>AUROC 98.49%</strong>, <strong>FPR@95 5.50%</strong>를 달성했습니다.
