---
title: "Mage 프로젝트 레이아웃"
---

# Mage 프로젝트 레이아웃

Truthound은 품질 블록이 관련 없는 변환 내에 익명의 도우미 호출이 아닌 Mage 파이프라인의 일류 단계로 처리될 때 가장 잘 작동합니다.

## 추천된 구조

```text
my_mage_project/
├── io_config.yaml
├── data_loaders/
├── transformers/
│   ├── validate_users.py
│   ├── profile_orders.py
│   └── learn_baseline.py
├── sensors/
│   └── quality_gate.py
└── custom/
    └── truthound_helpers.py
```

## 책임 분담

- Loader blocks: 데이터 세트를 가져오거나 읽기
- 변환 블록: Truthound 검사, 프로필 또는 스키마 학습 실행
- 센서/조건 블록: 다운스트림 작업이 계속되어야 하는지 결정
- 사용자 지정 도우미: 공유 블록 구성 팩토리 및 서식 도우미

## 이 레이아웃이 도움이 되는 이유

- 품질 로직은 Mage의 실행 그래프에서 볼 수 있습니다.
- 팀은 비즈니스 혁신과는 별도로 데이터 품질을 추론할 수 있습니다.
- 블록 레벨 경고 및 SLA 동작을 표준화하기가 쉬워집니다.

## 사용할 블록 유형

### 변환 블록

주요 작업에 사용할 수 있습니다 :

- `CheckTransformer`
- `ProfileTransformer`
- `LearnTransformer`

### 문 구획

당신이 통제의 흐름을 필요로 할 때 이것을 사용하십시오 :

- `DataQualitySensor`
- `QualityGateSensor`
- `DataQualityCondition`

## 운영 환경 적용 방식

Mage 운영 프로젝트:

- 하나의 공유 파일에 `CheckBlockConfig` 및 `SensorBlockConfig` 빌더를 재사용할 수 있도록 유지
- 블록 코드에서 하드코딩 자격 증명 또는 연결 문자열 피하기
- 블록 입력과 출력을 명시적으로 유지하므로 실행 이력을 쉽게 검사할 수 있습니다.

## 관련 페이지

- [`io_config.yaml`](io-config.md)
- [활용 예제](recipes.md)
- [문제 해결](troubleshooting.md)
