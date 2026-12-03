---
title: "Truthound 엔진"
---

# Truthound 엔진

`TruthoundEngine`은 오케스트레이션 스택의 기본 엔진입니다. 이 저장소에서 Truthound-first zero-config 동작을 원하는 팀에 가장 적합하며 나머지 어댑터 제품군과 가장 광범위하게 정렬됩니다.

## 사용 시점

`TruthoundEngine`을 사용할 때 :

- 기본 및 가장 잘 지원되는 경로를 원합니다.
- Truthound 3.x에 처음으로 온보딩 중입니다.
- 여러분은 제공된 어댑터에 일치하는 규칙 어휘와 런타임 의미론을 원합니다.

## 기본 패턴

```python
from common.engines import TruthoundEngine

with TruthoundEngine() as engine:
    result = engine.check(data, auto_schema=True)
```

## 주요 업무

- `check`: 규칙 실행 또는 자동 스키마 지원 유효성 검사
- `profile`: 모양과 품질 특성 검사
- `learn`: 데이터로부터 추론 규칙 또는 기준 기대치

## 왜 그것이 권장된 기본

- 공유 런타임 레이어와 가장 가까운 정렬
- 강력한 제로 설정 동작
- 저장소의 어댑터 예제 및 CI에서 최상의 범위
- Truthound을 기본 품질 시스템이 아닌 기본 품질 시스템으로 사용하는 팀에 자연스러운 적합
  오래된 투자를 위한 어댑터

## 운영 환경 적용 방식

- 빠른 온보딩 또는 탐색 흐름을 위해 `auto_schema=True` 사용
- 운영 계약이 있는 데이터 집합에 대해 학습된 규칙 또는 명시적인 규칙을 홍보
- 장기 운영 오케스트레이터에서 수명 주기 및 메트릭 훅 유지

## 실패 모드

- 실행 전 검사 실패는 일반적으로 엔진 버그가 아닌 런타임 호환성 문제를 의미합니다.
- 일관성 없는 소스 형태는 종종 데이터 소스 해석 또는 직렬화에 속하며,
  엔진 자체

## 관련 페이지

- [배치 처리](batch.md)
- [라이프사이클 관리](lifecycle.md)
