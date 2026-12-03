---
title: "스트리밍 검증"
---

# 스트리밍 검증

스트리밍 검증은 전체 입력을 하나의 데이터 세트로 처리하지 않고 일괄 또는 증분 덩어리로 데이터를 검증하는 기능을 인식하는 경로입니다.

## 사용 시점

다음 경우에 스트리밍 유효성 검사 사용:

- 데이터 추가Add data increment
- 메모리 압력은 열망하는 검증을 매력적이지 않게 만듭니다.
- 운영자는 초기 실패 또는 점진적 가시성을 원합니다.

## 기능 모델

모든 엔진이 스트리밍을 지원하는 것은 아닙니다. 특정 엔진을 중심으로 스트리밍 워크플로우를 설계하기 전에 기능을 확인하십시오.

```python
from common.engines import get_engine

engine = get_engine("truthound")
supports_streaming = engine.get_capabilities().supports_streaming
```

## 운영 패턴

- 원본을 먼저 정규화합니다.
- 각 청크 또는 배치 검증
- 빨리 실패할지 아니면 나중에 집계할지 결정
- 호스트 수준에서 메트릭 및 요약을 내보냅니다.

## 공유 된 지침

스트리밍은 다음과 함께 사용할 때 가장 잘 작동합니다.

- 결과 직렬화
- host-native 재시도 및 백오프
- 청크 실패 및 지연에 대한 명시적 관찰

## 관련 페이지

- [배치 처리](batch.md)
- [관측성과 복원력](../common/observability-resilience.md)
