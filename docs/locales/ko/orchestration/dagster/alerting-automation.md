---
title: "Dagster 경고 및 자동화"
---

# Dagster 경고 및 자동화

Dagster은 후크, 일정, 자동화 정책 및 외부 운영자를 통해 품질 정보를 표시 할 수 있습니다. Truthound의 Dagster 패키지는 페이로드 및 SLA 의미 체계를 안정적으로 유지하는 데 중점을두고 Dagster은 자동화 계층을 소유합니다.

## 대상 독자

- 플랫폼 팀 품질 실패를 운영 경고로 라우팅
- Dagster 자체에서 얼마나 많은 자동화가 발생해야하는지 결정하는 운영자
- 수동 재실행에서 자동화 중심 응답으로 전환하는 팀

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- Dagster에서 SLA 인식 품질 작업이 필요함
- 실패는 알림 또는 후속 작업을 트리거해야 합니다.
- 경고와 실패의 심각성에 대한 응답을 표준화하고 싶습니다.

## 사전 요구 사항

- `SLAResource` 또는 다른 품질 결과 평가 경로
- Dagster 작업, 일정 또는 자동화 규칙 배포
- 정의된 알림 또는 에스컬레이션 정책

## 최소 구성으로 시작하기

SLA 서페이스를 정책 경계로 사용합니다.

```python
from truthound_dagster import SLAConfig, SLAResource

sla = SLAResource(
    default_config=SLAConfig(max_failure_rate=0.05).to_dict()
)
```

풍부한 환경을 위해 SLA 리소스를 메트릭 또는 로깅 후크와 페어링합니다.

```python
from truthound_dagster import CompositeSLAHook, LoggingSLAHook, MetricsSLAHook

hooks = CompositeSLAHook(hooks=[LoggingSLAHook(), MetricsSLAHook()])
```

## 운영 환경 적용 방식

권장되는 자동화 분할:

| 관심 | 소유자 |
|--------|-------|
| 검증 실행 | Truthound 자원/op/자산 도우미 |
| 실행 오케스트레이션 | Dagster 작업 또는 자산 자동화 |
| 경고 라우팅 | SLA 후크와 조작자 툴링 |

체크리스트:

- 경고가 로그에만 표시되거나 알 수 있는지 여부를 정의합니다.
- 호출하기 전에 경로 고소음 검사
- 수정 작업을 기본 유효성 검사 작업과 분리

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 너무 많은 경고 | 낮은 값의 검사는 사고로 취급됩니다. | 경고 또는 메트릭 전용으로 다운그레이드 |
| 경고에 연산자 컨텍스트 없음 | 자동화는 검사 통행/실패만 읽습니다 | 데이터 세트 및 파티션 메타데이터 포함 |
| 치료 루프 | 불안정한 품질 작업을 다시 시작하는 자동화된 재실행 정책 | cap 재시도 및 수동 검토 게이트 유지 |

## 관련 페이지

- [Dagster 개요](index.md)
- [SLA와 훅](sla-hooks.md)
- [Dagster 작업 및 일정](jobs-schedules.md)
- [엔터프라이즈 알림](../enterprise/notifications.md)
