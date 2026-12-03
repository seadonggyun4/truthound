---
title: "Prefect의 SLA와 훅"
---

# Prefect의 SLA와 훅

Prefect 배포에는 종종 다른 호스트와 동일한 운영 가드 레일이 필요합니다. 통과율 임계값, 실행 시간 기대치, 품질이 정책 외부로 이동할 때 명확한 에스컬레이션 경로가 필요합니다.

## 주요 유형

| 유형 | 목적 |
|------|---------|
| `SLAConfig` | 임계값 설정 |
| `SLABlock` | 지속적인 SLA 구성 |
| `SLAMonitor` | evaluation |
| `LoggingSLAHook`, `MetricsSLAHook`, `CompositeSLAHook` | 응답 및 텔레메트리 |

## SLABlock을 사용할 때

SLA 정책을 저장하고 한 흐름 정의와 독립적으로 재사용해야 하는 경우 `SLABlock`을 사용합니다.

## 추천 패턴

- 검증은 작업 또는 흐름에 유지됩니다.
- SLA 정책은 구성 또는 저장된 블록에 존재합니다.
- 훅은 로깅, 메트릭 또는 알림 부작용을 처리합니다.

## 함께 읽을 문서

- [블록](blocks.md)
- [배포 패턴](deployment-patterns.md)
