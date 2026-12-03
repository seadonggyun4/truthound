---
title: "라이프사이클 관리"
---

# 라이프사이클 관리

장기 오케스트레이션 호스트는 `check()` 통화 이상을 필요로 합니다. 엔진 계층에는 시작, 종료, 상태 확인 및 훅 기반 계측을 위한 수명 주기 도우미가 포함됩니다.

## 주요 구성 요소

- `ManagedEngineMixin`
- `EngineLifecycleManager`
- `EngineHealthChecker`
- `LoggingLifecycleHook` 및 `MetricsLifecycleHook`과 같은 수명주기 후크

## 이 문제 가 중요 할 때

라이프사이클 관리는 특히 중요합니다:

- Airflow 직원 및 센서
- Dagster 또는 Prefect 프로세스(재사용 가능한 리소스 또는 블록 포함)
- 여러 요청에서 엔진 인스턴스를 유지하는 서비스

## 기본 패턴

```python
from common.engines import EngineLifecycleManager, TruthoundEngine

engine = TruthoundEngine()
manager = EngineLifecycleManager(engine)
manager.start()
health = manager.health_check()
manager.stop()
```

## 운영 지침

- 가능한 경우 Context Manager 사용하기
- 정상 검증 출력과는 별도로 상태 확인을 유지
- 호스트가 사용하는 동일한 로깅 및 메트릭 시스템에 와이어 수명 주기 훅

## 관련 페이지

- [배치 처리](batch.md)
- [공유 런타임 개요](../common/index.md)
