# 드리프트 및 이상 탐지 설정

이 페이지에서는 고급 드리프트, 변칙 및 스트리밍 워크플로에서 사용하는 구성 개체에 대해 설명합니다.

## 대상 독자

- 운영자는 결정론적 점검을 넘어 고급 품질 모니터링을 가능하게 합니다.
- 플랫폼별 드리프트 또는 변칙적 작업을 배선하는 관리자
- 오케스트레이션 호스트에 걸쳐 재사용 가능한 구성 객체 표준화

## `DriftConfig`

`DriftConfig`은 기준선이 현재 데이터 집합과 비교되는 방식을 제어합니다.

```python
from common.base import DriftConfig

config = DriftConfig(
    method="ks",
    columns=("revenue", "count"),
    threshold=0.05,
    min_severity="medium",
    timeout_seconds=60,
    extra={"n_permutations": 1000},
)
```

### 빌더 패턴

```python
config = DriftConfig()
config = config.with_method("psi")
config = config.with_columns(("revenue", "user_count"))
config = config.with_threshold(0.1)
```

## `AnomalyConfig`

`AnomalyConfig`은 이상 지향적 워크플로우를 위한 검출기 선택 및 민감도를 제어합니다.

```python
from common.base import AnomalyConfig

config = AnomalyConfig(
    detector="isolation_forest",
    columns=("amount",),
    contamination=0.05,
    threshold=None,
    timeout_seconds=120,
    extra={"n_estimators": 200},
)
```

### 빌더 패턴

```python
config = AnomalyConfig()
config = config.with_detector("lof")
config = config.with_columns(("amount", "frequency"))
config = config.with_contamination(0.03)
```

## `StreamConfig`

`StreamConfig`은 유효성 검사가 점진적으로 또는 청크로 발생할 때 사용됩니다.

```python
from common.base import StreamConfig

config = StreamConfig(
    batch_size=5000,
    max_batches=100,
    timeout_per_batch_seconds=30.0,
    fail_fast=True,
)
```

### 빌더 패턴

```python
config = StreamConfig()
config = config.with_batch_size(10000)
config = config.with_fail_fast(True)
```

## 플랫폼별 구성 표면

개별 어댑터는 플랫폼 네이티브 구성 유형을 공유 개념 위에 노출합니다.

| 플랫폼 | 드리프트 설정 | 이상 설정 |
|----------|--------------|----------------|
| Dagster | `DriftOpConfig` | `AnomalyOpConfig` |
| Prefect | `DriftTaskConfig` | `AnomalyTaskConfig` |
| Mage | `DriftBlockConfig` | `AnomalyBlockConfig` |
| Kestra | `DriftScriptConfig` | `AnomalyScriptConfig` |

## 운영 지침

- 한계점을 명시하고 문서화하십시오.
- 모델 설정뿐만 아니라, 모니터링 정책으로 변칙 설정을 취급
- 여러 파이프라인이 일관되게 동작해야 할 때 공유된 구성 빌더 선호

## 관련 페이지

- [드리프트 감지](../engines/drift-detection.md)
- [이상 탐지](../engines/anomaly-detection.md)
