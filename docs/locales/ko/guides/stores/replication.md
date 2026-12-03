# 교차 지역 복제

고가용성 및 재해 복구를 위해 여러 스토리지 백엔드에 걸쳐 유효성 검사 결과를 복제합니다.

## 개요

복제 모듈은 다음을 제공합니다.

- **다중 지역 복제** - 지리적 지역에 걸쳐 데이터 동기화
- **다중 모드** - 동기화, 비동기 및 반동기 복제
- **환경 설정 읽기** - 최적의 복제본을 읽는 루트
- **분쟁 해결** - 동시 쓰기 처리
- **건강 모니터링** - 복제 상태 및 지연 추적
- **자동 장애 조치** - 실패시 건강한 복제본으로 전환

## 복제 모드

```python
from truthound.stores.replication.base import ReplicationMode

ReplicationMode.SYNC       # Wait for all replicas
ReplicationMode.ASYNC      # Fire and forget
ReplicationMode.SEMI_SYNC  # Wait for at least N replicas
```

| 모드 | 일관성 | 지연 시간 | 사용 사례 |
|------|-------------|---------|----------|
| `SYNC` | 강한 | 높음 | 중요한 데이터 |
| `ASYNC` | 이벤트 | 낮음 | 높은 처리량 |
| `SEMI_SYNC` | 경계 | 중간 | 균형 |

## 빠른 시작

```python
from truthound.stores import get_store
from truthound.stores.replication.base import (
    ReplicationConfig,
    ReplicationMode,
    ReplicaTarget,
)

# Create primary and replica stores
primary = get_store("s3", bucket="primary-bucket", region="us-east-1")
replica1 = get_store("s3", bucket="replica-bucket", region="us-west-2")
replica2 = get_store("s3", bucket="replica-bucket", region="eu-west-1")

# Configure replication
config = ReplicationConfig(
    mode=ReplicationMode.ASYNC,
    targets=[
        ReplicaTarget(
            name="us-west-2",
            store=replica1,
            region="us-west-2",
            priority=1,
        ),
        ReplicaTarget(
            name="eu-west-1",
            store=replica2,
            region="eu-west-1",
            priority=2,
        ),
    ],
)
```

## ReplicaTarget

각 복제 대상을 정의합니다.

```python
from truthound.stores.replication.base import ReplicaTarget, ReplicaHealth

target = ReplicaTarget(
    name="us-west-2",                  # Unique name
    store=replica_store,               # Store backend
    region="us-west-2",                # Geographic region
    priority=1,                        # Failover priority (lower = higher)
    is_read_replica=False,             # Read-only replica
    sync_timeout_seconds=30.0,         # Sync operation timeout
    max_retry_attempts=3,              # Max retries on failure
    retry_delay_seconds=1.0,           # Base delay between retries
    health=ReplicaHealth.UNKNOWN,      # Initial health status
)
```

### ReplicaTarget의 분야

| 필드 | 유형 | 기본값 | 설명 |
|-------|------|---------|-------------|
| `name` | `str` | required | 고유한 복제 이름 |
| `store` | `ValidationStore` | required | 저장소 백엔드 |
| `region` | `str` | required | 지리학적 |
| `priority` | `int` | `1` | 장애 조치 우선 순위 |
| `is_read_replica` | `bool` | `False` | 읽기 전용 복제본 |
| `sync_timeout_seconds` | `float` | `30.0` | 동기화 시간 제한 |
| `max_retry_attempts` | `int` | `3` | Max 재시도 시도 |
| `retry_delay_seconds` | `float` | `1.0` | 지연 시간 다시 시도 |

### 복제 건강 관리

```python
# Mark health status
target.mark_healthy()
target.mark_degraded(lag_ms=5000)
target.mark_unhealthy()
target.mark_syncing()

# Pause/resume replication
target.pause()
target.resume()
```

## 설정

### ReplicationConfig

```python
from truthound.stores.replication.base import (
    ReplicationConfig,
    ReplicationMode,
    ReadPreference,
    ConflictResolution,
)

config = ReplicationConfig(
    mode=ReplicationMode.SEMI_SYNC,
    targets=[...],
    read_preference=ReadPreference.NEAREST,
    conflict_resolution=ConflictResolution.LAST_WRITE_WINS,
    min_sync_replicas=1,               # For semi-sync mode
    enable_health_checks=True,
    health_check_interval_seconds=30.0,
    max_replication_lag_ms=5000.0,
    enable_failover=True,
    enable_metrics=True,
)

# Validate configuration
config.validate()
```

### 설정 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `mode` | `ReplicationMode` | `ASYNC` | 복제 모드 |
| `targets` | `list[ReplicaTarget]` | `[]` | 복제 대상 |
| `read_preference` | `ReadPreference` | `PRIMARY` | 읽기 라우팅 |
| `conflict_resolution` | `ConflictResolution` | `LAST_WRITE_WINS` | 분쟁 전략 |
| `min_sync_replicas` | `int` | `1` | 세미 싱크를 위한 최소 복제본 |
| `enable_health_checks` | `bool` | `True` | 상태 모니터링 활성화 |
| `health_check_interval_seconds` | `float` | `30.0` | 건강 상태 점검 주기 |
| `max_replication_lag_ms` | `float` | `5000.0` | 최대 허용 지연 |
| `enable_failover` | `bool` | `True` | 자동 장애 조치 활성화 |
| `enable_metrics` | `bool` | `True` | 측정 항목 수집 |

## 읽기 설정

읽기가 라우팅되는 위치 제어:

```python
from truthound.stores.replication.base import ReadPreference

ReadPreference.PRIMARY     # Always read from primary
ReadPreference.SECONDARY   # Prefer secondary replicas
ReadPreference.NEAREST     # Read from nearest replica
ReadPreference.ANY         # Read from any available
```

| 환경 설정 | 일관성 | 지연 시간 | 사용 사례 |
|------------|-------------|---------|----------|
| `PRIMARY` | 강한 | 더 높은 | 중요한 읽기 |
| `SECONDARY` | 이벤트 | 아래쪽 | 크기 조정 읽기 |
| `NEAREST` | 이벤트 | 가장 낮음 | 지오 배포 |
| `ANY` | 이벤트 | 변수 | 고가용성 |

## 분쟁 해결

동시 처리는 여러 영역에 기록합니다:

```python
from truthound.stores.replication.base import ConflictResolution

ConflictResolution.LAST_WRITE_WINS   # Most recent write wins
ConflictResolution.FIRST_WRITE_WINS  # First write wins
ConflictResolution.PRIMARY_WINS      # Primary always wins
ConflictResolution.MERGE             # Custom merge logic
ConflictResolution.MANUAL            # Require manual resolution
```

## 건강 상태

```python
from truthound.stores.replication.base import ReplicaHealth, ReplicaState

# Health status
ReplicaHealth.HEALTHY     # Up and synchronized
ReplicaHealth.DEGRADED    # Up but lagging
ReplicaHealth.UNHEALTHY   # Down or unreachable
ReplicaHealth.UNKNOWN     # Status unknown

# Replica state
ReplicaState.ACTIVE       # Actively receiving writes
ReplicaState.PAUSED       # Temporarily paused
ReplicaState.SYNCING      # Catching up after failure
ReplicaState.FAILED       # Replication failed
ReplicaState.REMOVED      # Removed from replication
```

## 복제 메트릭

복제 성능 추적:

```python
from truthound.stores.replication.base import ReplicationMetrics

metrics = ReplicationMetrics()

# Record operations
metrics.record_primary_write()
metrics.record_replication_success("us-west-2", time_ms=50.0)
metrics.record_replication_failure("eu-west-1")
metrics.record_conflict(resolved=True)
metrics.record_failover()
metrics.update_lag("us-west-2", lag_ms=100.0)

# Get statistics
print(f"Primary writes: {metrics.writes_to_primary}")
print(f"Replicated: {metrics.writes_replicated}")
print(f"Failed: {metrics.writes_failed}")
print(f"Conflicts: {metrics.conflicts_detected}")
print(f"Failovers: {metrics.failovers}")

# Success rate per replica
rate = metrics.get_replica_success_rate("us-west-2")
print(f"US-West-2 success rate: {rate:.1f}%")

# Average replication time
avg_time = metrics.get_average_replication_time()
print(f"Avg replication time: {avg_time:.2f}ms")

# Full metrics dict
metrics_dict = metrics.to_dict()
```

### ReplicationMetrics의 분야

| 필드 | 설명 |
|-------|-------------|
| `writes_to_primary` | 전체 글 목록 |
| `writes_replicated` | 복제 성공 |
| `writes_failed` | 실패한 복제 |
| `conflicts_detected` | 충돌 횟수 |
| `conflicts_resolved` | 해결된 분쟁 |
| `failovers` | 장애 조치 횟수 |
| `current_lag_ms` | 복제 당 현재 지연 |

## 실제 의 예

### 멀티 지역 HA 설정

```python
config = ReplicationConfig(
    mode=ReplicationMode.SEMI_SYNC,
    min_sync_replicas=1,  # At least 1 replica must ack
    targets=[
        ReplicaTarget(
            name="us-west-2",
            store=get_store("s3", bucket="bucket-west", region="us-west-2"),
            region="us-west-2",
            priority=1,
        ),
        ReplicaTarget(
            name="eu-west-1",
            store=get_store("s3", bucket="bucket-eu", region="eu-west-1"),
            region="eu-west-1",
            priority=2,
        ),
    ],
    read_preference=ReadPreference.NEAREST,
    enable_failover=True,
    max_replication_lag_ms=5000.0,
)
```

### 크기 조정 읽기

```python
config = ReplicationConfig(
    mode=ReplicationMode.ASYNC,
    targets=[
        ReplicaTarget(
            name="read-replica-1",
            store=read_store_1,
            region="us-east-1",
            is_read_replica=True,
        ),
        ReplicaTarget(
            name="read-replica-2",
            store=read_store_2,
            region="us-east-1",
            is_read_replica=True,
        ),
    ],
    read_preference=ReadPreference.SECONDARY,
)
```

### 재해 복구

```python
config = ReplicationConfig(
    mode=ReplicationMode.SYNC,  # Strong consistency
    targets=[
        ReplicaTarget(
            name="dr-site",
            store=dr_store,
            region="us-west-2",
            priority=1,
            sync_timeout_seconds=60.0,
            max_retry_attempts=5,
        ),
    ],
    conflict_resolution=ConflictResolution.PRIMARY_WINS,
    enable_health_checks=True,
    health_check_interval_seconds=10.0,
)
```

## 권장 사항

### 동기화 모드

- 강력한 일관성을 요구하는 중요한 데이터에 사용
- 보장된 내구성을 위한 더 높은 잠복을 받아들이십시오
- 복제 건강을 면밀히 모니터링

### 비동기 모드

- 높은 처리량 시나리오에 사용
- 최종 일관성을 수락
- 복제 지연 모니터링

### 세미싱크 모드

- 일관성과 지연 시간 간의 균형
- `min_sync_replicas`은 내구성 요구 사항에 따라 설정
- 최소 2개의 replica를 사용

### 건강 모니터링

```python
# Check health before operations
for target in config.targets:
    if target.health == ReplicaHealth.UNHEALTHY:
        # Alert or take action
        pass

# Monitor lag
for target in config.targets:
    if target.replication_lag_ms > config.max_replication_lag_ms:
        target.mark_degraded(target.replication_lag_ms)
```

## 다음 단계

- [관측성](observability.md) - 감사, 지표, 추적
- [캐싱](caching.md) - 인메모리 캐싱 레이어
- [티어링](tiering.md) - 핫/따뜻한/콜드/아카이브 스토리지


## 실패와 종료 계약

동기·준동기 저장이 실패해 `StoreWriteError`이 발생하더라도 기본 저장소에는 이미 쓰기가 완료됐을 수 있습니다. 결과를 확인한 뒤 재시도하세요. 이벤트 루프 안에서는 `save_async`을 호출합니다. 동기 `save`는 기본 저장소에 쓰기 전에 이 사용 방식을 거부합니다. `flush` 및 `stop`는 인스턴스가 소유한 비동기 태스크와 대기 중인 쓰기를 처리합니다. 복제본 실패는 카운터에 기록되며 대기열은 영속화되지 않습니다. 배치 또는 전체 동기화 실패 시 `success=False`를 보존하고, 전체 동기화에 실패한 대상은 비정상으로 표시합니다. 선택적으로 신뢰된 `set_io_guard(callback)`을 설정하면 백그라운드 읽기·쓰기를 포함한 기본 저장소와 복제본의 입출력 직전에 검사합니다. 콜백은 직렬화하지 않습니다. [MCP 스토어 계약](../mcp.md#native-execution-engines-and-general-stores)은 고정 별칭과 작업별 명시적 승인을 통해 이 네이티브 기능을 제공합니다.


네이티브 복제 모니터는 동기·비동기 이벤트 handler를 등록 순서대로 기다리며 하나가 실패해도 나머지를 호출합니다. 직접 호출은 ExceptionGroup을 발생시키고 백그라운드 순회는 실패를 기록하며 같은 상태 전환의 callback을 자동 재시도하지 않습니다. 상태 검사 실패는 해당 복제본을 unhealthy로 표시하고 설정 간격과 다른 복제본 검사를 유지합니다. get_health_summary()는 running, 누적 monitor_failures/handler_failures와 최근 100개의 단계·복제본·handler 인덱스·시각을 제공하며 예외 본문은 포함하지 않습니다. stop()은 소유한 작업을 취소하고 종료를 기다립니다. MCP replication_stats는 비공개 이름 대신 공개 replica alias로 제한된 오류 기록을 반환합니다. 간격과 지연 한도는 유한 값이어야 합니다.
