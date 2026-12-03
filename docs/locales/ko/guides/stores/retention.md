# 보존 정책

자동 정리 및 보존 규칙을 통해 스토리지 수명 주기를 관리합니다.

## 개요

보존 정책은 다음을 기반으로 유효성 검사 결과를 유지하거나 삭제하는 규칙을 정의합니다.

- 시간 기반(Time-based)
- 항목 수(Number of Items)
- 크기(저장량)
- 상태 (검증 결과 상태)
- 메타 데이터 기반(Metadata-based)

## 빠른 시작

```python
from truthound.stores.retention.policies import (
    TimeBasedPolicy,
    CountBasedPolicy,
    CompositePolicy,
)
from truthound.stores.retention.base import PolicyMode

# Keep results for 30 days
time_policy = TimeBasedPolicy(max_age_days=30)

# Keep max 1000 results
count_policy = CountBasedPolicy(max_count=1000)

# Combine policies (must satisfy both)
policy = CompositePolicy(
    policies=[time_policy, count_policy],
    mode=PolicyMode.ALL,
)
```

## 정책 유형

### TimeBasedPolicy

지정된 나이보다 오래된 항목을 삭제합니다.

```python
from truthound.stores.retention.policies import TimeBasedPolicy
from truthound.stores.retention.base import RetentionAction

# Keep items for 30 days
policy = TimeBasedPolicy(max_age_days=30)

# Keep items for 72 hours
policy = TimeBasedPolicy(max_age_hours=72)

# Combined: 7 days, 12 hours
policy = TimeBasedPolicy(max_age_days=7, max_age_hours=12)

# Archive instead of delete
policy = TimeBasedPolicy(
    max_age_days=90,
    action=RetentionAction.ARCHIVE,
)
```

#### 매개변수

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `max_age_days` | `int` | `0` | 일 수로 최대 나이 |
| `max_age_hours` | `int` | `0` | 추가시간 |
| `max_age_minutes` | `int` | `0` | 추가 분 |
| `action` | `RetentionAction` | `DELETE` | 만료된 항목의 동작 |

### CountBasedPolicy

최대 수의 항목만 유지하십시오.

```python
from truthound.stores.retention.policies import CountBasedPolicy

# Keep max 1000 items globally
policy = CountBasedPolicy(max_count=1000)

# Keep max 100 items per data asset
policy = CountBasedPolicy(max_count=100, per_asset=True)
```

#### 매개변수

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `max_count` | `int` | required | 유지할 최대 항목 |
| `per_asset` | `bool` | `False` | 데이터 자산에 대한 제한 적용 |
| `action` | `RetentionAction` | `DELETE` | 초과 항목에 대한 작업 |

### SizeBasedPolicy

저장 용량 내에 항목을 보관합니다.

```python
from truthound.stores.retention.policies import SizeBasedPolicy

# Max 500 MB globally
policy = SizeBasedPolicy(max_size_mb=500)

# Max 10 GB per data asset
policy = SizeBasedPolicy(max_size_gb=10, per_asset=True)

# Max 1 GB + 500 MB = 1.5 GB
policy = SizeBasedPolicy(max_size_gb=1, max_size_mb=500)
```

#### 매개변수

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `max_size_bytes` | `int` | `0` | 바이트 단위의 최대 크기 |
| `max_size_kb` | `int` | `0` | 최대 크기(KB) |
| `max_size_mb` | `int` | `0` | 최대 크기(MB) |
| `max_size_gb` | `int` | `0` | 최대 크기(GB) |
| `per_asset` | `bool` | `False` | 데이터 자산에 대한 제한 적용 |
| `action` | `RetentionAction` | `DELETE` | 초과 항목에 대한 작업 |

### StatusBasedPolicy

유효성 검사 상태에 따라 다른 보존 규칙을 적용합니다.

```python
from truthound.stores.retention.policies import StatusBasedPolicy

# Delete failed results after 7 days
policy = StatusBasedPolicy(
    status="failure",
    max_age_days=7,
)

# Always delete error results
policy = StatusBasedPolicy(
    status="error",
    retain=False,
)

# Keep successful results
policy = StatusBasedPolicy(
    status="success",
    retain=True,
)
```

#### 매개변수

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `status` | `str` | required | 일치하는 상태 |
| `max_age_days` | `int \| None` | `None` | 일치하는 항목의 최대 나이 |
| `retain` | `bool` | `True` | 일치하는 항목을 유지할 지 여부입니다. |
| `action` | `RetentionAction` | `DELETE` | 보존되지 않은 항목 Non-Retained Items |

### TagBasedPolicy

항목 태그를 기반으로 유지를 적용합니다.

```python
from truthound.stores.retention.policies import TagBasedPolicy

# Keep items tagged as production
policy = TagBasedPolicy(required_tags={"env": "production"})

# Delete items tagged as temporary
policy = TagBasedPolicy(delete_tags={"type": "temp"})

# Keep if ANY required tag matches
policy = TagBasedPolicy(
    required_tags={"env": "production", "critical": "true"},
    any_match=True,
)
```

#### 매개변수

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `required_tags` | `dict[str, str] \| None` | `None` | # 꼭 지켜야 할 것들 |
| `delete_tags` | `dict[str, str] \| None` | `None` | 삭제를 트리거하는 태그 |
| `any_match` | `bool` | `False` | 태그 대 모든 태그 일치 |
| `action` | `RetentionAction` | `DELETE` | 보존되지 않은 항목 Non-Retained Items |

### CompositePolicy

여러 정책을 AND/OR 논리와 결합합니다.

```python
from truthound.stores.retention.policies import (
    TimeBasedPolicy,
    CountBasedPolicy,
    StatusBasedPolicy,
    CompositePolicy,
)
from truthound.stores.retention.base import PolicyMode

# AND: Keep if age < 30 days AND count < 1000
policy = CompositePolicy(
    policies=[
        TimeBasedPolicy(max_age_days=30),
        CountBasedPolicy(max_count=1000),
    ],
    mode=PolicyMode.ALL,  # All must agree
)

# OR: Keep if production OR age < 7 days
policy = CompositePolicy(
    policies=[
        TagBasedPolicy(required_tags={"env": "production"}),
        TimeBasedPolicy(max_age_days=7),
    ],
    mode=PolicyMode.ANY,  # Any can keep
)
```

### CustomPolicy

Callable 로 커스텀 리텐션 로직을 정의합니다.

```python
from truthound.stores.retention.policies import CustomPolicy
from truthound.stores.retention.base import ItemMetadata

def keep_weekday_only(item: ItemMetadata) -> bool:
    """Keep only items created on weekdays."""
    return item.created_at.weekday() < 5  # Mon-Fri

policy = CustomPolicy(
    predicate=keep_weekday_only,
    description="Keep items created on weekdays",
)

# With lambda
policy = CustomPolicy(
    predicate=lambda item: item.access_count > 10,
    description="Keep frequently accessed items",
)
```

## 보존 정책에 따른 작업

항목이 보존을 통과하지 못할 때 발생하는 일을 정의합니다.

```python
from truthound.stores.retention.base import RetentionAction

# Available actions
RetentionAction.DELETE      # Permanently delete
RetentionAction.ARCHIVE     # Move to archive storage
RetentionAction.COMPRESS    # Compress data
RetentionAction.TIER_DOWN   # Move to cheaper storage tier
```

## 설정

### RetentionConfig

```python
from truthound.stores.retention.base import (
    RetentionConfig,
    RetentionSchedule,
    PolicyMode,
    RetentionAction,
)

config = RetentionConfig(
    policies=[
        TimeBasedPolicy(max_age_days=30),
        CountBasedPolicy(max_count=1000),
    ],
    mode=PolicyMode.ALL,              # Combine mode
    default_action=RetentionAction.DELETE,
    schedule=RetentionSchedule(
        enabled=True,
        interval_hours=24,            # Run daily
        run_at_hour=2,                # At 2 AM
        run_on_days=[0, 1, 2, 3, 4],  # Mon-Fri
        max_duration_seconds=3600,    # Max 1 hour
        batch_size=100,               # Process 100 at a time
    ),
    dry_run=False,
    archive_store_name="archive",     # For ARCHIVE action
    preserve_latest=True,             # Always keep 1 per asset
    excluded_tags={"protected": "true"},
    excluded_assets=["critical_data"],
)
```

### 설정 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `policies` | `list[RetentionPolicy]` | `[]` | 적용할 정책 |
| `mode` | `PolicyMode` | `ALL` | 정책을 결합하는 방법 |
| `default_action` | `RetentionAction` | `DELETE` | 기본 정리 동작 |
| `schedule` | `RetentionSchedule` | (기본값) | 자동 정리 일정 |
| `dry_run` | `bool` | `False` | 보고서만, 삭제하지 않음 |
| `archive_store_name` | `str \| None` | `None` | 보관 저장소 이름 |
| `preserve_latest` | `bool` | `True` | 자산당 최소 1개 보유 |
| `excluded_tags` | `dict[str, str]` | `{}` | 그 외의 물품 |
| `excluded_assets` | `list[str]` | `[]` | 청소에서 면제되는 자산 |

## ItemMetadata

정책은 이 메타데이터 구조를 사용하여 항목을 평가합니다.

```python
from truthound.stores.retention.base import ItemMetadata
from datetime import datetime

metadata = ItemMetadata(
    item_id="run-123",
    data_asset="customers.csv",
    created_at=datetime(2024, 1, 1, 12, 0, 0),
    size_bytes=1024,
    status="success",
    tags={"env": "production"},
    access_count=10,
    last_accessed=datetime(2024, 1, 15, 8, 0, 0),
)
```

### ItemMetadata의 분야

| 필드 | 유형 | 설명 |
|-------|------|-------------|
| `item_id` | `str` | 고유 식별자 |
| `data_asset` | `str` | 관련 데이터 자산 |
| `created_at` | `datetime` | 생성 타임스탬프 |
| `size_bytes` | `int` | 바이트 단위 크기 |
| `status` | `str` | 검사 상태 |
| `tags` | `dict[str, str]` | 항목 태그 |
| `access_count` | `int` | 접근 횟수 |
| `last_accessed` | `datetime \| None` | 마지막 접속 시간 |

## RetentionResult

정리 작업은 결과 개체를 반환합니다.

```python
from truthound.stores.retention.base import RetentionResult

result = RetentionResult(
    start_time=datetime.now(),
    end_time=datetime.now(),
    items_scanned=1000,
    items_deleted=50,
    items_archived=10,
    items_compressed=0,
    items_tiered=0,
    items_preserved=940,
    items_excluded=20,
    bytes_freed=1024 * 1024,  # 1 MB
    errors=[],
    dry_run=False,
)

print(f"Scanned: {result.items_scanned}")
print(f"Deleted: {result.items_deleted}")
print(f"Duration: {result.duration_seconds}s")
print(f"Freed: {result.bytes_freed} bytes")
```

## 정책 평가

### PolicyEvaluator

항목의 여러 정책을 평가합니다.

```python
from truthound.stores.retention.base import PolicyEvaluator, PolicyMode

evaluator = PolicyEvaluator(
    policies=[
        TimeBasedPolicy(max_age_days=30),
        CountBasedPolicy(max_count=1000),
    ],
    mode=PolicyMode.ALL,
)

# Evaluate an item
should_retain, delete_policies = evaluator.evaluate(item_metadata)

if not should_retain:
    print(f"Delete due to: {[p.name for p in delete_policies]}")

# Get deletion priority (higher = delete first)
priority = evaluator.get_deletion_priority(item_metadata)

# Get earliest expiry time
expiry = evaluator.get_earliest_expiry(item_metadata)
```

## 배치 처리

정확한 평가를 위해 일부 정책은 배치 컨텍스트가 필요합니다.

```python
# CountBasedPolicy needs to see all items
policy = CountBasedPolicy(max_count=100, per_asset=True)

# Prepare batch context
items = [ItemMetadata(...) for ...]
policy.prepare_batch(items)

# Now evaluate individual items
for item in items:
    if policy.should_retain(item):
        print(f"Keep: {item.item_id}")
    else:
        print(f"Delete: {item.item_id}")
```

## 실제 의 예

### 개발 환경

```python
# Short retention for dev
config = RetentionConfig(
    policies=[
        TimeBasedPolicy(max_age_days=7),
        CountBasedPolicy(max_count=100, per_asset=True),
    ],
    mode=PolicyMode.ALL,
)
```

### 운영 환경

```python
# Longer retention, tiered by status
config = RetentionConfig(
    policies=[
        # Keep failures for 30 days
        StatusBasedPolicy(status="failure", max_age_days=30),
        # Keep successes for 90 days
        TimeBasedPolicy(max_age_days=90),
        # But limit total storage
        SizeBasedPolicy(max_size_gb=100),
    ],
    mode=PolicyMode.ALL,
    preserve_latest=True,
    excluded_tags={"audit": "true"},
)
```

### 규정 준수 유지

```python
# Keep for regulatory compliance
config = RetentionConfig(
    policies=[
        # 7 years for compliance
        TimeBasedPolicy(max_age_days=2555),  # ~7 years
        # But archive after 1 year
        TimeBasedPolicy(
            max_age_days=365,
            action=RetentionAction.ARCHIVE,
        ),
    ],
    mode=PolicyMode.ANY,
    excluded_assets=["compliance_critical"],
)
```

## 다음 단계

- [티어링](tiering.md) - 핫/따뜻한/콜드/아카이브 스토리지
- [버전 관리](versioning.md) - 버전 기록 관리
- [관측성](observability.md) - 감사, 지표, 추적
