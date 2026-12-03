# 스토리지 계층화

Hot, Warm, Cold 및 Archive 스토리지 계층에서 데이터를 관리합니다.

## 개요

스토리지 계층화는 액세스 패턴, 나이 또는 크기에 따라 서로 다른 스토리지 백엔드 간에 데이터를 자동으로 마이그레이션합니다. 이렇게 하면 자주 액세스되는 데이터를 빠른 스토리지에 보관하고 이전 데이터를 더 저렴한 스토리지로 이동하여 비용을 최적화할 수 있습니다.

## 티어 유형

```python
from truthound.stores.tiering.base import TierType

TierType.HOT      # Frequently accessed, fast, expensive
TierType.WARM     # Occasionally accessed, moderate speed/cost
TierType.COLD     # Rarely accessed, slow, cheap
TierType.ARCHIVE  # Very rarely accessed, very slow, cheapest
```

## 빠른 시작

```python
from truthound.stores import get_store
from truthound.stores.tiering.base import StorageTier, TierType, TieringConfig
from truthound.stores.tiering.policies import AgeBasedTierPolicy

# Create tier backends
hot_store = get_store("filesystem", base_path=".truthound/hot")
warm_store = get_store("s3", bucket="my-bucket", prefix="warm/")
cold_store = get_store("s3", bucket="archive-bucket", prefix="cold/")

# Define tiers
tiers = [
    StorageTier(
        name="hot",
        store=hot_store,
        tier_type=TierType.HOT,
        priority=1,
    ),
    StorageTier(
        name="warm",
        store=warm_store,
        tier_type=TierType.WARM,
        priority=2,
    ),
    StorageTier(
        name="cold",
        store=cold_store,
        tier_type=TierType.COLD,
        priority=3,
    ),
]

# Define migration policies
config = TieringConfig(
    policies=[
        AgeBasedTierPolicy("hot", "warm", after_days=7),
        AgeBasedTierPolicy("warm", "cold", after_days=30),
    ],
    default_tier="hot",
)
```

## 계층 정책

### AgeBasedTierPolicy

나이대를 바탕으로 한 아이템입니다.

```python
from truthound.stores.tiering.policies import AgeBasedTierPolicy
from truthound.stores.tiering.base import MigrationDirection

# Move to warm after 7 days
policy = AgeBasedTierPolicy(
    from_tier="hot",
    to_tier="warm",
    after_days=7,
)

# Move to cold after 30 days
policy = AgeBasedTierPolicy(
    from_tier="warm",
    to_tier="cold",
    after_days=30,
)

# Combined: 1 day 12 hours
policy = AgeBasedTierPolicy(
    from_tier="hot",
    to_tier="warm",
    after_days=1,
    after_hours=12,
)
```

#### 매개변수

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `from_tier` | `str` | required | 소스 계층 이름 |
| `to_tier` | `str` | required | 대상 계층 이름 |
| `after_days` | `int` | `0` | 이전일 전 |
| `after_hours` | `int` | `0` | 추가시간 |
| `direction` | `MigrationDirection` | `DEMOTE` | 마이그레이션 방향 |

### AccessBasedTierPolicy

액세스 패턴을 기반으로 마이그레이션합니다.

```python
from truthound.stores.tiering.policies import AccessBasedTierPolicy
from truthound.stores.tiering.base import MigrationDirection

# Demote items not accessed in 30 days
policy = AccessBasedTierPolicy(
    from_tier="hot",
    to_tier="warm",
    inactive_days=30,
)

# Promote frequently accessed items
policy = AccessBasedTierPolicy(
    from_tier="warm",
    to_tier="hot",
    min_access_count=100,
    access_window_days=7,
    direction=MigrationDirection.PROMOTE,
)
```

#### 매개변수

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `from_tier` | `str` | required | 소스 계층 이름 |
| `to_tier` | `str` | required | 대상 계층 이름 |
| `inactive_days` | `int \| None` | `None` | Demotion에 대한 액세스 권한이없는 일 |
| `min_access_count` | `int \| None` | `None` | 승진을 위해 필요한 |
| `access_window_days` | `int` | `7` | 접근 횟수를 계산하는 창 |
| `direction` | `MigrationDirection` | `DEMOTE` | 마이그레이션 방향 |

### SizeBasedTierPolicy

아이템 크기 또는 계층 용량에 따라 마이그레이션.

```python
from truthound.stores.tiering.policies import SizeBasedTierPolicy

# Move large items (>100MB) to cold storage
policy = SizeBasedTierPolicy(
    from_tier="hot",
    to_tier="cold",
    min_size_mb=100,
)

# Limit hot tier to 10GB total
policy = SizeBasedTierPolicy(
    from_tier="hot",
    to_tier="warm",
    tier_max_size_gb=10,
)
```

#### 매개변수

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `from_tier` | `str` | required | 소스 계층 이름 |
| `to_tier` | `str` | required | 대상 계층 이름 |
| `min_size_bytes` | `int` | `0` | 바이트 단위의 최소 항목 크기 |
| `min_size_kb` | `int` | `0` | KB 단위의 최소 항목 크기 |
| `min_size_mb` | `int` | `0` | MB 단위의 최소 아이템 크기 |
| `min_size_gb` | `int` | `0` | 최소 아이템 크기 (GB) |
| `tier_max_size_bytes` | `int` | `0` | 바이트 단위의 최대 총 계층 크기 |
| `tier_max_size_gb` | `int` | `0` | 최대 총 계층 크기(GB) |
| `direction` | `MigrationDirection` | `DEMOTE` | 마이그레이션 방향 |

### ScheduledTierPolicy

일정으로 마이그레이션(특정 일/시간).

```python
from truthound.stores.tiering.policies import ScheduledTierPolicy

# Migrate to cold storage on weekends at 2 AM
policy = ScheduledTierPolicy(
    from_tier="warm",
    to_tier="cold",
    on_days=[5, 6],  # Saturday, Sunday
    at_hour=2,
)

# Migrate items older than 7 days on Monday mornings
policy = ScheduledTierPolicy(
    from_tier="hot",
    to_tier="warm",
    on_days=[0],  # Monday
    at_hour=6,
    min_age_days=7,
)
```

#### 매개변수

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `from_tier` | `str` | required | 소스 계층 이름 |
| `to_tier` | `str` | required | 대상 계층 이름 |
| `on_days` | `list[int] \| None` | `None` | 실행 일수 (0=월, 6=일) |
| `at_hour` | `int \| None` | `None` | 실행 시각(0~23시) |
| `min_age_days` | `int` | `0` | 최소 항목 나이 |
| `direction` | `MigrationDirection` | `DEMOTE` | 마이그레이션 방향 |

### CompositeTierPolicy

복잡한 마이그레이션 규칙에 대해 여러 정책을 AND/OR 논리와 결합합니다.

```python
from truthound.stores.tiering.policies import (
    AgeBasedTierPolicy,
    SizeBasedTierPolicy,
    AccessBasedTierPolicy,
    CompositeTierPolicy,
)

# AND logic: Migrate if old AND large (both conditions must be true)
policy = CompositeTierPolicy(
    from_tier="hot",
    to_tier="cold",
    policies=[
        AgeBasedTierPolicy("hot", "cold", after_days=30),
        SizeBasedTierPolicy("hot", "cold", min_size_mb=100),
    ],
    require_all=True,
)

# OR logic: Migrate if old OR large (either condition triggers migration)
policy = CompositeTierPolicy(
    from_tier="hot",
    to_tier="cold",
    policies=[
        AgeBasedTierPolicy("hot", "cold", after_days=90),
        SizeBasedTierPolicy("hot", "cold", min_size_mb=500),
    ],
    require_all=False,
)
```

#### 매개변수

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `from_tier` | `str` | required | 소스 계층 이름 |
| `to_tier` | `str` | required | 대상 계층 이름 |
| `policies` | `list[TierPolicy]` | required | 결합하는 아동 정책 |
| `require_all` | `bool` | `True` | `True` = AND 논리 (모두 일치해야 함), `False` = OR 논리 (모든 일치) |
| `direction` | `MigrationDirection` | `DEMOTE` | 마이그레이션 방향 |

#### 고급 예제

**세 가지 이상 정책 결합:**

```python
# Migrate if: old AND large AND inactive
policy = CompositeTierPolicy(
    from_tier="hot",
    to_tier="archive",
    policies=[
        AgeBasedTierPolicy("hot", "archive", after_days=180),
        SizeBasedTierPolicy("hot", "archive", min_size_mb=500),
        AccessBasedTierPolicy("hot", "archive", inactive_days=90),
    ],
    require_all=True,
)
```

**중첩된 복합 정책:**

```python
# Complex rule: (old AND large) OR (very old)
age_and_size = CompositeTierPolicy(
    from_tier="hot",
    to_tier="cold",
    policies=[
        AgeBasedTierPolicy("hot", "cold", after_days=30),
        SizeBasedTierPolicy("hot", "cold", min_size_mb=100),
    ],
    require_all=True,
)

very_old = AgeBasedTierPolicy("hot", "cold", after_days=365)

combined = CompositeTierPolicy(
    from_tier="hot",
    to_tier="cold",
    policies=[age_and_size, very_old],
    require_all=False,  # Either nested condition triggers
)
```

**배치 가공:**

```python
# CompositeTierPolicy delegates prepare_batch() to all child policies
# This enables efficient batch evaluation
policy.prepare_batch(tier_items)  # Prepares all child policies

# Description shows combined logic
print(policy.description)
# Output:
# Migrate from hot to cold when all of:
#   - Migrate from hot to cold if older than 30 days
#   - Migrate from hot to cold if size >= 100 MB
```

**직렬화:**

```python
# Serialize to dictionary (useful for configuration persistence)
config = policy.to_dict()
# {
#     "type": "CompositeTierPolicy",
#     "from_tier": "hot",
#     "to_tier": "cold",
#     "direction": "DEMOTE",
#     "policies": [
#         {"type": "AgeBasedTierPolicy", "from_tier": "hot", ...},
#         {"type": "SizeBasedTierPolicy", "from_tier": "hot", ...},
#     ],
#     "require_all": true
# }
```

### CustomTierPolicy

사용자 지정 마이그레이션 로직을 정의합니다.

```python
from truthound.stores.tiering.policies import CustomTierPolicy
from truthound.stores.tiering.base import TierInfo

def large_and_idle(info: TierInfo) -> bool:
    """Migrate large items that are rarely accessed."""
    return info.size_bytes > 1024 * 1024 and info.access_count < 5

policy = CustomTierPolicy(
    from_tier="hot",
    to_tier="warm",
    predicate=large_and_idle,
    description="Large but rarely accessed items",
)
```

## 설정

### StorageTier

각 스토리지 계층 정의:

```python
from truthound.stores.tiering.base import StorageTier, TierType

tier = StorageTier(
    name="hot",                  # Unique identifier
    store=hot_store,             # Store backend
    tier_type=TierType.HOT,      # Tier classification
    priority=1,                  # Read order (lower = higher priority)
    cost_per_gb=0.023,           # For cost analysis
    retrieval_time_ms=10,        # Expected latency
    metadata={"region": "us-east-1"},
)
```

### TieringConfig

계층화 동작 설정:

```python
from truthound.stores.tiering.base import TieringConfig

config = TieringConfig(
    policies=[...],                    # Migration policies
    default_tier="hot",                # Default for new items
    enable_promotion=True,             # Promote on frequent access
    promotion_threshold=10,            # Accesses to trigger promotion
    check_interval_hours=24,           # Hours between auto-checks
    batch_size=100,                    # Items per migration batch
    enable_parallel_migration=False,   # Parallel migration
    max_parallel_migrations=4,         # Max concurrent migrations
)
```

## TierInfo

항목의 계층 배치에 대한 메타데이터:

```python
from truthound.stores.tiering.base import TierInfo
from datetime import datetime

info = TierInfo(
    item_id="run-123",
    tier_name="hot",
    created_at=datetime.now(),
    migrated_at=None,              # When last migrated
    access_count=5,                # Number of accesses
    last_accessed=datetime.now(),  # Last access time
    size_bytes=1024,               # Item size
    next_migration=None,           # Scheduled migration time
)
```

### TierInfo의 분야

| 필드 | 유형 | 설명 |
|-------|------|-------------|
| `item_id` | `str` | 항목 식별자 |
| `tier_name` | `str` | 현재 계층 이름 |
| `created_at` | `datetime` | 생성 타임스탬프 |
| `migrated_at` | `datetime \| None` | 마지막 마이그레이션 시간 |
| `access_count` | `int` | 접근 횟수 |
| `last_accessed` | `datetime \| None` | 마지막 접속 시간 |
| `size_bytes` | `int` | 항목 크기 |
| `next_migration` | `datetime \| None` | 예정된 마이그레이션 |

## TieringResult

계층화 작업의 결과:

```python
from truthound.stores.tiering.base import TieringResult

result = TieringResult(
    start_time=datetime.now(),
    end_time=datetime.now(),
    items_scanned=1000,
    items_migrated=50,
    bytes_migrated=1024 * 1024 * 100,  # 100 MB
    migrations=[
        {"item_id": "run-1", "from": "hot", "to": "warm"},
        ...
    ],
    errors=[],
    dry_run=False,
)

print(f"Migrated: {result.items_migrated}")
print(f"Duration: {result.duration_seconds}s")
print(f"Bytes moved: {result.bytes_migrated}")
```

## 마이그레이션 방향

```python
from truthound.stores.tiering.base import MigrationDirection

MigrationDirection.DEMOTE   # Move to cheaper/slower tier
MigrationDirection.PROMOTE  # Move to faster/more expensive tier
```

## 계층 메타데이터 저장소

메타데이터 저장소로 계층 배치 추적:

```python
from truthound.stores.tiering.base import InMemoryTierMetadataStore

store = InMemoryTierMetadataStore()

# Save tier info
store.save_info(tier_info)

# Get tier info
info = store.get_info("run-123")

# List items in a tier
hot_items = store.list_by_tier("hot")

# Update access stats (called on read)
store.update_access("run-123")

# Delete info
store.delete_info("run-123")
```

## 오류 처리

```python
from truthound.stores.tiering.base import (
    TieringError,
    TierNotFoundError,
    TierMigrationError,
    TierAccessError,
)

try:
    # Access non-existent tier
    ...
except TierNotFoundError as e:
    print(f"Tier not found: {e.tier_name}")

try:
    # Migration failure
    ...
except TierMigrationError as e:
    print(f"Migration failed: {e.item_id} from {e.from_tier} to {e.to_tier}")

try:
    # Tier access error
    ...
except TierAccessError as e:
    print(f"Access error on tier {e.tier_name}")
```

## 실제 의 예

### 비용 최적화된 계층화

```python
# Define tiers with cost info
tiers = [
    StorageTier(
        name="hot",
        store=ssd_store,
        tier_type=TierType.HOT,
        cost_per_gb=0.10,
        retrieval_time_ms=10,
    ),
    StorageTier(
        name="warm",
        store=s3_standard_store,
        tier_type=TierType.WARM,
        cost_per_gb=0.023,
        retrieval_time_ms=100,
    ),
    StorageTier(
        name="cold",
        store=s3_glacier_store,
        tier_type=TierType.COLD,
        cost_per_gb=0.004,
        retrieval_time_ms=180000,  # 3 hours
    ),
]

config = TieringConfig(
    policies=[
        AgeBasedTierPolicy("hot", "warm", after_days=7),
        AgeBasedTierPolicy("warm", "cold", after_days=90),
        AccessBasedTierPolicy("cold", "warm", min_access_count=3,
                              direction=MigrationDirection.PROMOTE),
    ],
)
```

### 액세스 패턴 계층화

```python
config = TieringConfig(
    policies=[
        # Demote inactive items
        AccessBasedTierPolicy("hot", "warm", inactive_days=14),
        AccessBasedTierPolicy("warm", "cold", inactive_days=60),
        # Promote frequently accessed items
        AccessBasedTierPolicy(
            "warm", "hot",
            min_access_count=50,
            access_window_days=7,
            direction=MigrationDirection.PROMOTE,
        ),
    ],
    enable_promotion=True,
    promotion_threshold=50,
)
```

### 크기 제약 계층화

```python
config = TieringConfig(
    policies=[
        # Keep hot tier under 100GB
        SizeBasedTierPolicy("hot", "warm", tier_max_size_gb=100),
        # Move very large items directly to cold
        SizeBasedTierPolicy("hot", "cold", min_size_gb=1),
    ],
)
```

## 다음 단계

- [보존](retention.md) - TTL 및 보존 정책
- [캐싱](caching.md) - 인메모리 캐싱 레이어
- [관측성](observability.md) - 감사, 지표, 추적
