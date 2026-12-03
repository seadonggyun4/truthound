# 결과 캐싱

더 빠른 검증 결과 검색을 위한 인메모리 캐싱 레이어.

## 개요

캐싱 모듈은 다양한 제거 정책을 가진 고성능 인메모리 캐시를 제공합니다.

- **LRU** (최근 사용 미만) - 최근 액세스하지 않은 항목 삭제
- **LFU** (Least Frequently Used) - 가장 자주 접근하는 항목
- **TTL** (Time to Live) - 만료 시간을 기준으로 항목을 제거합니다
- **FIFO** (First In First Out) - 가장 오래된 항목 제거
- **RANDOM** - 무작위 퇴거

## 빠른 시작

```python
from truthound.stores import get_store
from truthound.stores.caching.backends import LRUCache
from truthound.stores.caching import CachedStore

# Create base store
base = get_store("s3", bucket="my-bucket")

# Create cache
cache = LRUCache(max_size=1000, ttl_seconds=3600)

# Wrap store with cache
store = CachedStore(base, cache)

# Operations now use cache
result = store.get("run-123")  # Cached on first access
result = store.get("run-123")  # Served from cache
```

## 캐시 구현

### LRUCache

Least Recently Used - 최근 사용 안한 항목 삭제

```python
from truthound.stores.caching.backends import LRUCache

# Basic usage
cache = LRUCache(max_size=1000)

# With TTL
cache = LRUCache(max_size=1000, ttl_seconds=3600)

# With full config
from truthound.stores.caching.base import CacheConfig, EvictionPolicy

config = CacheConfig(
    max_size=5000,
    ttl_seconds=7200,
    eviction_policy=EvictionPolicy.LRU,
)
cache = LRUCache(config=config)
```

`OrderedDict`를 사용해 O(1) 시간에 항목을 조회하고 제거합니다.

### LFUCache

Least Frequently Used - 가장 낮은 액세스 수를 가진 항목을 제거합니다.

```python
from truthound.stores.caching.backends import LFUCache

cache = LFUCache(max_size=1000, ttl_seconds=3600)

# Frequently accessed entries stay cached
cache.set("popular", data)
for _ in range(100):
    cache.get("popular")  # High access count

cache.set("rarely_used", data)
cache.get("rarely_used")  # Low access count

# "rarely_used" evicted first when cache is full
```

효율적인 주파수 기반 퇴거를 위해 최소 힙을 사용합니다.

### TTLCache

자동 만료 정리를 통한 시간 기반 퇴거.

```python
from truthound.stores.caching.backends import TTLCache

# 5-minute TTL
cache = TTLCache(ttl_seconds=300)

# Set with default TTL
cache.set("key1", data)

# Set with custom TTL
cache.set("key2", data, ttl_seconds=60)  # 1 minute

# Manual cleanup of expired entries
expired_count = cache.cleanup_expired()
```

### InMemoryCache

항목 제거 정책을 설정할 수 있는 기본 캐시입니다.

```python
from truthound.stores.caching.backends import InMemoryCache
from truthound.stores.caching.base import CacheConfig, EvictionPolicy

# FIFO eviction
config = CacheConfig(
    max_size=1000,
    eviction_policy=EvictionPolicy.FIFO,
)
cache = InMemoryCache(config)

# Random eviction
config = CacheConfig(
    max_size=1000,
    eviction_policy=EvictionPolicy.RANDOM,
)
cache = InMemoryCache(config)
```

## 설정

### CacheConfig

```python
from truthound.stores.caching.base import CacheConfig, EvictionPolicy

config = CacheConfig(
    max_size=10000,                        # Max entries
    max_memory_mb=100.0,                   # Max memory (MB)
    ttl_seconds=3600.0,                    # Default TTL (1 hour)
    eviction_policy=EvictionPolicy.LRU,    # Eviction strategy
    eviction_batch_size=100,               # Entries to evict at once
    enable_statistics=True,                # Track metrics
    warm_on_startup=False,                 # Pre-warm cache
    background_refresh=False,              # Background refresh
    refresh_threshold_percent=20.0,        # Refresh at 20% TTL remaining
)
```

### 설정 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `max_size` | `int` | `10000` | 최대 항목 |
| `max_memory_mb` | `float` | `100.0` | 최대 메모리 MB |
| `ttl_seconds` | `float` | `3600.0` | 초 단위의 기본 TTL |
| `eviction_policy` | `EvictionPolicy` | `LRU` | 퇴거 전략 |
| `eviction_batch_size` | `int` | `100` | 배치당 퇴거할 항목 |
| `enable_statistics` | `bool` | `True` | 메트릭 추적 활성화 |
| `warm_on_startup` | `bool` | `False` | 시작할 때 따뜻한 캐시 전처리 |
| `background_refresh` | `bool` | `False` | 배경에 항목 새로 고침 |
| `refresh_threshold_percent` | `float` | `20.0` | 임계값 새로 고침 |

## 퇴거 정책

```python
from truthound.stores.caching.base import EvictionPolicy

EvictionPolicy.LRU      # Least Recently Used
EvictionPolicy.LFU      # Least Frequently Used
EvictionPolicy.TTL      # Time To Live (expired first)
EvictionPolicy.FIFO     # First In First Out
EvictionPolicy.RANDOM   # Random eviction
```

## 캐시 작업

### 기본 운영

```python
# Set
cache.set("key", value)
cache.set("key", value, ttl_seconds=300)

# Get
value = cache.get("key")  # Returns None if not found

# Delete
deleted = cache.delete("key")  # Returns True/False

# Check existence
exists = cache.exists("key")

# Clear all
count = cache.clear()
```

### 배치 작업

```python
# Set multiple
cache.set_many({
    "key1": value1,
    "key2": value2,
}, ttl_seconds=3600)

# Get multiple
values = cache.get_many(["key1", "key2", "key3"])
# Returns dict of found entries: {"key1": value1, "key2": value2}

# Delete multiple
deleted_count = cache.delete_many(["key1", "key2"])
```

### 지표

```python
# Get metrics
metrics = cache.metrics

print(f"Hits: {metrics.hits}")
print(f"Misses: {metrics.misses}")
print(f"Hit rate: {metrics.hit_rate:.1f}%")
print(f"Evictions: {metrics.evictions}")
print(f"Expirations: {metrics.expirations}")
print(f"Size: {metrics.size}")
print(f"Memory: {metrics.memory_bytes} bytes")
print(f"Avg get time: {metrics.average_get_time_ms:.2f}ms")
print(f"Avg set time: {metrics.average_set_time_ms:.2f}ms")

# Full stats
stats = cache.get_stats()
```

### CacheMetrics의 분야

| 필드 | 설명 |
|-------|-------------|
| `hits` | 캐시 조회 수 |
| `misses` | 캐시 미스 카운트 |
| `sets` | 동작 카운트 설정 |
| `evictions` | 퇴거 수 |
| `expirations` | 만료 수 |
| `size` | 현재 항목 수 |
| `memory_bytes` | 현재 메모리 사용량 |
| `hit_rate` | 히트율 비율 |
| `average_get_time_ms` | 평균 지연 시간 |
| `average_set_time_ms` | 평균 지연 시간 설정 |

## CacheEntry

내부 캐시 항목 구조:

```python
from truthound.stores.caching.base import CacheEntry
from datetime import datetime, timedelta

entry = CacheEntry(
    key="my-key",
    value=data,
    created_at=datetime.now(),
    expires_at=datetime.now() + timedelta(hours=1),
    access_count=0,
    last_accessed=datetime.now(),
    size_bytes=1024,
)

# Check expiration
if entry.is_expired:
    print("Entry expired")

# Get remaining TTL
remaining = entry.ttl_remaining_seconds

# Update access metadata
entry.touch()  # Increments access_count, updates last_accessed
```

## CachedStore 래퍼

모든 저장소를 캐싱으로 래핑:

```python
from truthound.stores.caching import CachedStore, CacheMode
from truthound.stores.caching.backends import LRUCache

# Create components
base_store = get_store("s3", bucket="my-bucket")
cache = LRUCache(max_size=1000)

# Create cached store
store = CachedStore(base_store, cache, mode=CacheMode.WRITE_THROUGH)

# Cache modes
CacheMode.READ_THROUGH   # Read from cache, fallback to store
CacheMode.WRITE_THROUGH  # Write to both cache and store synchronously
CacheMode.WRITE_BEHIND   # Write to cache, async write to store
CacheMode.CACHE_ASIDE    # Application manages cache explicitly
```

## 실제 의 예

### 높은 처리량 API

```python
# Large cache with long TTL for API responses
config = CacheConfig(
    max_size=50000,
    max_memory_mb=500.0,
    ttl_seconds=3600,  # 1 hour
    eviction_policy=EvictionPolicy.LRU,
)
cache = LRUCache(config=config)
```

### 개발 환경

```python
# Small cache with short TTL
cache = LRUCache(max_size=100, ttl_seconds=300)  # 5 min
```

### 분석 워크로드

```python
# LFU for frequently accessed reports
cache = LFUCache(max_size=1000, ttl_seconds=7200)  # 2 hours
```

### 짧은 세션

```python
# TTL cache for session data
cache = TTLCache(ttl_seconds=900, max_size=10000)  # 15 min
```

## 스레드 안전

모든 캐시 구현은 `threading.RLock`을 사용하여 스레드로부터 안전합니다.

```python
import threading

cache = LRUCache(max_size=1000)

def worker():
    for i in range(1000):
        cache.set(f"key-{i}", f"value-{i}")
        cache.get(f"key-{i}")

# Safe for concurrent access
threads = [threading.Thread(target=worker) for _ in range(10)]
for t in threads:
    t.start()
for t in threads:
    t.join()
```

## 다른 기능으로 구성

```python
from truthound.stores import get_store
from truthound.stores.versioning import VersionedStore, VersioningConfig
from truthound.stores.caching import CachedStore
from truthound.stores.caching.backends import LRUCache

# Base -> Versioning -> Cache
base = get_store("s3", bucket="my-bucket")
versioned = VersionedStore(base, VersioningConfig(max_versions=10))
cache = LRUCache(max_size=1000)
store = CachedStore(versioned, cache)
```

## 다음 단계

- [복제](replication.md) - 지역 간 데이터 복제
- [관측성](observability.md) - 감사, 지표, 추적
- [티어링](tiering.md) - 핫/따뜻한/콜드/아카이브 스토리지


CachedStore의 get/get_many/refresh/warm은 StoreNotFoundError만 부재로 처리합니다. 다른 하위 저장소 읽기 실패는 None이나 부분 성공으로 바꾸지 않고 전달합니다. 뒤 항목 읽기 실패 전에 앞 항목이 캐시에 반영됐을 수 있습니다. 실제 삭제된 기록을 refresh하면 오래된 캐시 항목을 제거합니다. 캐시 자체 오류도 숨기지 않습니다.


## 캐시 모드와 소유한 백그라운드 쓰기

READ_THROUGH는 읽을 때 채우고 저장 시 무효화합니다. WRITE_THROUGH는 저장소에
쓴 뒤 사본을 캐시합니다. CACHE_ASIDE는 암묵적 캐싱을 건너뛰며 cache 또는 명시적
warm/refresh/invalidate를 사용합니다. WRITE_BEHIND는 안정적인 비어 있지 않은
item.id를 요구하고 제출 항목의 사본을 인스턴스 소유 작업 스레드 하나로 씁니다.
save 결과는 접수 ID이지 영속 쓰기 완료 증명이 아닙니다. max_pending_writes
(기본 1000개)로 개수를 제한하며 바이트 예약이나 영속 journal은 아닙니다. 쓰기 완료
전 캐시에서 항목이 퇴출될 수 있고 list_ids는 영속 기록만 나열합니다. 프로세스 종료로
대기 쓰기가 유실될 수 있으므로 전달 전에 flush하고 provider보다 wrapper를 먼저
닫아야 합니다. provider는 해당 작업 스레드 호출을 지원해야 합니다.

flush는 소유한 쓰기를 기다리고 누적 완료 개수를 반환합니다. close/context 종료는
flush 후 스레드를 종료하며 빌린 하위 저장소는 닫지 않습니다. delete/refresh는 먼저
flush하여 순서를 지킵니다. 백그라운드 쓰기 실패는 이미 저장됐을 수 있으므로
outcome_unknown으로 표시하고 새 제출·자동 재시도를 막습니다. get_stats의
write_behind는 개수·closed/outcome_unknown·불투명 uncertain_token만 노출합니다.
운영자 확인 후 reconcile_write(token, confirm/discard/retry)로 항목을 확인·제거·재시도하며
retry는 accept_duplicate_risk=True를 요구합니다. confirm은 운영자 주장이고 discard는
rollback이 아니며 retry는 중복 쓰기를 만들 수 있습니다. 정확한 token으로 다른 작업을
잘못 처리하지 않습니다. close 실패는 명시적 복구용 대기열을 보존합니다. set_io_guard는
작업 스레드 I/O 직전에 검사하며 통계에는 원시 예외 본문을 넣지 않습니다.

승인된 MCP cache_flush/cache_reconcile이 이 제어를 제공합니다. 복구에는 write_token과
cache_resolution, retry에는 accept_duplicate_risk: true도 필요합니다. provider·큐 한도·
물리 경로는 팩토리가 소유합니다. MCP 종료는 팩토리 teardown 전에 wrapper를 비웁니다.
설치 worker 검증은 파일 저장소 flush·캐시 무효화·새 소유자의 읽기·소유 프로세스 종료를
확인합니다.

기본 래퍼 캐시는 네이티브 InMemoryCache을 통해 `CacheConfig.eviction_policy`을 적용합니다. 네 가지 네이티브 백엔드 모두 보관 중인 Python 값의 크기를 추정해 `max_memory_mb`를 적용합니다. 추정 범위에는 기본 컨테이너와 데이터클래스 필드가 포함되며 순환 참조는 반복 탐색하지 않습니다. 교체할 값이 한도를 넘으면 기존 항목을 삭제하기 전에 거부합니다. 일반 항목을 추가할 때는 선택한 백엔드 정책에 따라 항목을 제거합니다. 추정치와 실제 프로세스 힙 사용량은 불투명 객체, 외부 버퍼, 가변 값, 할당기 부하 등으로 차이가 날 수 있습니다. 설정은 복사하며 유한하지 않은 한도와 TTL은 거부합니다. `enable_statistics=False`은 적중·미적중·저장·제거 시간 측정을 끄지만 크기와 메모리 집계는 유지합니다.

`warm_on_startup=True`은 래퍼를 만들 때 영구 ID를 최대 `max_size`개 읽습니다. `background_refresh=True`는 자체 주기 실행 스레드와 네이티브 `expiring_keys(threshold_percent)` 메타데이터를 사용해 남은 TTL이 설정 비율보다 낮은 `store:` 항목을 갱신합니다. TTL이 0이면 만료 갱신 스레드를 시작하지 않습니다. 갱신을 활성화한 사용자 정의 캐시는 해당 메타데이터 인터페이스를 구현해야 하며 공급자는 이 스레드에서의 호출을 허용해야 합니다. 갱신은 래퍼 작업과 순서를 맞추고 입출력 보호 조건을 준수하며 대기 중인 쓰기를 먼저 반영합니다. 통계에서 유지보수 실행 여부와 실패·갱신 횟수를 확인할 수 있습니다. 원시 예외 텍스트 없이 실패 횟수만 집계하며 실패 후에도 다음 점검까지의 대기 시간을 유지합니다. 종료 시 유지보수를 중지하고 스레드 종료를 기다린 다음 대기 중인 쓰기를 처리합니다. 프로세스가 종료되면 캐시, 갱신 이력, 대기 중인 지연 쓰기 항목은 남지 않습니다.
