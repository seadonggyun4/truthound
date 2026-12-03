# 결과 버전 관리

버전 기록을 추적하고, 변경 사항을 비교하고, 유효성 검사 결과를 롤백합니다.

## 개요

`VersionedStore` 래퍼는 모든 베이스 스토어에 버전 관리 기능을 추가합니다.

- 버전 기록 추적
- 메시지 서명
- 이전 버전으로 롤백
- 버전 간 차이
- 낙관적 잠금
- 이전 버전의 자동 정리

## 빠른 시작

```python
from truthound.stores import get_store
from truthound.stores.versioning import VersionedStore, VersioningConfig

# Create base store
base = get_store("filesystem", base_path=".truthound/store")

# Wrap with versioning
store = VersionedStore(
    base,
    VersioningConfig(max_versions=10),
)

# Save with message
store.save(result, message="Initial validation")

# Update with message
result.tags["reviewed"] = True
store.save(result, message="Marked as reviewed")

# Get version history
history = store.get_version_history(result.run_id)
for info in history:
    print(f"v{info.version}: {info.message} ({info.created_at})")

# Rollback to version 1
store.rollback(result.run_id, version=1)
```

## 설정

```python
from truthound.stores.versioning.base import VersioningConfig, VersioningMode

config = VersioningConfig(
    mode=VersioningMode.INCREMENTAL,  # Versioning strategy
    max_versions=10,                   # Max versions to keep (0 = unlimited)
    auto_cleanup=True,                 # Auto-remove old versions
    track_changes=True,                # Store change details
    require_message=False,             # Require commit message
    enable_branching=False,            # Support version branching
    checksum_algorithm="sha256",       # Content checksum algorithm
)
```

### 설정 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `mode` | `VersioningMode` | `INCREMENTAL` | 버전 번호 전략 |
| `max_versions` | `int` | `0` | 항목당 최대 버전 (0 = 무제한) |
| `auto_cleanup` | `bool` | `True` | 이전 버전 자동 삭제 |
| `track_changes` | `bool` | `True` | 자세한 변경 정보 저장 |
| `require_message` | `bool` | `False` | 저장할 때 메시지 필요 |
| `enable_branching` | `bool` | `False` | 버전 분기 사용 |
| `checksum_algorithm` | `str` | `sha256` | 체크섬 알고리즘 (sha256, sha1, md5) |

## 버전 전략

네 가지 버전 관리 전략을 사용할 수 있습니다.

### 증분 (기본값)

간단한 순차적 정수: 1, 2, 3...

```python
from truthound.stores.versioning.strategies import IncrementalStrategy

strategy = IncrementalStrategy()
strategy.format_version(1)   # "v1"
strategy.format_version(10)  # "v10"
```

### 시맨틱

의미 버전 형식: X.Y.Z (major.minor.patch)

내부 저장됨: `major * 10000 + minor * 100 + patch`

```python
from truthound.stores.versioning.strategies import SemanticStrategy

strategy = SemanticStrategy()

# Initial version: 1.0.0
strategy.get_next_version("item", None)  # 10000

# Bump patch: 1.0.1
strategy.get_next_version("item", 10000, {"bump": "patch"})  # 10001

# Bump minor: 1.1.0
strategy.get_next_version("item", 10001, {"bump": "minor"})  # 10100

# Bump major: 2.0.0
strategy.get_next_version("item", 10100, {"bump": "major"})  # 20000

# Format
strategy.format_version(10101)  # "1.1.1"
strategy.parse_version("2.0.0")  # 20000
```

### 타임스탬프

Unix 시간(밀리초 단위), ISO 형식으로 표시:

```python
from truthound.stores.versioning.strategies import TimestampStrategy

strategy = TimestampStrategy()

version = strategy.get_next_version("item", None)
# Returns current timestamp in ms, e.g., 1704067200000

strategy.format_version(version)
# "2024-01-01T00:00:00"
```

### Git처럼 사용하기

관련 내용 해시를 갖는 순차 정수:

```python
from truthound.stores.versioning.strategies import GitLikeStrategy

strategy = GitLikeStrategy(hash_length=7)

# Generate version with content hash
version = strategy.get_next_version(
    "item",
    None,
    {"content": {"data": "test"}},
)

strategy.format_version(version)
# "abc1234" (short hash) or "0000001" if no content provided

# Get full content hash
strategy.get_content_hash(version)
# "abc1234def5678..." (full SHA-256)
```

### 전략 을 사용 함

```python
from truthound.stores.versioning.base import VersioningMode
from truthound.stores.versioning import VersionedStore, VersioningConfig

# Use semantic versioning
store = VersionedStore(
    base_store,
    VersioningConfig(mode=VersioningMode.SEMANTIC),
)

# Save with bump type
store.save(result, message="Fix validation", metadata={"bump": "patch"})
store.save(result, message="Add new checks", metadata={"bump": "minor"})
store.save(result, message="Breaking change", metadata={"bump": "major"})
```

## 핵심 운영

### 버전 관리로 저장

```python
# Basic save
store.save(result)

# Save with message
store.save(result, message="Updated thresholds")

# Save with author
store.save(result, message="Fix issue", created_by="admin")

# Save with metadata
store.save(
    result,
    message="Quarterly validation",
    metadata={"quarter": "Q1", "year": 2024},
)
```

### 특정 버전 검색

```python
# Get latest version
result = store.get(item_id)

# Get specific version
result_v1 = store.get(item_id, version=1)
result_v3 = store.get(item_id, version=3)
```

### 버전 존재 확인

```python
# Check if item exists (any version)
store.exists(item_id)

# Check specific version
store.exists(item_id, version=2)
```

### 버전 삭제

```python
# Delete specific version
store.delete(item_id, version=2)

# Delete all versions
store.delete(item_id, delete_all_versions=True)
```

## 버전 기록

### 방문 기록

```python
# Get all versions (newest first)
history = store.get_version_history(item_id)

# With pagination
history = store.get_version_history(item_id, limit=5, offset=0)

for info in history:
    print(f"Version {info.version}")
    print(f"  Created: {info.created_at}")
    print(f"  By: {info.created_by}")
    print(f"  Message: {info.message}")
    print(f"  Parent: {info.parent_version}")
    print(f"  Checksum: {info.checksum}")
    print(f"  Size: {info.size_bytes} bytes")
```

### 버전 정보

```python
from truthound.stores.versioning.base import VersionInfo

# Get specific version info
info = store.get_version_info(item_id, version=2)

# Get latest version info
latest = store.get_latest_version_info(item_id)

# Count versions
count = store.count_versions(item_id)
```

### VersionInfo의 분야

| 필드 | 유형 | 설명 |
|-------|------|-------------|
| `version` | `int` | 버전 번호 |
| `item_id` | `str` | 항목 식별자 |
| `created_at` | `datetime` | 생성 타임스탬프 |
| `created_by` | `str \| None` | 작성자 |
| `message` | `str \| None` | 메시지 서명 |
| `parent_version` | `int \| None` | 이전 버전 |
| `metadata` | `dict[str, Any]` | 추가 메타데이터 |
| `checksum` | `str \| None` | 콘텐츠 체크섬 |
| `size_bytes` | `int` | 데이터 크기 |

## Diff 및 롤백

### 버전 비교

```python
# Compare two specific versions
diff = store.diff(item_id, version_a=1, version_b=3)

# Compare with latest
diff = store.diff(item_id, version_a=1)

print(f"Summary: {diff.summary}")
# "2 added, 1 removed, 3 modified"

for change in diff.changes:
    print(f"  {change['path']}: {change['type']}")
    print(f"    Old: {change['old_value']}")
    print(f"    New: {change['new_value']}")
```

### VersionDiff 구조

```python
from truthound.stores.versioning.base import VersionDiff, DiffType

diff = VersionDiff(
    item_id="run-123",
    version_a=1,
    version_b=3,
    changes=[
        {
            "path": "status",
            "type": DiffType.MODIFIED.value,
            "old_value": "success",
            "new_value": "failure",
        },
        {
            "path": "tags.reviewed",
            "type": DiffType.ADDED.value,
            "old_value": None,
            "new_value": True,
        },
    ],
    summary="1 added, 0 removed, 1 modified",
)
```

### 롤백

롤백은 이전 버전을 복사하는 새 버전을 만듭니다.

```python
# Rollback to version 1
store.rollback(item_id, version=1)

# Rollback with message
store.rollback(
    item_id,
    version=2,
    message="Revert due to issue",
    created_by="admin",
)

# Check history after rollback
history = store.get_version_history(item_id)
# Latest version will have metadata: {"rollback_from": 2}
```

## 낙관적 인 잠금

동시 수정 충돌 방지:

```python
from truthound.stores.versioning.base import VersionConflictError

# Get current version
latest = store.get_latest_version_info(item_id)
current_version = latest.version if latest else None

# Try to save with expected version
try:
    store.save(
        result,
        message="Update",
        expected_version=current_version,
    )
except VersionConflictError as e:
    print(f"Conflict: expected v{e.expected_version}, actual v{e.actual_version}")
    # Reload and retry
```

## 사용자 정의 버전 저장소

기본적으로 버전 메타데이터는 메모리에 저장됩니다. 프로덕션의 경우, 영구 저장소를 구현하십시오.

```python
from truthound.stores.versioning.base import VersionStore, VersionInfo

class DatabaseVersionStore(VersionStore):
    """Store version info in database."""

    def __init__(self, connection_url: str):
        self._engine = create_engine(connection_url)
        # ... setup tables

    def save_version_info(self, info: VersionInfo) -> None:
        # Save to database
        ...

    def get_version_info(self, item_id: str, version: int) -> VersionInfo:
        # Load from database
        ...

    def list_versions(
        self,
        item_id: str,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[VersionInfo]:
        # Query database
        ...

    def get_latest_version(self, item_id: str) -> VersionInfo | None:
        # Query latest
        ...

    def delete_version(self, item_id: str, version: int) -> bool:
        # Delete from database
        ...

    def count_versions(self, item_id: str) -> int:
        # Count in database
        ...

# Use custom version store
store = VersionedStore(
    base_store,
    config,
    version_store=DatabaseVersionStore("postgresql://..."),
)
```

## 오류 처리

```python
from truthound.stores.versioning.base import (
    VersioningError,
    VersionConflictError,
    VersionNotFoundError,
)

try:
    result = store.get(item_id, version=999)
except VersionNotFoundError as e:
    print(f"Version {e.version} not found for {e.item_id}")

try:
    store.save(result, expected_version=1)
except VersionConflictError as e:
    print(f"Conflict: expected {e.expected_version}, got {e.actual_version}")
```

## 다른 기능으로 구성

```python
from truthound.stores import get_store
from truthound.stores.versioning import VersionedStore, VersioningConfig
from truthound.stores.caching import CachedStore
from truthound.stores.caching.backends import LRUCache

# Base store
base = get_store("s3", bucket="my-bucket")

# Add versioning
versioned = VersionedStore(
    base,
    VersioningConfig(max_versions=10),
)

# Add caching on top
cache = LRUCache(max_size=100)
cached = CachedStore(versioned, cache)
```

## 다음 단계

- [보존](retention.md) - TTL 및 보존 정책
- [캐싱](caching.md) - 인메모리 캐싱 레이어
- [관측성](observability.md) - 감사, 지표, 추적
