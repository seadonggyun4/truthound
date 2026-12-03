# 드리프트 감지

이 문서에서는 스키마 변경 및 데이터 드리프트 감지 시스템에 대해 설명합니다.

## 개요

`src/truthound/profiler/evolution/detector.py`에서 구현 된 드리프트 감지 시스템은 스키마 및 시간이 지남에 따라 데이터 변경을 추적합니다.

## SchemaChangeType

```python
class SchemaChangeType(str, Enum):
    """Schema change types"""

    COLUMN_ADDED = "column_added"       # New column added
    COLUMN_REMOVED = "column_removed"   # Column removed
    COLUMN_RENAMED = "column_renamed"   # Column renamed
    TYPE_CHANGED = "type_changed"       # Data type changed
```

## SchemaChange

```python
@dataclass
class SchemaChange:
    """Schema change information"""

    change_type: SchemaChangeType
    column_name: str
    old_value: Any = None   # Previous value (type, name, etc.)
    new_value: Any = None   # New value
    severity: str = "medium"
    description: str = ""
```

## SchemaChangeDetector 프로토콜

```python
from typing import Protocol

class SchemaChangeDetector(Protocol):
    """Schema change detector protocol"""

    def detect_changes(
        self,
        old_profile: TableProfile,
        new_profile: TableProfile,
    ) -> list[SchemaChange]:
        """Detect schema changes between two profiles"""
        ...
```

## 유형 호환성 매핑

안전한 타입의 업그레이드를 정의합니다.

```python
# Compatible type conversions (safe upgrade)
TYPE_COMPATIBILITY = {
    "Int8": ["Int16", "Int32", "Int64", "Float32", "Float64"],
    "Int16": ["Int32", "Int64", "Float32", "Float64"],
    "Int32": ["Int64", "Float64"],
    "Int64": ["Float64"],
    "Float32": ["Float64"],
    "Utf8": ["LargeUtf8"],
}

def is_compatible_change(old_type: str, new_type: str) -> bool:
    """Check if type change is compatible"""
    return new_type in TYPE_COMPATIBILITY.get(old_type, [])
```

## 기본 사용법

```python
from truthound.profiler.evolution import SchemaEvolutionDetector

detector = SchemaEvolutionDetector()

# Detect schema changes
changes = detector.detect_changes(old_profile, new_profile)

for change in changes:
    print(f"Type: {change.change_type}")
    print(f"Column: {change.column_name}")
    print(f"Severity: {change.severity}")
    if change.change_type == SchemaChangeType.TYPE_CHANGED:
        print(f"  {change.old_value} -> {change.new_value}")
```

## 열 이름 바꾸기 감지

유사한 통계를 가진 열을 분석하여 이름을 변경합니다.

```python
from truthound.profiler.evolution import ColumnRenameDetector

detector = ColumnRenameDetector(
    similarity_threshold=0.9,  # 90% or higher similarity
)

renames = detector.detect_renames(old_profile, new_profile)

for rename in renames:
    print(f"Rename detected: {rename.old_name} -> {rename.new_name}")
    print(f"Confidence: {rename.confidence:.2%}")
```

## 호환성 분석

```python
import polars as pl
from truthound.profiler.evolution import SchemaCompatibilityAnalyzer

analyzer = SchemaCompatibilityAnalyzer()
report = analyzer.analyze({"x": pl.Int32}, {"x": pl.Int64})
print(report.is_compatible, report.level.value)
for issue in report.issues:
    print(issue.breaking, issue.description)
```

## 드리프트 심각도 수준

| 심각도 | 설명 | 예제 |
|----------|-------------|---------|
| `info` | 정보 변경 | 새 열 추가 |
| `low` | 작은 변화 | 호환 가능한 타입 확장 |
| `medium` | 주의 필요 | 열 이름 변경 |
| `high` | 조사가 필요함 | 호환되지 않는 형식 변경 |
| `critical` | 즉각적인 조치가 필요한 | 필요한 열 삭제됨 |

## 변경 알림

```python
from truthound.profiler.evolution import BreakingChangeAlert

alerts = detector.get_breaking_alerts(changes)

for alert in alerts:
    print(f"ALERT: {alert.message}")
    print(f"Impact: {alert.impact}")
    print(f"Recommendation: {alert.recommendation}")
```

## 기록 추적

```python
from truthound.profiler.evolution import SchemaHistory

history = SchemaHistory(storage_dir=".truthound/schema_history")

# Save profile
history.save(profile, version="v1.0")
history.save(new_profile, version="v1.1")

# Retrieve history
versions = history.list_versions()

# Compare versions
changes = history.compare("v1.0", "v1.1")

# Load specific version
old_profile = history.load("v1.0")
```

## 자동 경고

```python
from truthound.profiler.evolution import SchemaWatcher

watcher = SchemaWatcher(
    alert_callback=lambda alert: send_slack_notification(alert),
    check_interval_minutes=60,
)

# Start monitoring
watcher.watch("data.csv", baseline_profile)

# Automatic alert sent when changes are detected
```

## CLI 사용법

```bash
# Compare two profiles
th compare profile_v1.json profile_v2.json

# Detect schema changes
truthound schema-diff 1.0.0 2.0.0 --format json

# Compatibility analysis uses SchemaCompatibilityAnalyzer in the Python example above.
```

## 통합 예제

```python
from truthound.profiler import TableProfiler
from truthound.profiler.evolution import SchemaEvolutionDetector
from truthound.profiler.caching import ProfileCache

# Set up profiler and cache
profiler = TableProfiler()
cache = ProfileCache()
detector = SchemaEvolutionDetector()

# Baseline profile (load from cache or create)
baseline_key = cache.compute_fingerprint("data_baseline.csv")
baseline = cache.get_or_compute(
    baseline_key,
    lambda: profiler.profile_file("data_baseline.csv"),
)

# Current profile
current = profiler.profile_file("data_current.csv")

# Detect changes
changes = detector.detect_changes(baseline, current)

if changes:
    print(f"Found {len(changes)} schema changes:")
    for change in changes:
        print(f"  - {change.change_type}: {change.column_name}")

    # Check for breaking changes
    breaking = [c for c in changes if c.severity == "critical"]
    if breaking:
        raise ValueError(f"Breaking changes detected: {breaking}")
```

## 다음 단계

- [품질 점수](quality-scoring.md) - 품질에 대한 드리프트의 영향
- [시각화](visualization.md) - 드리프트 보고서 생성
