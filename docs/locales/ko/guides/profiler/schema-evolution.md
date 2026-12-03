# 스키마 진화

이 가이드에서는 시간이 지남에 따라 스키마 변경 사항을 감지, 추적 및 관리하기 위한 포괄적인 스키마 진화 시스템을 다룹니다.

## 개요

스키마 진화 모듈은 다음을 제공합니다.

- **변경 감지**: 스키마 차이 식별 (추가/제거 열, 변경 유형, 이름 변경)
- **이력 관리**: 의미 버전 관리, diff 및 롤백을 포함한 버전 스키마
- **지속적인 모니터링**: 실시간 경고로 변경 사항 스키마 감시
- **영향 분석**: 호환성을 깨는 변경이 후속 시스템에 미치는 영향 평가
- **고급 이름 바꾸기 감지**: 컬럼 이름 바꾸기를 감지하기 위한 다중 유사성 알고리즘

## 설치

스키마 진화 모듈은 코어 Truthound 패키지에 포함되어 있습니다.

```bash
pip install truthound
```

## 빠른 시작

### 스키마 변경 사항 감지

```python
from truthound.profiler.evolution import SchemaEvolutionDetector

# Create detector
detector = SchemaEvolutionDetector()

# Define schemas
old_schema = {"id": "Int64", "name": "Utf8", "email": "Utf8"}
new_schema = {"id": "Int64", "name": "Utf8", "user_email": "Utf8", "age": "Int32"}

# Detect changes
changes = detector.detect_changes(new_schema, old_schema)

for change in changes:
    print(f"[{change.severity.value}] {change.description}")
    if change.breaking:
        print(f"  ⚠️ BREAKING CHANGE")
    if change.migration_hint:
        print(f"  💡 Hint: {change.migration_hint}")
```

출력:
```
[critical] Column 'email' removed (was type Utf8)
  ⚠️ BREAKING CHANGE
  💡 Hint: Column removed - update consumers to not depend on this column
[info] Column 'user_email' added with type Utf8
  💡 Hint: New column - ensure consumers handle missing data for older records
[info] Column 'age' added with type Int32
  💡 Hint: New column - ensure consumers handle missing data for older records
```

### 스키마 기록 관리

```python
from truthound.profiler.evolution import SchemaHistory

# Create history with semantic versioning
history = SchemaHistory.create(
    storage_type="file",
    path="./schema_history",
    version_strategy="semantic",
)

# Save initial schema
v1 = history.save(
    {"id": "Int64", "name": "Utf8"},
    metadata={"author": "data-team"},
)
print(f"Version: {v1.version}")  # 1.0.0

# Save updated schema (non-breaking addition)
v2 = history.save({"id": "Int64", "name": "Utf8", "email": "Utf8"})
print(f"Version: {v2.version}")  # 1.1.0 (minor bump)

# Get diff between versions
diff = history.diff(v1, v2)
print(diff.format_text())

# Rollback if needed
v3 = history.rollback(v1, reason="Incompatible with legacy systems")
```

### 변경 사항 감시

```python
from truthound.profiler.evolution import SchemaWatcher, FileSchemaSource

# Create watcher
watcher = SchemaWatcher()

# Add schema files to watch
watcher.add_source(FileSchemaSource("./schemas/users.json"))
watcher.add_source(FileSchemaSource("./schemas/orders.json"))

# Add event handler
def on_change(event):
    if event.has_breaking_changes():
        print(f"🚨 Breaking changes in {event.source}!")
        for change in event.changes:
            if change.breaking:
                print(f"  - {change.description}")

from truthound.profiler.evolution import CallbackEventHandler
watcher.add_handler(CallbackEventHandler(on_change))

# Start watching (polls every 60 seconds)
watcher.start(poll_interval=60)

# ... later ...
watcher.stop()
```

## CLI 명령

### 스키마 확인

스키마를 비교하고 변경 사항을 감지합니다.

```bash
# Compare current schema to baseline
th schema-check current.json --baseline baseline.json

# Output as JSON
th schema-check current.json -b baseline.json --format json

# Output as Markdown (for reports)
th schema-check current.json -b baseline.json --format markdown

# Fail CI/CD on breaking changes
th schema-check current.json -b baseline.json --fail-on-breaking

# Disable rename detection
th schema-check current.json -b baseline.json --no-detect-renames

# Adjust similarity threshold for rename detection
th schema-check current.json -b baseline.json --similarity 0.7
```

### 스키마 역사

스키마 버전 기록 관리:

```bash
# Initialize history storage
th schema-history init ./my_history
th schema-history init ./my_history --strategy timestamp

# Save a schema version
th schema-history save schema.json
th schema-history save schema.json --version 2.0.0
th schema-history save schema.json -m "Added email column"

# List versions
th schema-history list
th schema-history list --limit 20
th schema-history list --format json

# Show version details
th schema-history show 1.0.0
th schema-history show abc12345 --format json

# Rollback to a version
th schema-history rollback 1.0.0
th schema-history rollback 1.0.0 --reason "Incompatible change" --yes
```

### 스키마 Diff

스키마 버전 간의 차이점 보이기:

```bash
# Diff between two versions
th schema-diff 1.0.0 2.0.0

# Diff to latest
th schema-diff 1.0.0

# Output formats
th schema-diff 1.0.0 2.0.0 --format json
th schema-diff 1.0.0 2.0.0 --format markdown
```

### Schema 공연

변경에 대한 스키마 모니터링:

```bash
# Watch a single file
th schema-watch schema.json

# Watch multiple files
th schema-watch schema1.json schema2.json

# Custom poll interval
th schema-watch schema.json --interval 30

# Track history
th schema-watch schema.json --history ./schema_history

# Write alerts to file
th schema-watch schema.json --alert-file alerts.jsonl

# Only alert on breaking changes
th schema-watch schema.json --only-breaking

# Single check (for CI/CD)
th schema-watch schema.json --once --only-breaking
```

## Python API

### SchemaEvolutionDetector

스키마 변경을 감지하는 핵심 클래스:

```python
from truthound.profiler.evolution import SchemaEvolutionDetector

detector = SchemaEvolutionDetector(
    detect_renames=True,           # Enable rename detection
    rename_similarity_threshold=0.8,  # Threshold for considering a rename
)

# Can accept various schema formats
# - dict: {"col": "Type"}
# - polars.Schema
# - polars.DataFrame
# - polars.LazyFrame

changes = detector.detect_changes(current_schema, baseline_schema)
summary = detector.get_change_summary(changes)

print(f"Total changes: {summary.total_changes}")
print(f"Breaking changes: {summary.breaking_changes}")
print(f"Compatibility: {summary.compatibility_level.value}")
```

### 형식 변경

시스템은 이러한 변경 유형을 감지합니다.

| 형식 변경 | 헤어지라고? | 심각도 |
|-------------|-----------|----------|
| `COLUMN_ADDED` | 아니요 | INFO |
| `COLUMN_REMOVED` | 예 | CRITICAL |
| `COLUMN_RENAMED` | 예 | CRITICAL |
| `TYPE_CHANGED` | 의존* | 경고/Critical |
| `NULLABLE_CHANGED` | 의존* | 정보/CRITIAL |

*Type 변경 사항은 호환 업그레이드(e.g., Int32 → Int64)에 대해 중단되지 않습니다. Nullable→NonNullable가 깨졌습니다.

### SchemaHistory

기록으로 스키마 버전 관리:

```python
from truthound.profiler.evolution import SchemaHistory

# Create with different strategies
history = SchemaHistory.create(
    storage_type="file",       # "file" or "memory"
    path="./schema_history",   # Required for "file"
    max_versions=100,          # Max versions to keep
    version_strategy="semantic",  # "semantic", "incremental", "timestamp", "git"
    compress=True,             # Compress stored files
)

# Save versions
v1 = history.save(schema, version="1.0.0", metadata={"author": "team"})

# Get versions
latest = history.latest
baseline = history.baseline
specific = history.get("version-id")
by_string = history.get_by_version("1.0.0")

# List and filter
versions = history.list(limit=10)
recent = history.list(since=datetime.now() - timedelta(days=7))

# Diff
diff = history.diff("1.0.0", "2.0.0")
print(diff.format_text())

# Check breaking changes
if history.has_breaking_changes_since("1.0.0"):
    print("Breaking changes detected!")

# Rollback
new_version = history.rollback("1.0.0", reason="Revert breaking change")
```

### 버전 전략

| 전략 | 예제 | 사용 사례 |
|----------|---------|----------|
| `semantic` | 1.2.3 | 표준 버전 관리, 변경 유형에 따른 자동 범프 |
| `incremental` | 1, 2, 3 | 간단한 증가 숫자 |
| `timestamp` | 20260128.143052 | 시간 기반 버전 |
| `git` | a1b2c3d4 | Git과 비슷한 짧은 해시 |

### ColumnRenameDetector

여러 알고리즘으로 고급 이름 바꾸기 감지:

```python
from truthound.profiler.evolution import (
    ColumnRenameDetector,
    CompositeSimilarity,
    LevenshteinSimilarity,
    JaroWinklerSimilarity,
    TokenSimilarity,
)

# Use composite similarity (default)
detector = ColumnRenameDetector(
    similarity_threshold=0.8,
    require_type_match=True,
    allow_compatible_types=True,
)

result = detector.detect(
    added_columns={"user_email": "Utf8", "customer_name": "Utf8"},
    removed_columns={"email": "Utf8", "cust_name": "Utf8"},
)

# Confirmed renames (high confidence)
for rename in result.confirmed_renames:
    print(f"✓ {rename.old_name} → {rename.new_name}")
    print(f"  Similarity: {rename.similarity:.0%}")
    print(f"  Confidence: {rename.confidence.value}")

# Possible renames (need review)
for rename in result.possible_renames:
    print(f"? {rename.old_name} → {rename.new_name}")
    print(f"  Reasons: {', '.join(rename.reasons)}")

# Unmatched columns
print(f"Unmatched added: {result.unmatched_added}")
print(f"Unmatched removed: {result.unmatched_removed}")
```

유사성 알고리즘:

| 알고리즘 | 권장 용도 |
|-----------|----------|
| `LevenshteinSimilarity` | 일반 편집 거리 |
| `JaroWinklerSimilarity` | 짧은 문자열, 공통 접두사 |
| `NgramSimilarity` | 부분 일치, 약어 |
| `TokenSimilarity` | snake_case/camel케이스 이름 |
| `CompositeSimilarity` | 가중 조합 (기본값) |

### SchemaWatcher

지속적인 감시:

```python
from truthound.profiler.evolution import (
    SchemaWatcher,
    FileSchemaSource,
    PolarsSchemaSource,
    DictSchemaSource,
    LoggingEventHandler,
    AlertingEventHandler,
    HistoryEventHandler,
)

# Create watcher
watcher = SchemaWatcher()

# Add sources
watcher.add_source(FileSchemaSource("schema.json"))
watcher.add_source(PolarsSchemaSource(lambda: pl.read_csv("data.csv"), "data"))
watcher.add_source(DictSchemaSource({"id": "Int64"}, "manual"))

# Add handlers
watcher.add_handler(LoggingEventHandler())
watcher.add_handler(HistoryEventHandler(history))
watcher.add_handler(AlertingEventHandler(alert_manager))

# Lifecycle control
watcher.start(poll_interval=60, daemon=True)
watcher.pause()
watcher.resume()
watcher.stop()

# Check immediately
events = watcher.check_now()
```

### 변경 알림

영향 분석을 통한 향상된 경고:

```python
from truthound.profiler.evolution import (
    BreakingChangeAlertManager,
    ImpactAnalyzer,
    ColumnRemovedChange,
)

# Setup impact analyzer with consumer mappings
analyzer = ImpactAnalyzer()
analyzer.register_consumer("dashboard", ["users", "orders"])
analyzer.register_consumer("reports", ["users", "products"])
analyzer.register_query("users", "SELECT email FROM users")

# Create alert manager
manager = BreakingChangeAlertManager(
    impact_analyzer=analyzer,
    alert_storage_path="./alerts.json",
)

# Create alert
changes = [ColumnRemovedChange("email", "Utf8")]
alert = manager.create_alert(changes, source="users")

print(f"Alert: {alert.title}")
print(f"Impact Scope: {alert.impact.scope.value}")
print(f"Affected Consumers: {alert.impact.affected_consumers}")
print(f"Risk Level: {alert.impact.data_risk_level}/5")
print(f"Recommendations:")
for rec in alert.impact.recommendations:
    print(f"  - {rec}")

# Track alerts
history = manager.get_alert_history(status="open")
manager.acknowledge_alert(alert.alert_id)
manager.resolve_alert(alert.alert_id)

# Get statistics
stats = manager.get_stats()
print(f"Total: {stats['total']}, Open: {stats['open']}")
```

알림에 대한 경고 포맷:

```python
# Slack
slack_payload = alert.format_slack_message()

# Email
subject, html_body = alert.format_email()
```

## 팩토리 함수

사전 구성된 구성 요소 만들기:

```python
from truthound.profiler.evolution import (
    create_watcher,
    create_rename_detector,
)

# Create watcher with common settings
watcher = create_watcher(
    sources=[FileSchemaSource("schema.json")],
    poll_interval=60,
    enable_logging=True,
    enable_history=True,
    history_path="./history",
    on_change=lambda e: print(f"Change: {e.source}"),
    auto_start=True,
)

# Create rename detector with specific algorithm
detector = create_rename_detector(
    algorithm="jaro_winkler",
    threshold=0.85,
    require_type_match=True,
)
```

## 통합 예제

### CI/CD 파이프라인

```yaml
# GitHub Actions
- name: Check Schema Changes
  run: |
    th schema-check current.json -b baseline.json --fail-on-breaking
```

```python
# Python script for CI
from truthound.profiler.evolution import SchemaEvolutionDetector
import sys

detector = SchemaEvolutionDetector()
changes = detector.detect_changes(current, baseline)

breaking = [c for c in changes if c.breaking]
if breaking:
    print("❌ Breaking changes detected:")
    for c in breaking:
        print(f"  - {c.description}")
    sys.exit(1)

print("✅ No breaking changes")
```

### Airflow의 DAG

```python
from airflow import DAG
from airflow.operators.python import PythonOperator

def check_schema():
    from truthound.profiler.evolution import SchemaHistory

    history = SchemaHistory.create(storage_type="file", path="/data/history")

    # Get current schema from database
    current = get_database_schema()

    # Save and check for breaking changes
    version = history.save(current)

    if version.has_breaking_changes():
        raise ValueError(f"Breaking changes: {version.changes_from_parent}")

with DAG("schema_monitor", schedule_interval="@daily") as dag:
    check_schema_task = PythonOperator(
        task_id="check_schema",
        python_callable=check_schema,
    )
```

### 슬랙 알림

```python
import requests
from truthound.profiler.evolution import (
    SchemaWatcher,
    BreakingChangeAlertManager,
    AlertingEventHandler,
)

class SlackNotifier:
    def __init__(self, webhook_url):
        self.webhook_url = webhook_url

    def send(self, alert):
        payload = alert.format_slack_message()
        requests.post(self.webhook_url, json=payload)
        return True

# Setup
manager = BreakingChangeAlertManager(notifiers=[
    SlackNotifier("https://hooks.slack.com/services/...")
])

watcher = SchemaWatcher()
watcher.add_handler(AlertingEventHandler(manager))
watcher.start()
```

## 권장 사항

### 1. 버전 전략 선택

- **시맨틱**: API 및 공유 스키마에 적합
- **타임스탬프**: 감사 추적에 가장 적합
- **Git과 같은**: 개발 환경에 가장 적합

### 2. 변경 정책

```python
# Define what constitutes breaking
BREAKING_TYPES = {
    ChangeType.COLUMN_REMOVED,
    ChangeType.TYPE_CHANGED,  # Only incompatible
    ChangeType.NULLABLE_CHANGED,  # Only nullable→non-nullable
}

# Allow grace period for breaking changes
MIN_DEPRECATION_DAYS = 30
```

### 3. 검출 튜닝 이름 바꾸기

```python
# Strict (production)
detector = ColumnRenameDetector(
    similarity_threshold=0.9,
    require_type_match=True,
)

# Lenient (development)
detector = ColumnRenameDetector(
    similarity_threshold=0.7,
    require_type_match=False,
)
```

### 4. 경고 설정

```python
# Critical alerts only
watcher.add_handler(AlertingEventHandler(
    alert_manager,
    only_breaking=True,
))

# All changes with logging
watcher.add_handler(LoggingEventHandler(
    min_severity=ChangeSeverity.INFO,
))
```

## 관련 가이드

- [드리프트 감지](drift-detection.md) - 데이터 분포 드리프트
- [품질 점수](quality-scoring.md) - 데이터 품질에 미치는 영향
- [체크포인트 기본](../checkpoint/basics.md) - CI/CD 통합
- [알림](../checkpoint/actions/notifications.md) - 경고 라우팅

## API 레퍼런스

전체 API 문서 제공:

- `truthound.profiler.evolution.SchemaEvolutionDetector`
- `truthound.profiler.evolution.SchemaHistory`
- `truthound.profiler.evolution.SchemaWatcher`
- `truthound.profiler.evolution.ColumnRenameDetector`
- `truthound.profiler.evolution.BreakingChangeAlertManager`
- `truthound.profiler.evolution.ImpactAnalyzer`

## 선언된 스키마 호환성

선언된 null 허용 여부는 `NullabilityCompatibilityChecker(old_nullable=..., new_nullable=...)`로 비교합니다. dtype에 nullability가 없으므로 값이나 표본에서 제약을 추정하지 않습니다. 공통 컬럼의 선언은 양쪽에 있어야 하고 실제 bool만 받습니다. nullable→non-nullable은 breaking입니다. `strict=True`는 보고된 문제를 모두 거부합니다. 규칙 예외·잘못된 verdict는 `CompatibilityAnalysisError`이며 완전 호환으로 바꾸지 않습니다. 실행 guard는 각 규칙 앞뒤에 적용합니다.

```python
import polars as pl
from truthound.profiler.evolution import NullabilityCompatibilityChecker, SchemaCompatibilityAnalyzer

analyzer = SchemaCompatibilityAnalyzer(
    rules=[NullabilityCompatibilityChecker(
        old_nullable={"x": True}, new_nullable={"x": False},
    )],
    strict=True,
)
report = analyzer.analyze({"x": pl.Int64}, {"x": pl.Int64})
assert not report.is_compatible
for issue in report.issues:
    print(issue.change_type.value, issue.breaking)
```
