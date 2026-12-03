# 프로파일러 설정

Truthound 프로파일러는 데이터를 분석하여 자동으로 유효성 검사 규칙을 생성합니다.

## 빠른 시작

```python
from truthound.profiler import profile, generate_suite

# Profile data
profile_result = profile(df)

# Generate validation suite
suite = generate_suite(df, strictness="medium")
```

## SuiteGeneratorConfig

Suite 생성을 위한 기본 구성.

```python
from truthound.profiler.suite_config import SuiteGeneratorConfig

config = SuiteGeneratorConfig(
    name="my_suite",
    strictness="medium",                # loose, medium, strict
    categories=CategoryConfig(),
    confidence=ConfidenceConfig(),
    output=OutputConfig(),
    generators=GeneratorConfig(),
    custom_options={},
)
```

### CategoryConfig

검증기 범주를 포함하도록 제어합니다.

```python
from truthound.profiler.suite_config import CategoryConfig

config = CategoryConfig(
    include=[],                         # Categories to include (empty = all)
    exclude=[],                         # Categories to exclude
    priority_order=[],                  # Preferred ordering
)

# Check if category should be included
if config.should_include("completeness"):
    # Include completeness validators
    pass
```

**사용 가능한 분류:**

- `schema` - 스키마 유효성 검사
- `completeness` - null/누락 값
- `uniqueness` - 독특한 제약 조건
- `distribution` - 값 분포
- `format` - 문자열 형식
- `pattern` - 레귤러 패턴
- `range` - 값 범위
- `consistency` - 교차 열 일관성

### ConfidenceConfig

신뢰 수준 필터링을 구성합니다.

```python
from truthound.profiler.suite_config import ConfidenceConfig

config = ConfidenceConfig(
    min_level="low",                    # low, medium, high
    include_rationale=True,             # Include rationale in output
    show_in_output=True,                # Show confidence level
)
```

| 수준 | 설명 |
|-------|-------------|
| `low` | 모든 감지된 규칙 |
| `medium` | 온건 한 신뢰 |
| `high` | 높은 신뢰도 |

### OutputConfig

출력 형식과 스타일을 설정합니다.

```python
from truthound.profiler.suite_config import OutputConfig

config = OutputConfig(
    format="yaml",                      # yaml, json, python, toml, checkpoint
    include_metadata=True,
    include_summary=True,
    include_description=True,
    group_by_category=False,
    sort_rules=True,
    indent=2,

    # Python-specific options
    code_style="functional",            # functional, class_based, declarative
    include_docstrings=True,
    include_type_hints=True,
    max_line_length=88,
)
```

**출력 형식:**

| 형식 | 설명 |
|--------|-------------|
| `yaml` | YAML 설정 파일 |
| `json` | JSON 설정 파일 |
| `python` | 파이썬 코드 |
| `toml` | TOML 설정 파일 |
| `checkpoint` | 체크포인트 설정 |

**파이썬 코드 스타일:**

| 스타일 | 설명 |
|-------|-------------|
| `functional` | 함수 기반 검증기 |
| `class_based` | 클래스 기반 검증기 |
| `declarative` | 선언적 정의 |

### GeneratorConfig

규칙 생성기를 설정합니다.

```python
from truthound.profiler.suite_config import GeneratorConfig

config = GeneratorConfig(
    mode="full",                        # full, fast, custom
    enabled_generators=[],              # Generators to enable
    disabled_generators=[],             # Generators to disable
    generator_options={},               # Generator-specific options
)

# Check if generator should be used
if config.should_use_generator("schema"):
    # Use schema generator
    pass

# Get generator options
opts = config.get_generator_options("completeness")
```

**생성기 모드:**

| 모드 | 설명 |
|------|-------------|
| `full` | 모든 발전기 |
| `fast` | 빠른 분석만 가능 |
| `custom` | 수동 선택 |

## 설정 사전 설정

```python
from truthound.profiler.suite_config import (
    SuiteGeneratorConfig,
    ConfigPreset,
)

# Use preset
config = SuiteGeneratorConfig.from_preset(ConfigPreset.DEFAULT)
config = SuiteGeneratorConfig.from_preset(ConfigPreset.STRICT)
config = SuiteGeneratorConfig.from_preset(ConfigPreset.PRODUCTION)
```

**사용 가능한 사전 설정:**

| 프리셋 | 엄격함 | 키 설정 |
|--------|-----------|--------------|
| `DEFAULT` | medium | 표준, 낮은 신뢰도 |
| `STRICT` | strict | 분류별 그룹, 중간 신뢰 |
| `LOOSE` | loose | 허용 규칙 |
| `MINIMAL` | loose | Schema 전용, 높은 신뢰도, 빠른 |
| `COMPREHENSIVE` | strict | 모든 카테고리, 낮은 신뢰도 |
| `SCHEMA_ONLY` | medium | 스키마 + 완성도만 |
| `FORMAT_ONLY` | medium | 형식 + 패턴만 |
| `CI_CD` | medium | 체크포인트 출력 형식 |
| `DEVELOPMENT` | loose | 파이썬 기능 스타일 |
| `PRODUCTION` | strict | 높은 신뢰, High Confidence |

## 설정 불러오기

```python
from truthound.profiler.suite_config import (
    load_config,
    save_config,
    SuiteGeneratorConfig,
)

# Load from file
config = load_config("suite_config.yaml")
config = load_config("suite_config.json")

# Load from environment
config = SuiteGeneratorConfig.from_env(prefix="TRUTHOUND_SUITE")

# Load from dictionary
config = SuiteGeneratorConfig.from_dict({
    "strictness": "strict",
    "categories": {"include": ["schema", "completeness"]},
})

# Clone with overrides
new_config = config.with_overrides(strictness="loose")

# Save to file
save_config(config, "suite_config.yaml")
```

**환경 변수:**

```bash
export TRUTHOUND_SUITE_STRICTNESS=strict
export TRUTHOUND_SUITE_MIN_CONFIDENCE=medium
export TRUTHOUND_SUITE_FORMAT=yaml
export TRUTHOUND_SUITE_INCLUDE_CATEGORIES=schema,completeness
export TRUTHOUND_SUITE_EXCLUDE_CATEGORIES=pattern
```

## 일정 설정

### 프로필 트리거

```python
from truthound.profiler.scheduling.triggers import (
    CronTrigger,
    IntervalTrigger,
    DataChangeTrigger,
    EventTrigger,
    CompositeTrigger,
    AlwaysTrigger,
    ManualTrigger,
)

# Cron-based scheduling
trigger = CronTrigger("0 2 * * *")              # Daily at 2 AM
trigger = CronTrigger("0 */6 * * *")            # Every 6 hours
trigger = CronTrigger("0 0 * * 0", timezone="UTC")  # Weekly

# Interval-based
trigger = IntervalTrigger(hours=6)
trigger = IntervalTrigger(minutes=30)
trigger = IntervalTrigger(days=1, hours=2)

# Data change trigger
trigger = DataChangeTrigger(
    change_threshold=0.05,              # 5% change threshold
    change_type="row_count",            # row_count, schema, hash
    min_interval_seconds=60,            # Minimum between runs
)

# Event-based
trigger = EventTrigger(event_name="profile_requested")

# Composite (combine multiple)
trigger = CompositeTrigger(
    triggers=[
        CronTrigger("0 2 * * *"),
        DataChangeTrigger(change_threshold=0.1),
    ],
    mode="any",                         # any = OR, all = AND
)

# Always/manual
trigger = AlwaysTrigger()               # Always run
trigger = ManualTrigger()               # Only manual
```

### 프로필 저장소

```python
from truthound.profiler.scheduling.storage import (
    InMemoryProfileStorage,
    FileProfileStorage,
)

# In-memory (development/testing)
storage = InMemoryProfileStorage(max_profiles=100)

# File-based (production)
storage = FileProfileStorage(
    base_path="./profiles",
    max_profiles=100,
    compress=False,                     # Enable gzip
)

# Storage operations
storage.save(profile, metadata={"source": "scheduled"})
last_profile = storage.get_last_profile()
last_run = storage.get_last_run_time()
profiles = storage.list_profiles(limit=10)
```

### SchedulerConfig

```python
from truthound.profiler.scheduling.scheduler import SchedulerConfig

config = SchedulerConfig(
    enable_incremental=True,            # Incremental profiling
    compute_data_hash=True,             # Track data changes
    save_history=True,                  # Save profile history
    on_profile_complete=None,           # Callback on completion
    on_profile_skip=None,               # Callback on skip
    max_history_age_days=30,            # History retention
    context_providers=[],               # Context provider functions
)
```

### IncrementalProfileScheduler

```python
from truthound.profiler.scheduling.scheduler import (
    IncrementalProfileScheduler,
    create_scheduler,
)

# Direct construction
scheduler = IncrementalProfileScheduler(
    trigger=CronTrigger("0 2 * * *"),
    storage=FileProfileStorage("./profiles"),
    config=SchedulerConfig(
        enable_incremental=True,
        compute_data_hash=True,
    ),
)

# Factory function
scheduler = create_scheduler(
    trigger_type="interval",            # interval, cron, manual, always
    storage_type="file",                # memory, file
    hours=1,
    storage_path="./profiles",
    enable_incremental=True,
)

# Run if trigger condition met
profile = scheduler.run_if_needed(data)

# Force run
profile = scheduler.run(data, incremental=True)

# Get next scheduled run
next_run = scheduler.get_next_run_time()

# Get run history
history = scheduler.get_run_history(limit=10)

# Get metrics
metrics = scheduler.get_metrics()
print(f"Total runs: {metrics.total_runs}")
print(f"Incremental: {metrics.incremental_runs}")
print(f"Skipped: {metrics.skipped_runs}")
```

## 스키마 진화 구성

### SchemaEvolutionDetector

```python
from truthound.profiler.evolution.detector import SchemaEvolutionDetector
from truthound.profiler.evolution.changes import (
    ChangeType,
    ChangeSeverity,
    CompatibilityLevel,
)

detector = SchemaEvolutionDetector(
    storage=storage,                    # Profile storage for baseline
    detect_renames=True,                # Detect column renames
    rename_similarity_threshold=0.8,    # 80% similarity for rename
)

# Detect changes
changes = detector.detect_changes(
    current_schema=profile.schema,
    baseline_schema=None,               # None = use stored baseline
)

# Get change summary
summary = detector.get_change_summary(changes)
print(f"Breaking changes: {summary.breaking_count}")
print(f"Total changes: {summary.total_count}")
```

**변경 유형:**

| 유형 | 설명 | 심각도 |
|------|-------------|----------|
| `COLUMN_ADDED` | 새 열 추가 | INFO |
| `COLUMN_REMOVED` | 열 삭제됨 | CRITICAL |
| `COLUMN_RENAMED` | 열 이름 변경 | CRITICAL |
| `TYPE_CHANGED` | 형식 변경됨 | 변수 |
| `NULLABLE_CHANGED` | Null 변경 | 변수 |
| `CONSTRAINT_ADDED` | 새 제약 조건 | WARNING |
| `CONSTRAINT_REMOVED` | 제약 제거됨 | WARNING |
| `DEFAULT_CHANGED` | 기본값 변경됨 | INFO |
| `ORDER_CHANGED` | 열 순서 변경됨 | INFO |

**심각성 변화:**

| 심각도 | 설명 |
|----------|-------------|
| `INFO` | 비파괴 변화 |
| `WARNING` | 잠재적으로 깨짐 |
| `CRITICAL` | 변화 속보 |

**호환성 수준:**

| 수준 | 설명 |
|-------|-------------|
| `FULL` | 앞뒤로 호환 가능 |
| `FORWARD` | 새 스키마는 이전 데이터를 읽을 수 있습니다. |
| `BACKWARD` | 오래된 스키마는 새 데이터를 읽을 수 있습니다. |
| `NONE` | 호환되지 않음 |

### 형식 호환성

호환 가능한 타입 변경 (비-breaking):

```
Int8 → Int16, Int32, Int64
Int16 → Int32, Int64
Int32 → Int64
UInt8 → UInt16, UInt32, UInt64
Float32 → Float64
```

## 스위트 실행 설정

### SuiteExecutor

```python
from truthound.profiler.integration.executor import (
    SuiteExecutor,
    ExecutionContext,
)

executor = SuiteExecutor(
    parallel=False,                     # Parallel execution
    fail_fast=False,                    # Stop on first failure
    max_workers=None,                   # Max parallel workers
    timeout_seconds=None,               # Execution timeout
    registry=None,                      # Validator registry
    listeners=[],                       # Execution listeners
    progress_reporter=None,             # Progress reporter
)

# Execution context
context = ExecutionContext(
    parallel=False,
    fail_fast=False,
    max_workers=4,
    timeout_seconds=300.0,
    dry_run=False,                      # Dry run mode
)

# Execute suite
result = executor.execute(suite, data, context)

# Async execution
result = await executor.execute_async(suite, data, context)
```

## 전체 예제

```python
from truthound.profiler import profile, generate_suite
from truthound.profiler.suite_config import (
    SuiteGeneratorConfig,
    CategoryConfig,
    ConfidenceConfig,
    OutputConfig,
)
from truthound.profiler.scheduling import (
    IncrementalProfileScheduler,
    CronTrigger,
    FileProfileStorage,
    SchedulerConfig,
)
from truthound.profiler.evolution import SchemaEvolutionDetector

# 1. Configure suite generation
suite_config = SuiteGeneratorConfig(
    name="production_validation",
    strictness="strict",
    categories=CategoryConfig(
        include=["schema", "completeness", "distribution"],
        exclude=["pattern"],
    ),
    confidence=ConfidenceConfig(
        min_level="medium",
        include_rationale=True,
    ),
    output=OutputConfig(
        format="yaml",
        group_by_category=True,
        include_metadata=True,
    ),
)

# 2. Configure scheduling
storage = FileProfileStorage("./profiles", max_profiles=100)

scheduler = IncrementalProfileScheduler(
    trigger=CronTrigger("0 2 * * *"),   # Daily at 2 AM
    storage=storage,
    config=SchedulerConfig(
        enable_incremental=True,
        compute_data_hash=True,
        save_history=True,
        max_history_age_days=30,
    ),
)

# 3. Configure schema evolution detection
detector = SchemaEvolutionDetector(
    storage=storage,
    detect_renames=True,
    rename_similarity_threshold=0.8,
)

# 4. Run profiling
profile_result = scheduler.run_if_needed(data)

if profile_result:
    # Check for schema changes
    changes = detector.detect_changes(profile_result.schema)

    if changes:
        summary = detector.get_change_summary(changes)
        print(f"Schema changes detected: {summary.total_count}")

        for change in changes:
            if change.breaking:
                print(f"  BREAKING: {change.description}")

    # Generate validation suite
    suite = generate_suite(data, config=suite_config)
    print(f"Generated {len(suite.validators)} validators")
```

## 환경 변수

```bash
# Suite generation
export TRUTHOUND_SUITE_STRICTNESS=medium
export TRUTHOUND_SUITE_MIN_CONFIDENCE=low
export TRUTHOUND_SUITE_FORMAT=yaml
export TRUTHOUND_SUITE_INCLUDE_CATEGORIES=schema,completeness

# Scheduling
export TRUTHOUND_PROFILE_INTERVAL_HOURS=6
export TRUTHOUND_PROFILE_STORAGE_PATH=./profiles
export TRUTHOUND_PROFILE_MAX_HISTORY_DAYS=30

# Schema evolution
export TRUTHOUND_DETECT_RENAMES=true
export TRUTHOUND_RENAME_THRESHOLD=0.8
```
