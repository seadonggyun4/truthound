# 트리거

트리거는 체크포인트의 자동 실행 타이밍을 결정합니다. 이 트리거는 시간 기반, 크론 식, 이벤트 기반 및 파일 감시 방법을 지원합니다.

## 트리거 기본 클래스

모든 트리거는 `BaseTrigger[ConfigT]`에서 상속됩니다.

```python
# src/truthound/checkpoint/triggers/base.py

class TriggerStatus(str, Enum):
    """Trigger status."""
    ACTIVE = "active"      # Active
    PAUSED = "paused"      # Paused
    STOPPED = "stopped"    # Stopped
    ERROR = "error"        # Error


@dataclass
class TriggerConfig:
    """Trigger base configuration."""
    name: str | None = None           # Trigger name
    enabled: bool = True              # Enable status
    max_runs: int = 0                 # Maximum run count (0 = unlimited)
    run_immediately: bool = False     # Execute immediately on start
    catch_up: bool = False            # Catch up missed executions
    max_concurrent: int = 1           # Maximum concurrent executions
    metadata: dict = field(default_factory=dict)


@dataclass
class TriggerResult:
    """Trigger evaluation result."""
    should_run: bool          # Whether to run
    reason: str = ""          # Reason
    next_run: datetime | None = None  # Next run time
    context: dict = field(default_factory=dict)  # Additional context
```

---

## ScheduleTrigger

시간 간격 기반 트리거.

### 구성 (ScheduleConfig)

| 속성 | 유형 | 기본값 | 설명 |
|----------|------|---------|-------------|
| `interval_seconds` | `int` | `0` | 간격(초) |
| `interval_minutes` | `int` | `0` | 간격(분) |
| `interval_hours` | `int` | `0` | 배차간격(시간) |
| `start_time` | `datetime \| None` | `None` | 시작 시간 (없음 = 즉시) |
| `end_time` | `datetime \| None` | `None` | 종료 시간 (없음 = 무제한) |
| `run_on_weekdays` | `list[int] \| None` | `None` | 실행 일수 (0=월, 6=일) |
| `timezone` | `str \| None` | `None` | 시간대 |

### 사용 예시

```python
from truthound.checkpoint.triggers import ScheduleTrigger
from datetime import datetime

# Run every hour
trigger = ScheduleTrigger(interval_hours=1)

# Run every 30 minutes
trigger = ScheduleTrigger(interval_minutes=30)

# Run on weekdays (Mon-Fri) during business hours only
trigger = ScheduleTrigger(
    interval_minutes=30,
    run_on_weekdays=[0, 1, 2, 3, 4],  # Mon-Fri
    start_time=datetime(2024, 1, 1, 9, 0),   # From 9 AM
    end_time=datetime(2024, 12, 31, 18, 0),  # Until 6 PM
)

# Specify timezone
trigger = ScheduleTrigger(
    interval_hours=1,
    timezone="America/New_York",
)
```

### 체크포인트에 연결

```python
from truthound.checkpoint import Checkpoint

checkpoint = Checkpoint(
    name="hourly_check",
    data_source="data.csv",
    validators=["null"],
)

# Add trigger
checkpoint.add_trigger(ScheduleTrigger(interval_hours=1))
```

---

## CronTrigger

표준 cron 표현식을 사용하여 트리거합니다.

### 구성 (CronConfig)

| 속성 | 유형 | 기본값 | 설명 |
|----------|------|---------|-------------|
| `expression` | `str` | `""` | 크론 표현 (5 또는 6 필드) |
| `timezone` | `str \| None` | `None` | 시간대 |

### Cron 표현 형식

**5개의 분야** (표준):
```
minute hour day month weekday
```

**6 분야** (초 포함):
```
second minute hour day month weekday
```

### 필드 값

| 필드 | 범위 | 특수 문자 |
|-------|-------|-------------------|
| 두 번째 (선택 사항) | 0-59 | `*`, `,`, `-`, `/` |
| 분 | 0-59 | `*`, `,`, `-`, `/` |
| 시간 | 0-23 | `*`, `,`, `-`, `/` |
| 일 | 1-31 | `*`, `,`, `-`, `/` |
| 월 | 1-12 | `*`, `,`, `-`, `/` |
| 평일 | 0-6 (0=일요일) | `*`, `,`, `-`, `/` |

### 사용 예시

```python
from truthound.checkpoint.triggers import CronTrigger

# Every day at midnight
trigger = CronTrigger(expression="0 0 * * *")

# Every hour on the hour
trigger = CronTrigger(expression="0 * * * *")

# Every 15 minutes
trigger = CronTrigger(expression="*/15 * * * *")

# Every Monday at 9 AM
trigger = CronTrigger(expression="0 9 * * 1")

# Weekdays at 9 AM
trigger = CronTrigger(expression="0 9 * * 1-5")

# First day of every month at midnight
trigger = CronTrigger(expression="0 0 1 * *")

# 6 fields: Every day at 9:00:30
trigger = CronTrigger(expression="30 0 9 * * *")

# Specify timezone
trigger = CronTrigger(
    expression="0 9 * * *",
    timezone="Asia/Seoul",
)
```

---

## EventTrigger

외부 이벤트에 의해 유발됩니다.

### 구성 (EventConfig)

| 속성 | 유형 | 기본값 | 설명 |
|----------|------|---------|-------------|
| `event_type` | `str` | `""` | 이벤트 유형 (필터링용) |
| `event_filter` | `dict` | `{}` | 이벤트 필터 조건 |
| `debounce_seconds` | `int` | `0` | 데코레이션 시간(초) |
| `batch_events` | `bool` | `False` | 일괄 이벤트 처리 |
| `batch_window_seconds` | `int` | `30` | 일괄 처리 창 (초) |

### 사용 예시

```python
from truthound.checkpoint.triggers import EventTrigger

# Basic event trigger
trigger = EventTrigger(event_type="data_updated")

# Add filter conditions
trigger = EventTrigger(
    event_type="data_updated",
    event_filter={
        "source": "production",
        "priority": "high",
    },
)

# Debounce: Ignore duplicate events within 60 seconds
trigger = EventTrigger(
    event_type="data_updated",
    debounce_seconds=60,
)

# Batch processing: Collect events for 30 seconds then process at once
trigger = EventTrigger(
    event_type="data_updated",
    batch_events=True,
    batch_window_seconds=30,
)
```

### 화재

```python
# Programmatically fire events
trigger.fire_event({
    "source": "production",
    "priority": "high",
    "table": "users",
    "rows_affected": 1500,
})
```

---

## FileWatchTrigger

파일 시스템 변경에 트리거.

### 구성 (FileWatchConfig)

| 속성 | 유형 | 기본값 | 설명 |
|----------|------|---------|-------------|
| `paths` | `list[str]` | `[]` | 오시는 길 |
| `patterns` | `list[str]` | `["*"]` | 파일 패턴 (글로브) |
| `recursive` | `bool` | `True` | 하위 디렉터리 포함 |
| `events` | `list[str]` | `["modified"]` | 감지할 이벤트 |
| `ignore_patterns` | `list[str]` | `[]` | 무시할 패턴 |
| `hash_check` | `bool` | `True` | Hash-based 변경 감지 |
| `poll_interval_seconds` | `int` | `5` | 폴링 간격(초) |

### 이벤트 종류

| 이벤트 | 설명 |
|-------|-------------|
| `modified` | 수정된 파일 |
| `created` | 파일 생성됨 |
| `deleted` | 파일 삭제됨 |

### 사용 예시

```python
from truthound.checkpoint.triggers import FileWatchTrigger

# Watch specific directory
trigger = FileWatchTrigger(
    paths=["./data"],
    patterns=["*.csv", "*.parquet"],
)

# Multiple paths and recursive watch
trigger = FileWatchTrigger(
    paths=["./data", "/shared/datasets"],
    patterns=["*.csv", "*.parquet", "*.json"],
    recursive=True,
    events=["modified", "created"],
)

# Exclude specific files
trigger = FileWatchTrigger(
    paths=["./data"],
    patterns=["*.csv"],
    ignore_patterns=[".*", "__pycache__", "*.tmp", "test_*"],
)

# Hash-based change detection (triggers only on actual content changes)
trigger = FileWatchTrigger(
    paths=["./data"],
    patterns=["*.csv"],
    hash_check=True,  # Won't trigger on timestamp changes alone
    poll_interval_seconds=10,
)
```

---

## CheckpointRunner 사용

```python
from truthound.checkpoint import Checkpoint, CheckpointRunner
from truthound.checkpoint.triggers import ScheduleTrigger, CronTrigger

# Create checkpoint with triggers
hourly_check = Checkpoint(
    name="hourly_metrics",
    data_source="metrics.csv",
    validators=["null"],
)
hourly_check.add_trigger(ScheduleTrigger(interval_hours=1))

daily_check = Checkpoint(
    name="daily_data_validation",
    data_source="data.parquet",
    validators=["range", "distribution"],
)
daily_check.add_trigger(CronTrigger(expression="0 0 * * *"))

# Create and run the runner
runner = CheckpointRunner(
    max_workers=4,
    result_callback=lambda r: print(f"Completed: {r.checkpoint_name}"),
)

runner.add_checkpoint(hourly_check)
runner.add_checkpoint(daily_check)

# Start background execution (trigger monitoring)
runner.start()

# ... application logic ...

# Shutdown
runner.stop()
```

---

## YAML 설정 예제

```yaml
checkpoints:
  - name: hourly_metrics
    data_source: metrics.csv
    validators:
      - "null"
    triggers:
      # Every hour
      - type: schedule
        interval_hours: 1
        run_immediately: true

  - name: daily_data_validation
    data_source: data.parquet
    validators:
      - range
      - distribution
    triggers:
      # Every day at midnight
      - type: cron
        expression: "0 0 * * *"
        timezone: Asia/Seoul

  - name: file_based_check
    data_source: ./data/users.csv
    validators:
      - "null"
    triggers:
      # On file change
      - type: file_watch
        paths:
          - ./data
        patterns:
          - "*.csv"
        events:
          - modified
          - created
        hash_check: true
```

---

## 트리거 비교

| 트리거 | 사용 사례 | 장점 | 단점 |
|---------|----------|------------|---------------|
| **ScheduleTrigger** | 정규 실행 | 단순하고 예측 가능 | 정확한 시간을 지정하기는 어렵습니다. |
| **CronTrigger** | 복잡한 일정 | 유연한 표현 | 학습 곡선 필요 |
| **EventTrigger** | 이벤트 기반 | 즉각적인 응답 | 외부 시스템 필요 |
| **FileWatchTrigger** | 파일 변경 | 자동화 | 자원 소비 |

## 영구 실행기 이력

`RunnerConfig(journal_path="/private/state/runner.sqlite")`로 네이티브
`CheckpointRunner`의 로컬 영속화를 선택합니다. 트리거에 중복 없는 명시적 이름과
JSON 호환 설정을 지정하고 재시작 시 동일한 운영자 정의 체크포인트를 제공합니다.
실행 횟수·마지막 시각을 복원하고 미획득 예약을 재개하지만, 중단된 액션·콜백은
unknown으로 격리하여 해당 트리거를 차단합니다. 메모리 결과 대기열은 복원하지 않습니다.
추가 가변 상태를 가진 provider는 `export_runtime_state()`와
`restore_runtime_state(state)`를 구현해야 합니다. 기본 hook은 횟수·마지막 시각을
보존합니다.

`runner.recovery_status(limit=100, offset=0)`은 제한된 ID·상태를 조회합니다. 실행 종료
상태의 `recovery_resolve(identity, "completed" | "cancelled")`는 운영자가 독립적으로
확인한 결과를 기록하고 예약 회차를 소비하며 액션은 실행하지 않습니다.
`recovery_forget(identities)`는 선택한 완료·취소 기록만 삭제합니다. 실행이 끝난 뒤
`runner.close()`로 소유권을 해제합니다. 정지만으로는 소유권을 해제하지 않으며 임대
시간을 이유로 살아 있는 프로세스를 교체하지 않습니다. `edit_schedule`은 실행 종료
상태에서 간격·cron 설정을 편집하며 이력을 유지하고 cron 파서 캐시를 갱신합니다.
