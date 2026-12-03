# 체크포인트 기본

체크포인트는 데이터 소스, 검증자 및 작업을 단일 실행 단위로 번들링하여 자동화된 데이터 품질 검증 파이프라인을 구성합니다.

## 체크포인트 만들기

### Python API

```python
from truthound.checkpoint import Checkpoint, CheckpointConfig
from truthound.checkpoint.actions import StoreValidationResult, SlackNotification

# Basic creation
checkpoint = Checkpoint(
    name="daily_user_validation",
    data_source="users.csv",
    validators=["null", "duplicate", "range"],
)

# Using Config object
config = CheckpointConfig(
    name="production_validation",
    data_source="s3://bucket/data.parquet",
    validators=["null", "duplicate", "range"],
    validator_config={
        "range": {"column": "age", "min": 0, "max": 120}
    },
    min_severity="medium",
    fail_on_critical=True,
    fail_on_high=False,
    timeout_seconds=3600,
    sample_size=100000,
    tags={"env": "production", "team": "data-platform"},
    metadata={"owner": "data-team@company.com"},
)

checkpoint = Checkpoint(config=config)
```

### YAML 설정

```yaml
# truthound.yaml
checkpoints:
  - name: daily_data_validation
    data_source: data/production.csv
    validators:
      - 'null'
      - duplicate
      - range
    validator_config:
      range:
        columns:
          age:
            min_value: 0
            max_value: 150
          price:
            min_value: 0
    min_severity: medium
    auto_schema: true
    tags:
      environment: production
      team: data-platform
    actions:
      - type: store_result
        store_path: ./truthound_results
        partition_by: date
      - type: slack
        webhook_url: https://hooks.slack.com/services/...
        notify_on: failure
```

## CheckpointConfig 속성

| 속성 | 유형 | 기본값 | 설명 |
|----------|------|---------|-------------|
| `name` | `str` | `"default_checkpoint"` | 고유한 체크포인트 이름 |
| `data_source` | `str \| Any` | `""` | 데이터 원본 경로 또는 개체 |
| `validators` | `list[str \| Validator]` | `None` | 실행할 검증기 목록 |
| `validator_config` | `dict` | `{}` | 검증자별 설정 |
| `min_severity` | `str` | `None` | 최소 심각도 필터(`critical`, `high`, `medium`, `low`) |
| `schema` | `str` | `None` | 스키마 파일 경로 |
| `auto_schema` | `bool` | `False` | 자동 스키마 추론 사용 |
| `run_name_template` | `str` | `"%Y%m%d_%H%M%S"` | run_id 세대 템플릿 |
| `fail_on_critical` | `bool` | `True` | 중대한 문제에 대한 실패로 취급 |
| `fail_on_high` | `bool` | `False` | 높은 문제에 실패로 취급 |
| `timeout_seconds` | `int` | `3600` | 실행 시간 초과(초) |
| `sample_size` | `int` | `None` | 샘플링 크기 (없음 = 모든 행) |
| `tags` | `dict[str, str]` | `{}` | 태그 (루팅, 필터링) |
| `metadata` | `dict[str, Any]` | `{}` | 메타데이터 |

## 체크포인트 실행

### 동시 실행

```python
# Single execution
result = checkpoint.run()

# Check result
print(result.status)           # CheckpointStatus.SUCCESS/FAILURE/ERROR/WARNING
print(result.run_id)           # Unique execution ID
print(result.duration_ms)      # Execution time (ms)
print(result.summary())        # Summary string

# Access canonical validation results
validation_run = result.validation_run
if validation_run is not None:
    print(len(validation_run.checks))
    print(len(validation_run.issues))

# Access compatibility statistics via validation_view
if result.validation_view is not None:
    print(result.validation_view.statistics.total_issues)
    print(result.validation_view.statistics.pass_rate)

# Check action results
for action_result in result.action_results:
    print(f"{action_result.action_name}: {action_result.status}")
```

### CLI 실행

```bash
# Execute checkpoint from YAML configuration file
truthound checkpoint run daily_data_validation --config truthound.yaml

# Ad-hoc execution
truthound checkpoint run quick_check \
    --data data.csv \
    --validators null,duplicate

# Strict mode (exit code 1 on issues found)
truthound checkpoint run my_check --config truthound.yaml --strict

# JSON output
truthound checkpoint run my_check --format json --output result.json

# Include GitHub Actions summary
truthound checkpoint run my_check --github-summary
```

## CheckpointStatus

실행 결과의 상태입니다.

```python
from truthound.checkpoint import CheckpointStatus

class CheckpointStatus(str, Enum):
    SUCCESS = "success"    # All validations passed
    FAILURE = "failure"    # Critical/High issues found (based on fail_on_* settings)
    ERROR = "error"        # Error occurred during execution
    WARNING = "warning"    # Issues found but within acceptable range
    RUNNING = "running"    # Currently executing
    PENDING = "pending"    # Waiting to execute
```

### 상태 결정 논리

```python
# CheckpointResult status is determined by the following logic
def determine_status(result, config):
    if result.error:
        return CheckpointStatus.ERROR

    validation = result.validation_view
    if validation is None:
        return CheckpointStatus.ERROR

    stats = validation.statistics

    # FAILURE if critical issues + fail_on_critical=True
    if config.fail_on_critical and stats.critical_issues > 0:
        return CheckpointStatus.FAILURE

    # FAILURE if high issues + fail_on_high=True
    if config.fail_on_high and stats.high_issues > 0:
        return CheckpointStatus.FAILURE

    # WARNING if issues exist
    if stats.total_issues > 0:
        return CheckpointStatus.WARNING

    return CheckpointStatus.SUCCESS
```

## CheckpointResult

실행 결과를 포함하는 데이터 클래스입니다.

```python
@dataclass
class CheckpointResult:
    run_id: str                              # Unique execution ID
    checkpoint_name: str                     # Checkpoint name
    run_time: datetime                       # Execution start time
    status: CheckpointStatus                 # Result status
    validation_run: ValidationRunResult | None  # Canonical result from th.check()
    action_results: list[ActionResult]       # List of action execution results
    data_asset: str                          # Validated data asset name
    duration_ms: float                       # Total duration (milliseconds)
    error: str | None                        # Error message (on error)
    metadata: dict[str, Any]                 # User metadata

    @property
    def validation_view(self) -> CheckpointValidationView | None:
        """Compatibility view derived from validation_run."""
```

### 결과 직렬화

```python
# Convert to dictionary
data = result.to_dict()

# Save as JSON
import json
with open("result.json", "w") as f:
    json.dump(data, f, indent=2, default=str)

# Restore from dictionary
restored = CheckpointResult.from_dict(data)
```

## 동작 추가

```python
from truthound.checkpoint.actions import (
    StoreValidationResult,
    SlackNotification,
    WebhookAction,
)

checkpoint = Checkpoint(
    name="with_actions",
    data_source="data.csv",
    validators=["null"],
    actions=[
        # Always store results
        StoreValidationResult(
            store_path="./results",
            partition_by="date",
            notify_on="always",
        ),
        # Slack notification on failure
        SlackNotification(
            webhook_url="https://hooks.slack.com/services/...",
            channel="#data-quality",
            notify_on="failure",
        ),
        # Webhook call
        WebhookAction(
            url="https://api.example.com/webhook",
            method="POST",
            notify_on="failure_or_error",
        ),
    ],
)
```

## 트리거 추가

자동 실행을 위한 트리거를 설정합니다.

```python
from truthound.checkpoint.triggers import ScheduleTrigger, CronTrigger

# Execute every hour
checkpoint = Checkpoint(
    name="hourly_check",
    data_source="data.csv",
    validators=["null"],
)
checkpoint.add_trigger(ScheduleTrigger(interval_hours=1))

# Use cron expression
checkpoint.add_trigger(CronTrigger(expression="0 9 * * 1"))  # Every Monday at 9 AM
```

## CheckpointRunner

여러 체크포인트를 자동으로 실행합니다.

```python
from truthound.checkpoint import CheckpointRunner

runner = CheckpointRunner(
    max_workers=4,
    result_callback=lambda r: print(f"Completed: {r.checkpoint_name}"),
    error_callback=lambda e: print(f"Error: {e}"),
)

# Add checkpoints
runner.add_checkpoint(checkpoint1)
runner.add_checkpoint(checkpoint2)

# Start background execution (trigger-based)
runner.start()

# Execute specific checkpoint once
result = runner.run_once("checkpoint1")

# Execute all checkpoints
results = runner.run_all()

# Iterate results
for result in runner.iter_results(timeout=1.0):
    print(result.summary())

# Shutdown
runner.stop()
```

## 레지스트리

이름으로 액세스하려면 글로벌 레지스트리에 체크포인트를 등록하십시오.

```python
from truthound.checkpoint import (
    CheckpointRegistry,
    register_checkpoint,
    get_checkpoint,
    list_checkpoints,
    load_checkpoints,
)

# Use global registry
register_checkpoint(checkpoint)

# Lookup by name
cp = get_checkpoint("my_check")
result = cp.run()

# List checkpoints
names = list_checkpoints()  # ['my_check', ...]

# Load from YAML
checkpoints = load_checkpoints("truthound.yaml")
for cp in checkpoints:
    register_checkpoint(cp)

# Custom registry
registry = CheckpointRegistry()
registry.register(checkpoint)

if "my_check" in registry:
    cp = registry.get("my_check")
```

## 다음 단계

- [동작 상세 정보](./actions/index.md) - 14개의 액션 타입 설명
- [트리거 세부 정보](./triggers.md) - 4개의 방아쇠 유형
- [라우팅](./routing.md) - 규칙 기반 작업 라우팅
- [비동기 실행](./async.md) - 비동기 실행
