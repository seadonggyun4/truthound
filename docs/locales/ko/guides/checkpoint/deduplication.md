# 알림 중복 제거

중복 알림을 방지하는 시스템입니다. 시간 창을 기반으로 동일한 알림의 반복된 전달을 억제합니다.

## 개요

```
Notification Request
        │
        ▼
┌───────────────────────────┐
│ NotificationDeduplicator  │
│                           │
│  1. Generate Fingerprint  │
│  2. Check Window Store    │
│  3. Decide: Allow/Suppress│
└───────────────────────────┘
        │
   ┌────┴────┐
   │         │
   ▼         ▼
[Allow]   [Suppress]
```

## 핵심 수업

### TimeWindow

중복 제거를 위한 시간 창입니다.

```python
from truthound.checkpoint.deduplication import TimeWindow, WindowUnit

class WindowUnit(str, Enum):
    SECONDS = "seconds"
    MINUTES = "minutes"
    HOURS = "hours"
    DAYS = "days"

# 5-minute window
window = TimeWindow(seconds=300)
window = TimeWindow(minutes=5)

# 1-hour window
window = TimeWindow(hours=1)

# 1-day window
window = TimeWindow(days=1)

# Combined
window = TimeWindow(hours=1, minutes=30)  # 90 minutes
```

### NotificationFingerprint

알림에 대한 고유 식별자입니다.

```python
@dataclass
class NotificationFingerprint:
    """Notification fingerprint."""
    key: str                  # Hash key (unique identifier)
    checkpoint_name: str      # Checkpoint name
    action_type: str          # Action type (slack, email, etc.)
    components: dict[str, Any] = field(default_factory=dict)  # Components used for fingerprint generation
    created_at: datetime = field(default_factory=datetime.now)  # Creation time
    metadata: dict[str, Any] = field(default_factory=dict)  # Additional metadata

    @classmethod
    def generate(
        cls,
        checkpoint_name: str,
        action_type: str,
        *,
        severity: str | None = None,      # Severity (optional)
        data_asset: str | None = None,    # Data asset (optional)
        issue_types: Sequence[str] | None = None,  # Issue types (optional)
        custom_key: str | None = None,    # Custom key (optional)
        algorithm: str = "sha256",        # Hash algorithm
        **extra_components: Any,
    ) -> "NotificationFingerprint": ...
```

### DeduplicationPolicy

중복 제거 정책.

```python
from truthound.checkpoint.deduplication import DeduplicationPolicy

class DeduplicationPolicy(str, Enum):
    NONE = "none"           # No deduplication
    BASIC = "basic"         # Differentiate by checkpoint + action_type
    SEVERITY = "severity"   # + differentiate by severity
    ISSUE_BASED = "issue_based"  # + differentiate by issue types
    STRICT = "strict"       # Use full fingerprint
    CUSTOM = "custom"       # User-defined function
```

---

## 기본 사용법

```python
from truthound.checkpoint.deduplication import (
    NotificationDeduplicator,
    DeduplicationConfig,
    InMemoryDeduplicationStore,
    TimeWindow,
    DeduplicationPolicy,
)

# Deduplication configuration
config = DeduplicationConfig(
    policy=DeduplicationPolicy.SEVERITY,
    default_window=TimeWindow(minutes=5),
)

# Create deduplicator
deduplicator = NotificationDeduplicator(
    store=InMemoryDeduplicationStore(),
    config=config,
)

# Check for duplicates (using checkpoint_result and action_type)
result = deduplicator.check(checkpoint_result, "slack", severity="high")

if result.should_send:
    # Send notification
    await action.execute(checkpoint_result)
    # Record delivery
    deduplicator.mark_sent(result.fingerprint)
else:
    print(f"Notification suppressed: {result.message}")

# Or simply use is_duplicate
if not deduplicator.is_duplicate(checkpoint_result, "slack", severity="high"):
    await action.execute(checkpoint_result)
```

---

## 저장소 백엔드

### InMemoryDeduplicationStore

단일 프로세스 사용을 위한 인메모리 저장소.

```python
from truthound.checkpoint.deduplication import InMemoryDeduplicationStore

store = InMemoryDeduplicationStore(
    max_size=10000,  # Maximum record count
    auto_cleanup_interval=60,  # Auto cleanup interval (seconds)
)

deduplicator = NotificationDeduplicator(store=store)
```

### RedisStreamsDeduplicationStore

분산 환경을 위한 Redis 스토어.

```python
from truthound.checkpoint.deduplication import RedisStreamsDeduplicationStore

store = RedisStreamsDeduplicationStore(
    redis_url="redis://localhost:6379",
    stream_key="truthound:dedup:stream",
    max_stream_length=10000,
)

deduplicator = NotificationDeduplicator(store=store)
```

---

## 창 전략 (4가지의 유형)

### SlidingWindowStrategy

고정된 시간 창입니다. 창 안의 모든 알림을 억제합니다.

```python
from truthound.checkpoint.deduplication import SlidingWindowStrategy, TimeWindow

strategy = SlidingWindowStrategy(
    window=TimeWindow(minutes=5),
)

# Example:
# 10:00:00 - First notification → Allowed
# 10:02:00 - Same notification → Suppressed (within 5 minutes)
# 10:06:00 - Same notification → Allowed (5 minutes elapsed)
```

### TumblingWindowStrategy

겹쳐지지 않는 고정 버킷.

```python
from truthound.checkpoint.deduplication import TumblingWindowStrategy

strategy = TumblingWindowStrategy(
    bucket_size=TimeWindow(minutes=15),
)

# Example: 15-minute buckets
# 10:00-10:15 bucket: Only first notification allowed
# 10:15-10:30 bucket: New bucket, first notification allowed
```

### SessionWindowStrategy

이벤트 기반 세션. 세션은 알림이 없는 기간 후에 종료됩니다.

```python
from truthound.checkpoint.deduplication import SessionWindowStrategy

strategy = SessionWindowStrategy(
    gap=TimeWindow(minutes=10),  # New session if no notifications for 10 minutes
)

# Example:
# 10:00 - Notification → Session start, allowed
# 10:05 - Notification → Within session, suppressed
# 10:20 - Notification → Gap exceeded 10 minutes, new session, allowed
```

### AdaptiveWindowStrategy (예정)

알림 빈도에 따라 창 크기를 동적으로 조정합니다.

---

## 동작별 창 설정

각 작업 유형에 대해 다른 창을 구성할 수 있습니다.

```python
from truthound.checkpoint.deduplication import (
    NotificationDeduplicator,
    DeduplicationConfig,
    TimeWindow,
)

config = DeduplicationConfig(
    enabled=True,
    policy=DeduplicationPolicy.SEVERITY,
    default_window=TimeWindow(minutes=5),
    # Per-action windows
    action_windows={
        "pagerduty": TimeWindow(hours=1),     # PagerDuty: 1 hour
        "slack": TimeWindow(minutes=5),        # Slack: 5 minutes
        "email": TimeWindow(hours=24),         # Email: 24 hours
    },
    # Per-severity windows
    severity_windows={
        "critical": TimeWindow(minutes=1),     # Critical: 1 minute
        "high": TimeWindow(minutes=5),         # High: 5 minutes
        "medium": TimeWindow(minutes=15),      # Medium: 15 minutes
    },
)

deduplicator = NotificationDeduplicator(
    store=InMemoryDeduplicationStore(),
    config=config,
)
```

---

## 미들웨어 사용

중복 제거를 적용하기 위한 작업을 자동으로 래핑합니다.

```python
from truthound.checkpoint.deduplication import (
    DeduplicationMiddleware,
    deduplicated,
)
from truthound.checkpoint.actions import SlackNotification

# Using middleware
middleware = DeduplicationMiddleware(
    deduplicator=deduplicator,
)

slack_action = SlackNotification(webhook_url="...")
deduplicated_action = middleware.wrap(slack_action)

# Or using decorator
@deduplicated(window=TimeWindow(minutes=5))
async def send_notification(result):
    # Notification logic
    pass
```

---

## 통계 검색

```python
# Deduplication statistics
stats = deduplicator.get_stats()

print(f"Total evaluated: {stats.total_evaluated}")
print(f"Total suppressed: {stats.suppressed}")
print(f"Suppression ratio: {stats.suppression_ratio:.2%}")
print(f"Active fingerprints: {stats.active_fingerprints}")
```

---

## 전체 예제

```python
from truthound.checkpoint import Checkpoint
from truthound.checkpoint.deduplication import (
    NotificationDeduplicator,
    InMemoryDeduplicationStore,
    DeduplicationConfig,
    DeduplicationPolicy,
    DeduplicationMiddleware,
    TimeWindow,
)
from truthound.checkpoint.actions import SlackNotification, PagerDutyAction

# Deduplication configuration
config = DeduplicationConfig(
    enabled=True,
    policy=DeduplicationPolicy.SEVERITY,
    default_window=TimeWindow(minutes=5),
    action_windows={
        "pagerduty": TimeWindow(hours=1),
        "slack": TimeWindow(minutes=5),
    },
    severity_windows={
        "critical": TimeWindow(minutes=1),
    },
)

deduplicator = NotificationDeduplicator(
    store=InMemoryDeduplicationStore(),
    config=config,
)

# Wrap actions with middleware
middleware = DeduplicationMiddleware(deduplicator=deduplicator)

slack_action = middleware.wrap(
    SlackNotification(webhook_url="${SLACK_WEBHOOK}")
)

pagerduty_action = middleware.wrap(
    PagerDutyAction(routing_key="${PAGERDUTY_KEY}")
)

# Apply to checkpoint
checkpoint = Checkpoint(
    name="production_check",
    data_source="data.csv",
    validators=["null"],
    actions=[slack_action, pagerduty_action],
)
```

---

## YAML 설정

```yaml
deduplication:
  enabled: true
  policy: severity
  default_window:
    minutes: 5
  action_windows:
    pagerduty:
      hours: 1
    slack:
      minutes: 5
    email:
      hours: 24
  severity_windows:
    critical:
      minutes: 1
    high:
      minutes: 5
  store:
    type: redis  # or memory
    redis_url: redis://localhost:6379
```
