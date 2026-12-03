# 체크포인트 설정

Truthound 체크포인트는 작업, 라우팅 및 알림으로 검증 파이프라인을 오케스트레이션합니다.

## 빠른 시작

```python
from truthound.checkpoint import Checkpoint, CheckpointConfig

config = CheckpointConfig(
    name="daily_data_validation",
    data_source="users_table",
    validators=["not_null", "unique"],
    fail_on_critical=True,
)

checkpoint = Checkpoint(config)
result = checkpoint.run()
```

## CheckpointConfig

```python
from truthound.checkpoint import CheckpointConfig

config = CheckpointConfig(
    name="my_checkpoint",
    data_source="",                     # Data source identifier
    validators=None,                    # Validators to run
    validator_config={},                # Validator-specific config
    min_severity=None,                  # Minimum severity to report
    schema=None,                        # Schema path or object
    auto_schema=False,                  # Auto-generate schema
    run_name_template="%Y%m%d_%H%M%S",  # Run ID template
    tags={},                            # Custom tags
    metadata={},                        # Custom metadata
    fail_on_critical=True,              # Fail on critical issues
    fail_on_high=False,                 # Fail on high severity
    timeout_seconds=3600,               # Timeout (1 hour)
    sample_size=None,                   # Sample size (None = full)
)
```

| 매개변수 | 기본값 | 설명 |
|-----------|---------|-------------|
| `name` | default_checkpoint | 체크포인트 이름 |
| `fail_on_critical` | True | 중요한 문제에 대한 실패 |
| `fail_on_high` | False | 높은 심각도의 문제에 실패 |
| `timeout_seconds` | 3600 | 실행 시간 제한 |
| `auto_schema` | False | 스키마 자동 생성 |

## 동작 설정

### ActionConfig 자료

```python
from truthound.checkpoint.actions.base import ActionConfig, NotifyCondition

config = ActionConfig(
    name=None,                          # Action name
    enabled=True,                       # Enable/disable
    notify_on=NotifyCondition.ALWAYS,   # When to notify
    timeout_seconds=30,                 # Action timeout
    retry_count=0,                      # Retry attempts
    retry_delay_seconds=1.0,            # Retry delay
    fail_checkpoint_on_error=False,     # Fail checkpoint on error
    metadata={},                        # Custom metadata
)
```

**조건을 통지:**

| 조건 | 설명 |
|-----------|-------------|
| `ALWAYS` | 항상 실행 |
| `SUCCESS` | 오직 성공만을 |
| `FAILURE` | 오직 실패에 대하여 |
| `ERROR` | 오류일 때만 |
| `WARNING` | 경고만 있을 때 |
| `FAILURE_OR_ERROR` | 실패 또는 오류 |
| `NOT_SUCCESS` | 성공을 제외한 모든 것 |

### 슬랙 알림

```python
from truthound.checkpoint.actions.slack_notify import (
    SlackNotification,
    SlackConfig,
)

config = SlackConfig(
    webhook_url="https://hooks.slack.com/...",
    channel="#data-quality",            # Override channel
    username="Truthound",
    icon_emoji=":mag:",
    include_details=True,               # Include issue details
    mention_on_failure=["@oncall"],     # Users to mention
    custom_message=None,                # Custom message template
    notify_on=NotifyCondition.FAILURE,
)

action = SlackNotification(config)
```

### 이메일 알림

```python
from truthound.checkpoint.actions.email_notify import (
    EmailNotification,
    EmailConfig,
)

config = EmailConfig(
    # SMTP settings
    smtp_host="smtp.example.com",
    smtp_port=587,
    smtp_user="user@example.com",
    smtp_password="secret",
    use_tls=True,
    use_ssl=False,

    # Email settings
    from_address="truthound@example.com",
    to_addresses=["team@example.com"],
    cc_addresses=[],
    subject_template="[Truthound] {status} - {checkpoint}",
    include_html=True,

    # Provider (smtp, sendgrid, ses)
    provider="smtp",
    api_key=None,                       # For SendGrid/SES

    notify_on=NotifyCondition.FAILURE,
)

action = EmailNotification(config)
```

### PagerDuty

```python
from truthound.checkpoint.actions.pagerduty import (
    PagerDutyAction,
    PagerDutyConfig,
)

config = PagerDutyConfig(
    routing_key="your-routing-key",
    severity="error",                   # critical, error, warning, info
    auto_severity=True,                 # Map from validation severity
    component="data-quality",
    group="truthound",
    class_type="validation",
    custom_details={},
    dedup_key_template="{checkpoint}_{data_asset}",
    resolve_on_success=True,            # Auto-resolve on success
    api_endpoint="https://events.pagerduty.com/v2/enqueue",
    notify_on=NotifyCondition.FAILURE_OR_ERROR,
)

action = PagerDutyAction(config)
```

### 웹훅

```python
from truthound.checkpoint.actions.webhook import (
    WebhookAction,
    WebhookConfig,
)

config = WebhookConfig(
    url="https://api.example.com/webhook",
    method="POST",
    headers={"Content-Type": "application/json"},

    # Authentication
    auth_type="bearer",                 # none, basic, bearer, api_key
    auth_credentials={"token": "xxx"},

    payload_template=None,              # Custom payload template
    include_full_result=True,
    ssl_verify=True,
    success_codes=[200, 201, 202, 204],
    notify_on=NotifyCondition.ALWAYS,
)

action = WebhookAction(config)
```

### 결과 저장

```python
from truthound.checkpoint.actions.store_result import (
    StoreResultAction,
    StoreResultConfig,
)

config = StoreResultConfig(
    store_path="./truthound_results",
    store_type="file",                  # file, s3, gcs, database
    format="json",                      # json, yaml, parquet
    partition_by="date",                # date, checkpoint, status
    retention_days=0,                   # 0 = unlimited
    include_validation_details=True,
    compress=False,
    notify_on=NotifyCondition.ALWAYS,
)

action = StoreResultAction(config)
```

## 라우팅 설정

### ActionRouter

```python
from truthound.checkpoint.routing.base import (
    ActionRouter,
    Route,
    RouteMode,
    RoutePriority,
)

router = ActionRouter(
    mode=RouteMode.ALL_MATCHES,         # Routing mode
    default_actions=[],                 # Fallback actions
)
```

**경로 모드:**

| 모드 | 설명 |
|------|-------------|
| `FIRST_MATCH` | 첫 번째 일치하는 경로에서 중지 |
| `ALL_MATCHES` | 일치하는 모든 경로 실행 |
| `PRIORITY_GROUP` | 가장 높은 우선 순위 그룹 실행 |

**경로 우선 순위:**

| 중요도 | 값 |
|----------|-------|
| `CRITICAL` | 100 |
| `HIGH` | 80 |
| `NORMAL` | 50 |
| `LOW` | 20 |
| `DEFAULT` | 0 |

### 경로 설정

```python
from truthound.checkpoint.routing.rules import (
    SeverityRule,
    IssueCountRule,
    StatusRule,
    PassRateRule,
    AllOf,
    AnyOf,
)

# Create routes
route = Route(
    name="critical_alerts",
    rule=SeverityRule(min_severity="critical"),
    actions=[pagerduty_action],
    priority=RoutePriority.CRITICAL,
    enabled=True,
    stop_on_match=False,
)

router.add_route(route)

# Complex rule with combinators
complex_rule = AllOf([
    SeverityRule(min_severity="high"),
    IssueCountRule(min_issues=10),
])

router.add_route(Route(
    name="high_volume_alerts",
    rule=complex_rule,
    actions=[slack_action, email_action],
))
```

### 사용 가능한 규칙

| 규칙 | 설명 |
|------|-------------|
| `SeverityRule` | 최소 심각도별 일치 |
| `IssueCountRule` | 문제 수별 일치 |
| `StatusRule` | 상태별 일치 |
| `TagRule` | 태그로 일치 |
| `PassRateRule` | 패스율별 일치 |
| `TimeWindowRule` | 시간별 일치 |
| `DataAssetRule` | 데이터 자산별 일치 |
| `MetadataRule` | 메타데이터로 일치 |
| `ErrorRule` | 오류 발생 |
| `AlwaysRule` | 항상 일치 |
| `NeverRule` | 일치하지 않음 |

**결합자:**

| 결합자 | 설명 |
|------------|-------------|
| `AllOf` | 모든 규칙은 일치해야 합니다(AND). |
| `AnyOf` | 모든 규칙은 일치해야 합니다(OR). |
| `NotRule` | 규칙 삭제 |

### YAML 설정

```yaml
# routing.yaml
mode: all_matches

default_actions:
  - type: slack
    webhook_url: "${SLACK_WEBHOOK}"
    notify_on: failure

routes:
  - name: critical_alerts
    rule:
      type: severity
      min_severity: critical
    actions:
      - type: pagerduty
        routing_key: "${PAGERDUTY_KEY}"
    priority: critical
    enabled: true

  - name: high_volume
    rule:
      type: all_of
      rules:
        - type: severity
          min_severity: high
        - type: issue_count
          min_count: 10
    actions:
      - type: email
        to_addresses: ["team@example.com"]
```

```python
from truthound.checkpoint.routing.config import RouteConfigParser

parser = RouteConfigParser()
router = parser.parse_file("routing.yaml")
```

## 중복 제거 설정

중복된 알림을 방지합니다.

```python
from truthound.checkpoint.deduplication.protocols import (
    TimeWindow,
    WindowUnit,
    NotificationFingerprint,
)

# Time window configuration
window = TimeWindow(
    value=300,
    unit=WindowUnit.SECONDS,
)

# Convenience constructors
window = TimeWindow(minutes=5)
window = TimeWindow(hours=1)
window = TimeWindow(days=1)

# Generate fingerprint
fingerprint = NotificationFingerprint.generate(
    checkpoint_name="daily_data_validation",
    action_type="slack",
    severity="critical",
    data_asset="users_table",
)

# From checkpoint result
fingerprint = NotificationFingerprint.from_checkpoint_result(
    checkpoint_result,
    action_type="slack",
    include_issues=True,
    include_metadata=False,
)
```

### 창 전략

| 전략 | 설명 |
|----------|-------------|
| `SlidingWindowStrategy` | 롤링 타임 창 |
| `TumblingWindowStrategy` | 고정 시간 버킷 |
| `SessionWindowStrategy` | 활동 기반 창 |
| `AdaptiveStrategy` | 적응 창 크기 |

### 중복 제거 저장소

```python
from truthound.checkpoint.deduplication.stores import (
    InMemoryDeduplicationStore,
    RedisStreamsDeduplicationStore,
)

# In-memory (development)
store = InMemoryDeduplicationStore(max_size=10000)

# Redis Streams (production)
store = RedisStreamsDeduplicationStore(
    redis_url="redis://localhost:6379",
    stream_prefix="truthound:dedup:",
    max_stream_length=10000,
)
```

## 스로틀링 설정

속도 제한 알림.

```python
from truthound.checkpoint.throttling.protocols import (
    ThrottlingConfig,
    RateLimit,
    RateLimitScope,
    TimeUnit,
)

config = ThrottlingConfig(
    per_minute_limit=10,
    per_hour_limit=100,
    per_day_limit=500,
    burst_multiplier=1.0,               # Allow burst
    scope=RateLimitScope.GLOBAL,        # Rate limit scope
    algorithm="token_bucket",           # Algorithm
    enabled=True,
    priority_bypass=False,              # Bypass for critical
    priority_threshold="critical",
    queue_on_throttle=False,            # Queue throttled
    max_queue_size=1000,
)

# Custom rate limits
custom_limits = {
    "slack": [
        RateLimit.per_minute(5),
        RateLimit.per_hour(50),
    ],
    "email": [
        RateLimit.per_hour(10),
        RateLimit.per_day(50),
    ],
}
```

**최소 주문 수량:**

| 범위 | 설명 |
|-------|-------------|
| `GLOBAL` | 모든 알림 |
| `PER_ACTION` | 동작 유형 당 |
| `PER_CHECKPOINT` | 체크포인트당 |
| `PER_ACTION_CHECKPOINT` | 동작당 + 체크포인트 |
| `PER_SEVERITY` | 심각도 수준 당 |
| `PER_DATA_ASSET` | 데이터 자산당 |
| `CUSTOM` | 사용자 지정 키 기능 |

### 스로틀러

```python
from truthound.checkpoint.throttling.throttlers import (
    TokenBucketThrottler,
    FixedWindowThrottler,
    SlidingWindowThrottler,
    CompositeThrottler,
    ThrottlerBuilder,
)

# Token bucket (default)
throttler = TokenBucketThrottler(config)

# Fixed window
throttler = FixedWindowThrottler(config)

# Sliding window
throttler = SlidingWindowThrottler(config)

# Builder pattern
throttler = (
    ThrottlerBuilder()
    .with_limit(RateLimit.per_minute(10))
    .with_limit(RateLimit.per_hour(100))
    .with_scope(RateLimitScope.PER_ACTION)
    .with_burst(1.5)
    .build()
)
```

## 에스컬레이션 설정

다중 레벨 에스컬레이션 정책을 구성합니다.

```python
from truthound.checkpoint.escalation.protocols import (
    EscalationTarget,
    EscalationTrigger,
    TargetType,
)

# Define escalation targets
target = EscalationTarget(
    type=TargetType.USER,
    identifier="@oncall",
    name="On-Call Engineer",
    priority=1,
)

# Factory methods
target = EscalationTarget.user("@john", name="John Doe")
target = EscalationTarget.team("data-team", name="Data Team")
```

**대상 유형:**

| 유형 | 설명 |
|------|-------------|
| `USER` | 개인 사용자 |
| `TEAM` | 팀/그룹 |
| `CHANNEL` | 채팅 채널 |
| `SCHEDULE` | 실시간 스케줄 |
| `WEBHOOK` | 웹훅 엔드포인트 |
| `EMAIL` | 이메일 주소 |
| `PHONE` | 전화번호 |
| `CUSTOM` | 사용자 지정 대상 |

**에스컬레이션 트리거:**

| 트리거 | 설명 |
|---------|-------------|
| `UNACKNOWLEDGED` | 시간에 인식되지 않음 |
| `UNRESOLVED` | 시간 내에 해결되지 않음 |
| `SEVERITY_UPGRADE` | 심각도가 높아짐 |
| `REPEATED_FAILURE` | 다중 실패 |
| `THRESHOLD_BREACH` | 임계값 초과 |
| `MANUAL` | 수동 에스컬레이션 |
| `SCHEDULED` | 예정된 에스컬레이션 |

### 에스컬레이션 스토어

```python
from truthound.checkpoint.escalation.stores import (
    InMemoryEscalationStore,
    RedisEscalationStore,
    SQLiteEscalationStore,
)

# In-memory
store = InMemoryEscalationStore()

# Redis
store = RedisEscalationStore(
    redis_url="redis://localhost:6379",
    prefix="truthound:escalation:",
)

# SQLite
store = SQLiteEscalationStore(
    db_path="./escalation.db",
)
```

## 전체 예제

```python
from truthound.checkpoint import Checkpoint, CheckpointConfig
from truthound.checkpoint.actions import SlackNotification, EmailNotification
from truthound.checkpoint.routing import ActionRouter, Route, RouteMode
from truthound.checkpoint.routing.rules import SeverityRule, AllOf, IssueCountRule

# Configure checkpoint
config = CheckpointConfig(
    name="daily_user_validation",
    data_source="users_table",
    validators=["not_null", "unique", "email_format"],
    fail_on_critical=True,
    timeout_seconds=1800,
    tags={"environment": "production"},
)

# Configure actions
slack = SlackNotification(SlackConfig(
    webhook_url="${SLACK_WEBHOOK}",
    channel="#data-quality",
    notify_on="failure",
))

email = EmailNotification(EmailConfig(
    smtp_host="smtp.example.com",
    to_addresses=["team@example.com"],
    notify_on="failure",
))

# Configure router
router = ActionRouter(mode=RouteMode.ALL_MATCHES)

router.add_route(Route(
    name="critical_alerts",
    rule=SeverityRule(min_severity="critical"),
    actions=[slack, email],
    priority="critical",
))

router.add_route(Route(
    name="high_volume",
    rule=AllOf([
        SeverityRule(min_severity="high"),
        IssueCountRule(min_issues=10),
    ]),
    actions=[slack],
    priority="high",
))

# Create and run checkpoint
checkpoint = Checkpoint(config)
checkpoint.set_router(router)
result = checkpoint.run()

print(f"Status: {result.status}")
if result.validation_view is not None:
    print(f"Issues: {result.validation_view.statistics.total_issues}")
```

## 환경 변수

```bash
# Slack
export SLACK_WEBHOOK=https://hooks.slack.com/...

# PagerDuty
export PAGERDUTY_KEY=your-routing-key

# Email
export SMTP_HOST=smtp.example.com
export SMTP_USER=user@example.com
export SMTP_PASSWORD=secret

# Redis (for deduplication/throttling)
export REDIS_URL=redis://localhost:6379
```
