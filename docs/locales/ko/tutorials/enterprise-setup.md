# 운영 환경 설정

CI/CD 파이프라인과 체크포인트에 Truthound를 연결하고 검증 결과를 알림으로 보내는 방법을 실습합니다.

## 실습 개요

다음 작업을 순서대로 진행합니다.

- CI/CD 파이프라인에 데이터 검증 추가
- 체크포인트로 반복 검증 구성
- Slack, 이메일, PagerDuty 등으로 알림 전송
- 운영 환경에 맞는 설정 적용

## 준비 사항

- Truthound 설치(`pip install "truthound[all]"`)
- GitHub Actions, GitLab CI 등 사용할 CI/CD 플랫폼에 접근할 수 있는 권한
- 선택 사항으로 Slack 웹훅 URL, 이메일 SMTP 설정 또는 사용할 알림 서비스의 인증 정보

## CI/CD 연동

### GitHub Actions

다음 내용을 `.github/workflows/data-quality.yml`에 저장합니다.

```yaml
name: Data Quality Check

on:
  push:
    paths:
      - 'data/**'
  pull_request:
    paths:
      - 'data/**'
  schedule:
    - cron: '0 6 * * *'  # Daily at 6 AM

jobs:
  validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Install Truthound
        run: pip install truthound[all]

      - name: Run validation
        run: truthound check data/input.csv --strict --min-severity medium

      - name: Check for drift
        run: |
          truthound compare data/baseline.csv data/current.csv \
            --format json > drift.json

      - name: Upload results
        uses: actions/upload-artifact@v4
        with:
          name: validation-results
          path: drift.json
```

### GitLab CI

다음 내용을 `.gitlab-ci.yml`에 저장합니다.

```yaml
data-quality:
  image: python:3.11
  stage: test
  script:
    - pip install truthound[all]
    - truthound check data/input.csv --strict --min-severity medium
    - truthound compare data/baseline.csv data/current.csv --format json > drift.json
  artifacts:
    reports:
      junit: validation-report.xml
    paths:
      - drift.json
  rules:
    - changes:
        - data/**/*
```

### Jenkins 파이프라인

```groovy
pipeline {
    agent any
    stages {
        stage('Validate Data') {
            steps {
                sh 'pip install truthound[all]'
                sh 'truthound check data/input.csv --strict --min-severity high'
            }
        }
        stage('Check Drift') {
            steps {
                sh 'truthound compare data/baseline.csv data/current.csv --format json > drift.json'
                archiveArtifacts artifacts: 'drift.json'
            }
        }
    }
    post {
        failure {
            emailext subject: 'Data Quality Check Failed',
                     body: 'Check ${BUILD_URL} for details',
                     to: 'data-team@company.com'
        }
    }
}
```

### CI용 Python 스크립트

```python
#!/usr/bin/env python3
"""Data quality check for CI/CD pipelines."""
import sys
import truthound as th
from truthound.drift import compare
from truthound.types import Severity

def main():
    # Run validation
    run = th.check("data/input.csv", min_severity="medium")

    # Check for critical issues
    if any(issue.severity == Severity.CRITICAL for issue in run.issues):
        critical_issues = [i for i in run.issues if i.severity == Severity.CRITICAL]
        print(f"CRITICAL: Found {len(critical_issues)} critical issues!")
        for issue in critical_issues:
            print(f"  - {issue.column}: {issue.issue_type}")
        sys.exit(1)

    # Check for drift
    drift = compare("data/baseline.csv", "data/current.csv")

    if drift.has_high_drift:
        print("WARNING: Significant drift detected!")
        for col_drift in drift.columns:
            if col_drift.result.drifted:
                print(f"  - {col_drift.column}: statistic={col_drift.result.statistic:.4f}")
        sys.exit(1)

    print(f"SUCCESS: All checks passed ({len(run.issues)} minor issues)")
    sys.exit(0)

if __name__ == "__main__":
    main()
```

## 체크포인트

체크포인트를 정의하면 어떤 데이터를 검사할지, 어떤 조치를 실행할지와 그 결과를 함께 관리할 수 있습니다.

### 기본 체크포인트

```python
from truthound.checkpoint import Checkpoint, CheckpointConfig, CheckpointStatus

# Configure checkpoint
config = CheckpointConfig(
    name="daily_sales_validation",
    data_source="data/sales.parquet",
    validators=["null", "duplicate", "range", "outlier"],
    min_severity="medium",
    fail_on_critical=True,
    fail_on_high=False,
    timeout_seconds=300,
)

# Create and run checkpoint
checkpoint = Checkpoint(config=config)
result = checkpoint.run()

# Check result
if result.status == CheckpointStatus.SUCCESS:
    print("Validation passed!")
else:
    print(f"Validation failed: {result.error}")
    for action_result in result.action_results:
        print(f"  Action: {action_result.action_name} - {action_result.status}")
```

### 후속 조치가 있는 체크포인트

```python
from truthound.checkpoint import Checkpoint, CheckpointConfig
from truthound.checkpoint.actions import (
    SlackNotification,
    EmailNotification,
    WebhookAction,
    NotifyCondition,
)

# Configure notifications
slack_action = SlackNotification(
    webhook_url="https://hooks.slack.com/services/xxx/yyy/zzz",
    channel="#data-alerts",
    notify_on=NotifyCondition.FAILURE,  # Only on failures
)

email_action = EmailNotification(
    smtp_host="smtp.company.com",
    smtp_port=587,
    from_addr="data-quality@company.com",
    to_addrs=["team@company.com"],
    notify_on=NotifyCondition.ALWAYS,  # Always notify
)

webhook_action = WebhookAction(
    url="https://api.company.com/webhooks/dq",
    method="POST",
    notify_on=NotifyCondition.ALWAYS,
)

# Create checkpoint with actions
config = CheckpointConfig(
    name="production_validation",
    data_source="data/production.parquet",
    validators=["null", "schema", "freshness"],
)

checkpoint = Checkpoint(config=config)
checkpoint.add_action(slack_action)
checkpoint.add_action(email_action)
checkpoint.add_action(webhook_action)

# Run - actions execute automatically based on result
result = checkpoint.run()
```

### YAML로 체크포인트 구성

다음 내용을 `checkpoints/sales_checkpoint.yaml`에 저장합니다.

```yaml
name: daily_sales_validation
data_source: data/sales.parquet

validators:
  - null
  - duplicate
  - range
  - outlier

validator_config:
  range:
    columns:
      amount:
        min: 0
        max: 1000000
  outlier:
    method: iqr
    threshold: 3.0

min_severity: medium
fail_on_critical: true
fail_on_high: false
timeout_seconds: 300

tags:
  environment: production
  team: data-platform

metadata:
  owner: data-team@company.com
  schedule: daily
```

CLI에서 실행합니다.

```bash
truthound checkpoint run checkpoints/sales_checkpoint.yaml
```

### 체크포인트 레지스트리

여러 체크포인트를 등록하고 관리할 수 있습니다.

```python
from truthound.checkpoint import CheckpointRegistry

# Create registry
registry = CheckpointRegistry()

# Load checkpoints from YAML
registry.load_from_yaml("checkpoints/sales_checkpoint.yaml")

# List all checkpoints
for name in registry.list_names():
    print(f"  - {name}")

# Retrieve and run a specific checkpoint
checkpoint = registry.get("daily_sales_validation")
result = checkpoint.run()
print(result.status)
```

## 알림 설정

### Slack 연동

```python
from truthound.checkpoint.actions import SlackNotification, NotifyCondition

slack = SlackNotification(
    webhook_url="https://hooks.slack.com/services/T00/B00/xxx",
    channel="#data-quality-alerts",
    username="Truthound Bot",
    icon_emoji=":mag:",
    notify_on=NotifyCondition.FAILURE,
)
```

### 이메일 연동

```python
from truthound.checkpoint.actions import EmailNotification, NotifyCondition

email = EmailNotification(
    smtp_host="smtp.gmail.com",
    smtp_port=587,
    smtp_user="alerts@company.com",
    smtp_password="app-specific-password",  # Use env var in production
    from_address="Data Quality <alerts@company.com>",
    to_addresses=["team@company.com", "manager@company.com"],
    notify_on=NotifyCondition.FAILURE,
)
```

### PagerDuty 연동

```python
from truthound.checkpoint.actions import PagerDutyAction, NotifyCondition

pagerduty = PagerDutyAction(
    routing_key="your-pagerduty-routing-key",
    notify_on=NotifyCondition.FAILURE,
)
```

### Discord 연동

```python
from truthound.checkpoint.actions import DiscordNotification, NotifyCondition

discord = DiscordNotification(
    webhook_url="https://discord.com/api/webhooks/xxx/yyy",
    username="Truthound",
    notify_on=NotifyCondition.ALWAYS,
)
```

### Telegram 연동

```python
from truthound.checkpoint.actions import TelegramNotification, NotifyCondition

telegram = TelegramNotification(
    bot_token="123456:ABC-DEF...",
    chat_id="-1001234567890",
    notify_on=NotifyCondition.FAILURE,
)
```

### 사용자 정의 웹훅

```python
from truthound.checkpoint.actions import WebhookAction

webhook = WebhookAction(
    url="https://api.company.com/data-quality/events",
    method="POST",
    headers={
        "Authorization": "Bearer ${DQ_API_TOKEN}",
        "Content-Type": "application/json",
    },
    payload_template={
        "checkpoint": "{checkpoint_name}",
        "status": "{status}",
        "issues": "{issue_count}",
        "timestamp": "{timestamp}",
    },
)
```

## 고급 알림 설정

### 규칙 기반 라우팅

검증 결과에 따라 알림을 받을 대상을 선택합니다.

```python
from truthound.checkpoint.routing import (
    ActionRouter,
    Route,
    SeverityRule,
    IssueCountRule,
    TimeWindowRule,
    AllOf,
    AnyOf,
)

# Create routing rules
critical_rule = SeverityRule(min_severity="critical")
many_issues_rule = IssueCountRule(min_issues=100)
business_hours = TimeWindowRule(start_hour=9, end_hour=17, weekdays_only=True)

# Combine rules
escalate_rule = AnyOf([
    critical_rule,
    AllOf([many_issues_rule, business_hours]),
])

# Create router with routes
router = ActionRouter()
router.add_route(Route(rule=escalate_rule, actions=[pagerduty, slack]))
router.add_route(Route(rule=critical_rule, actions=[email]))

# Use with checkpoint
checkpoint = Checkpoint(config, router=router)
```

### 중복 알림 제거

같은 알림이 반복 전송되는 것을 방지합니다.

```python
from truthound.checkpoint.deduplication import (
    NotificationDeduplicator,
    InMemoryDeduplicationStore,
    TimeWindow,
    SlidingWindowStrategy,
)

# Create deduplicator with sliding window
deduplicator = NotificationDeduplicator(
    store=InMemoryDeduplicationStore(),
    default_window=TimeWindow(seconds=3600),  # 1 hour window
)

# Check for duplicates
fingerprint = deduplicator.generate_fingerprint(
    checkpoint_name="data_quality",
    action_type="slack",
    severity="high",
)
if not deduplicator.is_duplicate(fingerprint):
    # Send notification
    deduplicator.mark_sent(fingerprint)
```

### 전송 빈도 제한

```python
from truthound.checkpoint.throttling import (
    ThrottlerBuilder,
    create_throttler,
)

# Build throttler with multiple limits using builder
throttler = (
    ThrottlerBuilder()
    .with_per_minute_limit(10)   # Max 10 per minute
    .with_per_hour_limit(50)     # Max 50 per hour
    .with_per_day_limit(200)     # Max 200 per day
    .build()
)

# Or use create_throttler helper
throttler = create_throttler(
    tokens_per_interval=10,
    interval_seconds=60,
)
```

### 단계별 대응 정책

```python
from truthound.checkpoint.escalation import (
    EscalationEngine,
    EscalationEngineConfig,
    EscalationPolicy,
    EscalationLevel,
    EscalationTarget,
    EscalationTrigger,
)

# Define escalation levels
level1 = EscalationLevel(
    level=1,
    delay_minutes=0,
    targets=[
        EscalationTarget.channel("#data-quality", "Slack channel"),
    ],
)

level2 = EscalationLevel(
    level=2,
    delay_minutes=15,
    targets=[
        EscalationTarget.email("oncall@company.com", "On-call email"),
    ],
)

# Create policy
policy = EscalationPolicy(
    name="critical_escalation",
    levels=[level1, level2],
    triggers=[EscalationTrigger.REPEATED_FAILURE],
    severity_filter=["critical", "high"],
)

# Create escalation engine
engine = EscalationEngine(EscalationEngineConfig(store_type="memory"))

# Register and trigger
engine.register_policy(policy)

async def notification_handler(record, level, targets):
    for target in targets:
        print(f"Notify {target.type.value}: {target.identifier}")
    return True

engine.set_notification_handler(notification_handler)
await engine.start()
await engine.trigger(
    incident_id="checkpoint:daily_sales_validation",
    policy_name="critical_escalation",
    context={"checkpoint_name": "daily_sales_validation", "status": "failure"},
)
await engine.stop()
```

## 저장소 백엔드

### S3에 저장

```python
from truthound.stores.backends.s3 import S3Store
import truthound as th

store = S3Store(
    bucket="validation-results",
    prefix="truthound/",
    region="us-west-2",
)

# Save validation result
from truthound.stores import ValidationResult
run_result = th.check("customers.csv")
stored_result = ValidationResult.from_report(run_result, data_asset="customers.csv")
run_id = store.save(stored_result)

# Retrieve result
stored_result = store.get(run_id)
```

### 데이터베이스에 저장

```python
from truthound.stores.backends.database import DatabaseStore, PoolingConfig

store = DatabaseStore(
    connection_url="postgresql://user:pass@localhost/truthound",
    pooling=PoolingConfig(
        pool_size=10,
        max_overflow=20,
        enable_circuit_breaker=True,
    ),
)

# Save validation result
run_id = store.save(stored_result)
```

### 팩토리 함수로 저장소 생성

```python
from truthound.stores import get_store

# Get filesystem store
fs_store = get_store("filesystem", base_path=".truthound/results")

# Get S3 store
s3_store = get_store("s3", bucket="my-bucket", region="us-west-2")
```

## 모니터링과 지표

### Prometheus 연동

```python
from truthound.infrastructure.metrics import configure_metrics, get_metrics

# Configure and start HTTP endpoint
configure_metrics(
    enabled=True,
    enable_http=True,
    port=9090,
    service="truthound",
    environment="production",
)

# Get metrics manager
metrics = get_metrics()

# Record validator metrics
with metrics.validator.time("not_null", "users", "email"):
    # Run validation
    pass

# Record checkpoint metrics
metrics.checkpoint.execution_started("daily_check")
metrics.checkpoint.execution_completed("daily_check", success=True, issues=5)

# Metrics available at http://localhost:9090/metrics
# - truthound_validations_total
# - truthound_issues_total
# - truthound_validation_duration_seconds
```

### 대시보드 연동

```python
# Export results for Grafana/DataDog
result = checkpoint.run()

metrics = {
    "validation_passed": result.success,
    "issue_count": len(result.validation_run.issues) if result.validation_run else 0,
    "duration_ms": result.duration_ms,
    "timestamp": result.run_time.isoformat(),
}

# Send to your metrics backend
```

## 환경별 설정

### 환경 변수 사용

```python
import os
from truthound.checkpoint import CheckpointConfig

config = CheckpointConfig(
    name="production_validation",
    data_source=os.environ["DATA_SOURCE_PATH"],
)

# Notifications from env
slack_webhook = os.environ.get("SLACK_WEBHOOK_URL")
if slack_webhook:
    from truthound.checkpoint.actions import SlackNotification
    checkpoint.add_action(SlackNotification(webhook_url=slack_webhook))
```

### 설정 프로필

```python
from truthound.infrastructure.config import ConfigManager, ConfigProfile

# Create config manager with environment-specific profiles
manager = ConfigManager()

# Define profiles
dev_profile = ConfigProfile(
    name="development",
    settings={
        "log_level": "DEBUG",
        "storage_backend": "filesystem",
    },
)

prod_profile = ConfigProfile(
    name="production",
    settings={
        "log_level": "INFO",
        "storage_backend": "s3",
    },
)

manager.register_profile(dev_profile)
manager.register_profile(prod_profile)

# Activate profile based on environment
env = os.environ.get("ENVIRONMENT", "development")
manager.activate_profile(env)

# Access settings
print(f"Active profile: {manager.active_profile.name}")
print(f"Settings: {manager.get_all_settings()}")
```

## 커밋 전 검사

커밋 전에 데이터 검증을 실행하도록 훅을 추가합니다.

```yaml
# .pre-commit-config.yaml
repos:
  - repo: local
    hooks:
      - id: truthound-check
        name: Truthound Data Validation
        entry: truthound check
        language: system
        files: \.(csv|parquet|json)$
        args: ['--strict', '--min-severity', 'high']
```

## 운영 지침

### 1. 기준 데이터 준비

```python
# Create baseline schema before production
schema = th.learn("production_sample.csv", infer_constraints=True)
schema.save("schemas/production_v1.yaml")
```

### 2. 심각도별 필터 적용

```python
# Development: see all issues
run = th.check(data, min_severity="low")

# Production: only actionable issues
run = th.check(data, min_severity="medium", catch_exceptions=False)
```

### 3. 스키마 버전 관리

```yaml
# schemas/sales_v2.yaml
version: "2.0"
created: "2024-01-15"
columns:
  ...
```

### 4. 추세 모니터링

```python
# Track metrics over time using AnalyticsService
from truthound.checkpoint.analytics import (
    AnalyticsService,
    InMemoryTimeSeriesStore,
)

# Create analytics service
service = AnalyticsService(store=InMemoryTimeSeriesStore())

# Record checkpoint executions
service.record_execution(
    checkpoint_name="daily_sales",
    success=True,
    duration_ms=1234.5,
    issues=5,
)

# Analyze trends
trend = service.analyze_trend("daily_sales", period_days=30)
print(f"Trend direction: {trend.direction}")
print(f"Trend slope: {trend.slope}")

# Detect anomalies
anomalies = service.detect_anomalies("daily_sales", period_days=7)
for anomaly in anomalies:
    print(f"Anomaly: {anomaly.type} at {anomaly.timestamp}")
```

## 다음 단계

- [데이터 프로파일링](data-profiling.md)에서 데이터의 특성을 먼저 파악하세요.
- [사용자 정의 검증기](custom-validator.md)에서 업무 규칙을 구현하세요.
- [CI/CD 가이드](../guides/ci-cd.md)에서 상세 설정을 확인하세요.
- [체크포인트 CLI 명령](../cli/checkpoint/index.md)에서 명령과 옵션을 조회하세요.
