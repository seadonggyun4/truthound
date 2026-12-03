# 체크포인트 & CI/CD 통합 (6단계)

Truthound의 체크포인트 시스템은 엔터프라이즈급 CI/CD 통합을 통해 자동화된 데이터 품질 검증 파이프라인을 오케스트레이션하기 위한 포괄적인 프레임워크를 제공합니다.

## 목차

1. [개요](#overview)
2. [빠른 시작](#quick-start)
3. [핵심 구성 요소](#core-components)
4. [동작](#actions)
5. [트리거](#triggers)
6. [비동기 실행](#async-execution)
7. [거래 관리](#transaction-management)
8. [CI/CD 연동](#cicd-integration)
9. [CI 리포터](#ci-reporters)
10. [CheckpointRunner](#checkpointrunner)
11. [레지스트리](#registry)
12. [고급 알림](#advanced-notifications)
13. [권장 사항](#best-practices)
14. [API 레퍼런스](#api-reference)
15. [기업 평가](#enterprise-assessment)

---

## 개요 <span id="overview"></span>

체크포인트는 데이터 소스, 검증자, 작업 및 트리거를 수동 또는 자동으로 실행할 수 있는 재사용 가능한 검증 파이프라인으로 결합합니다.

- **자동 검증 파이프라인**: 한 번 정의, 어디서든 실행
- **12 CI/CD 플랫폼 지원**: 주요 CI 시스템과의 네이티브 통합
- **비동기 실행**: 비차단, 높은 처리량 검증
- **거래 관리**: 보상과 idempotency를 가진 사가 패턴
- **유연한 트리거**: 스케줄, Cron, 이벤트 및 파일 기반 트리거

### 아키텍처

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Checkpoint                                   │
├─────────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌────────────┐ │
│  │ DataSource  │  │ Validators  │  │   Actions   │  │  Triggers  │ │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └─────┬──────┘ │
│         │                │                │                │        │
│         └────────────────┼────────────────┼────────────────┘        │
│                          ▼                ▼                          │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │                    CheckpointRunner                              ││
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐ ││
│  │  │   Sync      │  │   Async     │  │  Transaction Coordinator │ ││
│  │  │  Execution  │  │  Execution  │  │  (Saga + Idempotency)    │ ││
│  │  └─────────────┘  └─────────────┘  └─────────────────────────┘ ││
│  └─────────────────────────────────────────────────────────────────┘│
│                          │                                           │
│                          ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────┐│
│  │                     CI/CD Reporters                              ││
│  │  GitHub │ GitLab │ Jenkins │ CircleCI │ Azure │ Bitbucket │ ... ││
│  └─────────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────┘
```

---

## 빠른 시작 <span id="quick-start"></span>

### 기본 사용법

```python
from truthound.checkpoint import Checkpoint
from truthound.checkpoint.actions import (
    StoreValidationResult,
    SlackNotification,
)

# Create a checkpoint
checkpoint = Checkpoint(
    name="daily_user_validation",
    data_source="users.csv",
    validators=["null", "duplicate", "range"],
    actions=[
        StoreValidationResult(store_path="./results"),
        SlackNotification(
            webhook_url="https://hooks.slack.com/...",
            notify_on="failure",
            channel="#data-quality"
        ),
    ],
)

# Run the checkpoint
result = checkpoint.run()
print(result.summary())
```

### CLI 사용법

```bash
# Initialize a sample configuration
truthound checkpoint init -o truthound.yaml

# Run a checkpoint from config
truthound checkpoint run daily_data_validation --config truthound.yaml

# Run ad-hoc checkpoint
truthound checkpoint run quick_check --data data.csv --validators null,duplicate

# List checkpoints
truthound checkpoint list --config truthound.yaml

# Validate configuration
truthound checkpoint validate truthound.yaml
```

---

## 핵심 구성 요소 <span id="core-components"></span>

### CheckpointConfig

```python
from truthound.checkpoint import Checkpoint, CheckpointConfig

config = CheckpointConfig(
    name="production_validation",
    data_source="s3://bucket/data.parquet",
    validators=["null", "duplicate", "range"],
    min_severity="medium",
    schema="schema.yaml",
    auto_schema=False,
    run_name_template="%Y%m%d_%H%M%S",
    tags={"env": "production", "team": "data-platform"},
    metadata={"owner": "data-team@company.com"},
    fail_on_critical=True,
    fail_on_high=False,
    timeout_seconds=3600,
    sample_size=100000,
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
  - regex
  validator_config:
    regex:
      patterns:
        email: ^[\w.+-]+@[\w-]+\.[\w.-]+$
        product_code: ^[A-Z]{2,4}[-_][0-9]{3,6}$
        phone: ^(\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}$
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
  - type: update_docs
    site_path: ./truthound_docs
    include_history: true
  - type: slack
    webhook_url: https://hooks.slack.com/services/YOUR/WEBHOOK/URL
    notify_on: failure
    channel: '#data-quality'
  triggers:
  - type: schedule
    interval_hours: 24
    run_on_weekdays: [0, 1, 2, 3, 4]  # Mon-Fri
```

---

## 동작 <span id="actions"></span>

작업은 검증이 완료된 후에 실행됩니다. 결과를 저장하거나 알림을 보내거나 외부 시스템과 통합 할 수 있습니다.

### 사용 가능한 동작

| 작업 | 설명 | 주요 특징 |
|--------|-------------|--------------|
| `StoreValidationResult` | 파일 시스템, S3 또는 GCS에 결과 저장 | 분할, 압축, 보유 |
| `UpdateDataDocs` | HTML/Markdown 문서 생성 | 이력 추적 및 템플릿 |
| `SlackNotification` | 웹훅을 통해 슬랙 메시지 보내기 | 언급, 사용자 정의 포맷 |
| `EmailNotification` | 이메일 알림 보내기 | SMTP, SendGrid의 SES 지원 |
| `WebhookAction` | HTTP 엔드포인트 호출 | 인증 유형, 사용자 정의 헤더 |
| `PagerDutyAction` | PagerDuty 사건 생성/해결 | 성공에 대한 자동 해결 |
| `GitHubAction` | GitHub 작업 통합 | 요약, 출력, 주석 |
| `TeamsNotification` | Microsoft 팀 알림 | 적응 카드, 테마, 템플릿 |
| `OpsGenieAction` | OpsGenie 경고 관리 | 우선 순위, 응답자, 에스컬레이션 |
| `DiscordNotification` | 웹훅 알림 | 임베드, 멘션 |
| `TelegramNotification` | 텔레그램 봇 알림 | Markdown, 사진 |
| `CustomAction` | Python 콜백 또는 셸 명령 실행 | 완전한 유연성 |

### StoreValidationResult

```python
from truthound.checkpoint.actions import StoreValidationResult

action = StoreValidationResult(
    store_path="./results",      # Local path, s3://, or gs://
    store_type="file",           # file, s3, gcs
    format="json",               # json, yaml
    partition_by="date",         # date, checkpoint, status
    retention_days=30,
    compress=True,
)
```

### UpdateDataDocs

```python
from truthound.checkpoint.actions import UpdateDataDocs

action = UpdateDataDocs(
    site_path="./docs",
    format="html",               # html, markdown
    include_history=True,
    max_history_items=100,
    template="default",          # default, minimal, detailed
)
```

### SlackNotification

```python
from truthound.checkpoint.actions import SlackNotification

action = SlackNotification(
    webhook_url="https://hooks.slack.com/...",
    channel="#data-quality",
    notify_on="failure",         # always, success, failure, error
    mention_on_failure=["U12345", "@here"],
    include_details=True,
    custom_message="Data quality check completed",
)
```

### WebhookAction

```python
from truthound.checkpoint.actions import WebhookAction

action = WebhookAction(
    url="https://api.example.com/webhook",
    method="POST",
    auth_type="bearer",          # none, basic, bearer, api_key
    auth_credentials={"token": "${API_TOKEN}"},
    headers={"X-Custom-Header": "value"},
    include_full_result=True,
    timeout_seconds=30,
    retry_count=3,
)
```

### TeamsNotification

Microsoft Teams 알림(적응형 카드 포함):

```python
from truthound.checkpoint.actions import (
    TeamsNotification,
    TeamsConfig,
    AdaptiveCardBuilder,
    MessageTheme,
    create_teams_notification,
    create_failure_alert,
)

# Basic usage
action = TeamsNotification(
    webhook_url="https://outlook.office.com/webhook/...",
    notify_on="failure",
    channel="Data Quality",
    include_details=True,
)

# With custom Adaptive Card
builder = AdaptiveCardBuilder()
builder.add_header("Data Quality Alert")
builder.add_fact("Dataset", "users.csv")
builder.add_fact("Issues", "150")
builder.add_action_button("View Report", "https://...")

action = TeamsNotification(
    webhook_url="...",
    card_builder=builder,
    theme=MessageTheme.CRITICAL,
)

# Factory functions
action = create_failure_alert(
    webhook_url="...",
    mention_users=["user@company.com"],
)
```

### OpsGenieAction

우선 순위와 응답자 OpsGenie 경고 관리 :

```python
from truthound.checkpoint.actions import (
    OpsGenieAction,
    OpsGenieConfig,
    AlertPriority,
    ResponderType,
    Responder,
    create_opsgenie_action,
    create_critical_alert,
    create_team_alert,
)

# Basic usage
action = OpsGenieAction(
    api_key="${OPSGENIE_API_KEY}",
    notify_on="failure",
    priority=AlertPriority.P1,
    tags=["data-quality", "production"],
)

# With responders
action = OpsGenieAction(
    api_key="...",
    responders=[
        Responder(type=ResponderType.TEAM, name="data-platform"),
        Responder(type=ResponderType.USER, username="oncall@company.com"),
    ],
    visible_to=[
        Responder(type=ResponderType.TEAM, name="engineering"),
    ],
    auto_resolve_on_success=True,
)

# Factory functions
action = create_critical_alert(
    api_key="...",
    team="data-platform",
    escalation_policy="data-quality-escalation",
)
```

### DiscordNotification

웹훅 알림 설정하기:

```python
from truthound.checkpoint.actions import DiscordNotification, DiscordConfig

action = DiscordNotification(
    webhook_url="https://discord.com/api/webhooks/...",
    notify_on="failure",
    username="Truthound Bot",
    avatar_url="https://example.com/logo.png",
    embed_color=0xFF0000,  # Red for errors
    include_mentions=["@here"],
)

# With custom embed
action = DiscordNotification(
    webhook_url="...",
    embed_title="Data Quality Alert",
    embed_description="Validation failed for users.csv",
    embed_fields=[
        {"name": "Issues", "value": "150", "inline": True},
        {"name": "Severity", "value": "High", "inline": True},
    ],
)
```

### TelegramNotification

텔레그램 봇 알림:

```python
from truthound.checkpoint.actions import (
    TelegramNotification,
    TelegramConfig,
    TelegramNotificationWithPhoto,
)

# Basic text notification
action = TelegramNotification(
    bot_token="${TELEGRAM_BOT_TOKEN}",
    chat_id="-1001234567890",  # Channel/group ID
    notify_on="failure",
    parse_mode="Markdown",  # or "HTML"
)

# With photo (e.g., chart screenshot)
action = TelegramNotificationWithPhoto(
    bot_token="...",
    chat_id="...",
    photo_url="https://example.com/chart.png",
    caption="Data quality trend chart",
)

# Custom message template
action = TelegramNotification(
    bot_token="...",
    chat_id="...",
    message_template="""
🚨 *Data Quality Alert*

Dataset: `{checkpoint_name}`
Status: {status}
Issues: {issue_count}

View Report: `{report_url}`
""",
)
```

### CustomAction

```python
from truthound.checkpoint.actions import CustomAction

# Python callback
def my_callback(result):
    print(f"Checkpoint completed: {result.status}")
    if result.status == "failure":
        # Custom alerting logic
        send_custom_alert(result)
    return {"processed": True}

action = CustomAction(callback=my_callback)

# Shell command
action = CustomAction(
    shell_command="./scripts/notify.sh",
    environment={"API_KEY": "${SECRET_KEY}"},
    pass_result_as_json=True,
)
```

### 알림 조건

모든 동작은 `notify_on` 파라미터를 지원합니다:

| 조건 | 트리거 켜짐 |
|-----------|-------------|
| `always` | 모든 Run |
| `success` | 검사 통과 |
| `failure` | 검사 실패 |
| `error` | 시스템 오류 발생 |
| `failure_or_error` | 실패 또는 오류 |
| `not_success` | 성공하지 못한 상태 |

---

## 트리거 <span id="triggers"></span>

트리거는 체크포인트가 자동으로 실행되어야 하는지 여부를 결정합니다.

### ScheduleTrigger

시간 간격 기반 실행:

```python
from truthound.checkpoint.triggers import ScheduleTrigger

# Run every hour
trigger = ScheduleTrigger(interval_hours=1)

# Run every 30 minutes on weekdays
trigger = ScheduleTrigger(
    interval_minutes=30,
    run_on_weekdays=[0, 1, 2, 3, 4],  # Mon=0, Sun=6
    start_time=datetime(2024, 1, 1, 9, 0),  # Start at 9 AM
    end_time=datetime(2024, 12, 31, 18, 0),  # End at 6 PM
    timezone="America/New_York",
)
```

### CronTrigger

표준 cron 표현 지원 (5 또는 6 필드) :

```python
from truthound.checkpoint.triggers import CronTrigger

# Daily at midnight
trigger = CronTrigger(expression="0 0 * * *")

# Every 15 minutes
trigger = CronTrigger(expression="*/15 * * * *")

# Monday at 9am
trigger = CronTrigger(expression="0 9 * * 1")

# With seconds (6 fields)
trigger = CronTrigger(expression="30 0 9 * * 1")  # Monday 9:00:30
```

### EventTrigger

필터링 및 디보닝을 통한 이벤트 기반 실행:

```python
from truthound.checkpoint.triggers import EventTrigger

trigger = EventTrigger(
    event_type="data_updated",
    event_filter={"source": "production", "priority": "high"},
    debounce_seconds=60,       # Minimum time between triggers
    batch_events=True,         # Batch multiple events
    batch_window_seconds=30,   # Batch window
)

# Fire event programmatically
trigger.fire_event({
    "source": "production",
    "priority": "high",
    "table": "users",
    "rows_affected": 1500,
})
```

### FileWatchTrigger

해시 기반 검증을 통한 파일 시스템 변경 감지:

```python
from truthound.checkpoint.triggers import FileWatchTrigger

trigger = FileWatchTrigger(
    paths=["./data", "/shared/datasets"],
    patterns=["*.csv", "*.parquet"],
    recursive=True,
    events=["modified", "created"],  # modified, created, deleted
    ignore_patterns=[".*", "__pycache__", "*.tmp"],
    hash_check=True,           # Only trigger on content change
    poll_interval_seconds=5,
)
```

---

## 비동기 실행 <span id="async-execution"></span>

처리량이 높은 시나리오의 경우 비차단 실행에는 `AsyncCheckpoint`을 사용하십시오.

```python
import asyncio
from truthound.checkpoint import AsyncCheckpoint
from truthound.checkpoint.async_actions import AsyncSlackNotification

# Create async checkpoint
checkpoint = AsyncCheckpoint(
    name="async_validation",
    data_source="large_dataset.parquet",
    validators=["null", "duplicate"],
    actions=[
        AsyncSlackNotification(webhook_url="..."),
    ],
    max_concurrent_actions=5,
    execution_strategy="concurrent",  # sequential, concurrent, pipeline
)

# Run asynchronously
async def main():
    result = await checkpoint.run_async()
    print(result.summary())

asyncio.run(main())
```

### 실행 전략

```python
from truthound.checkpoint.async_base import (
    SequentialStrategy,
    ConcurrentStrategy,
    PipelineStrategy,
)

# Sequential: One action at a time
checkpoint = AsyncCheckpoint(
    execution_strategy=SequentialStrategy()
)

# Concurrent: All actions in parallel with limit
checkpoint = AsyncCheckpoint(
    execution_strategy=ConcurrentStrategy(max_concurrency=10)
)

# Pipeline: Staged execution
# Stage 1: Store result and update docs (parallel)
# Stage 2: Notify (after stage 1)
checkpoint = AsyncCheckpoint(
    execution_strategy=PipelineStrategy(
        stages=[[0, 1], [2]]  # Action indices
    )
)
```

### 여러 체크포인트를 동시에 실행

```python
from truthound.checkpoint import run_checkpoints_async

checkpoints = [checkpoint1, checkpoint2, checkpoint3]

results = await run_checkpoints_async(
    checkpoints,
    max_concurrent=5,
    context={"batch_id": "2024-01-15"},
)

for result in results:
    print(f"{result.checkpoint_name}: {result.status}")
```

### 비동기 콜백

```python
async def on_complete(result):
    await send_metrics_async(result.to_dict())

async def on_error(result):
    await alert_team_async(result.error)

checkpoint = AsyncCheckpoint(
    name="monitored_check",
    on_complete=on_complete,
    on_error=on_error,
)
```

---

## 거래 관리 <span id="transaction-management"></span>

Truthound은 Saga 패턴으로 엔터프라이즈급 트랜잭션 지원을 제공합니다.

### 보상적 행동

실패시 다시 롤백 할 수있는 작업 :

```python
from truthound.checkpoint.transaction import CompensatableAction

class DatabaseUpdateAction(CompensatableAction):
    def execute(self, result):
        # Forward action
        self.backup_id = create_backup()
        update_database(result)
        return ActionResult(status="success")

    def compensate(self, result, execute_result):
        # Rollback action
        restore_from_backup(self.backup_id)
        return ActionResult(status="compensated")
```

### 거래 코디네이터

```python
from truthound.checkpoint.transaction import TransactionCoordinator

coordinator = TransactionCoordinator(
    actions=[action1, action2, action3],
    compensation_strategy="reverse",  # reverse, parallel
    max_compensation_retries=3,
)

result = coordinator.execute(checkpoint_result)

if result.needs_rollback:
    coordinator.compensate(result)
```

### 이매진

중복된 실행 방지:

```python
from truthound.checkpoint.idempotency import IdempotencyService

service = IdempotencyService(
    store="redis://localhost:6379",  # Or filesystem, memory
    ttl_seconds=3600,
)

# Check before execution
idempotency_key = f"checkpoint:{name}:{run_id}"

if service.is_duplicate(idempotency_key):
    return cached_result

result = checkpoint.run()
service.mark_completed(idempotency_key, result)
```

---

## CI/CD 연동 <span id="cicd-integration"></span>

### GitHub 액션

```yaml
# .github/workflows/data-quality.yml
name: Data Quality Check

on:
  schedule:
    - cron: '0 0 * * *'
  push:
    paths:
      - 'data/**'
  pull_request:
    paths:
      - 'data/**'

jobs:
  validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Install Truthound
        run: pip install truthound[all]

      - name: Run Validation
        run: |
          truthound checkpoint run daily_data_validation \
            --config truthound.yaml \
            --github-summary \
            --strict
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          SLACK_WEBHOOK: ${{ secrets.SLACK_WEBHOOK }}

      - name: Upload Results
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: data-quality-report
          path: truthound_results/
```

### GitLab CI는이

```yaml
# .gitlab-ci.yml
stages:
  - validate

data-quality:
  stage: validate
  image: python:3.11-slim
  variables:
    PIP_CACHE_DIR: "$CI_PROJECT_DIR/.pip-cache"
  cache:
    paths:
      - .pip-cache/
  script:
    - pip install truthound[all]
    - truthound checkpoint run $CHECKPOINT_NAME --config truthound.yaml
  artifacts:
    when: always
    paths:
      - truthound_results/
      - truthound_docs/
    reports:
      dotenv: truthound.env
  rules:
    - if: $CI_PIPELINE_SOURCE == "schedule"
    - if: $CI_PIPELINE_SOURCE == "merge_request_event"
      changes:
        - data/**/*
```

### 젠킨스

```groovy
// Jenkinsfile
pipeline {
    agent any

    environment {
        SLACK_WEBHOOK = credentials('slack-webhook')
    }

    stages {
        stage('Setup') {
            steps {
                sh 'pip install truthound[all]'
            }
        }

        stage('Data Quality') {
            steps {
                sh '''
                    truthound checkpoint run daily_data_validation \
                        --config truthound.yaml \
                        --format json \
                        --output truthound-result.json
                '''
            }
            post {
                always {
                    archiveArtifacts artifacts: 'truthound-result.json'
                    junit 'truthound-junit.xml'
                }
                failure {
                    slackSend channel: '#data-quality',
                              message: "Data Quality Check Failed: ${env.BUILD_URL}"
                }
            }
        }
    }
}
```

### CircleCI

```yaml
# .circleci/config.yml
version: 2.1

jobs:
  data-quality:
    docker:
      - image: cimg/python:3.11
    steps:
      - checkout
      - run:
          name: Install Dependencies
          command: pip install truthound[all]
      - run:
          name: Run Validation
          command: |
            truthound checkpoint run daily_data_validation \
              --config truthound.yaml \
              --format json
      - store_test_results:
          path: test-results/truthound
      - store_artifacts:
          path: artifacts

workflows:
  nightly:
    triggers:
      - schedule:
          cron: "0 0 * * *"
          filters:
            branches:
              only: main
    jobs:
      - data-quality
```

### Azure DevOps은 다음을

```yaml
# azure-pipelines.yml
trigger:
  paths:
    include:
      - data/*

schedules:
  - cron: "0 0 * * *"
    displayName: Daily midnight run
    branches:
      include:
        - main

pool:
  vmImage: 'ubuntu-latest'

steps:
  - task: UsePythonVersion@0
    inputs:
      versionSpec: '3.11'

  - script: pip install truthound[all]
    displayName: 'Install Truthound'

  - script: |
      truthound checkpoint run $(CHECKPOINT_NAME) \
        --config truthound.yaml \
        --format json
    displayName: 'Run Data Quality Check'
    env:
      SLACK_WEBHOOK: $(SLACK_WEBHOOK)

  - publish: truthound_results
    artifact: DataQualityReport
    condition: always()
```

### CI 구성 생성

```python
from truthound.checkpoint.ci import (
    generate_github_workflow,
    generate_gitlab_ci,
    generate_jenkinsfile,
    generate_circleci_config,
    write_ci_config,
)

# Generate GitHub Actions workflow
workflow = generate_github_workflow(
    checkpoint_name="daily_data_validation",
    schedule="0 0 * * *",
    notify_slack=True,
    python_version="3.11",
)

# Generate all configs
write_ci_config("github", checkpoint_name="daily_data_validation")
write_ci_config("gitlab", checkpoint_name="daily_data_validation")
write_ci_config("jenkins", checkpoint_name="daily_data_validation")
```

---

## CI 리포터 <span id="ci-reporters"></span>

Truthound은 CI 환경을 자동으로 감지하고 해당 플랫폼에 맞는 리포터를 제공합니다:

### 지원되는 플랫폼

| 플랫폼 | 감지 | 주요 기능 |
|----------|-----------|----------|
| **GitHub 액션** | `GITHUB_ACTIONS=true` | 단계 요약, 주석, 출력 |
| **GitLab CI는이** | `GITLAB_CI=true` | 도텐브 아티팩트, ANSI 색상 |
| **젠킨스** | `JENKINS_URL` | JUnit XML, 속성 파일 |
| **CircleCI** | `CIRCLECI=true` | 테스트 결과 및 산출물 |
| **Azure DevOps은 다음을** | `TF_BUILD=True` | 변수 빌드 |
| **Bitbucket 파이프라인** | `BITBUCKET_BUILD_NUMBER` | 파이프 호환 가능 |
| **트래비스 CI** | `TRAVIS=true` | 환경 매핑 |
| **TeamCity** | `TEAMCITY_VERSION` | 서비스 메시지 |
| **Buildkite에서이** | `BUILDKITE=true` | 주석 API |
| **드론** | `DRONE=true` | 환경 변수 |
| **AWS CodeBuild에는** | `CODEBUILD_BUILD_ID` | BuildSpec 호환 |
| **GCP 클라우드 빌드** | `BUILDER_OUTPUT` | 환경 감지 |

### CI 리포터를 사용하여

```python
from truthound.checkpoint.ci import (
    detect_ci_platform,
    get_ci_environment,
    get_ci_reporter,
    is_ci_environment,
)

# Check if in CI
if is_ci_environment():
    env = get_ci_environment()
    print(f"Platform: {env.platform}")
    print(f"Repository: {env.repository}")
    print(f"Branch: {env.branch}")
    print(f"Commit: {env.commit_sha}")
    print(f"PR Number: {env.pr_number}")
    print(f"Run URL: {env.run_url}")

# Get platform-specific reporter
reporter = get_ci_reporter()
reporter.report_status(result)
reporter.set_output("total_issues", stats.total_issues)
reporter.set_output("status", result.status.value)
```

### GitHub 액션 리포터

```python
from truthound.reporters.ci import GitHubActionsReporter

reporter = GitHubActionsReporter(
    step_summary=True,      # Write to GITHUB_STEP_SUMMARY
    use_groups=True,        # Use ::group:: for collapsible sections
    emoji_enabled=True,     # Include emojis in output
    set_output=True,        # Set workflow outputs
)

# Report to GitHub
exit_code = reporter.report_to_ci(result)

# The reporter automatically:
# - Writes job summary in Markdown
# - Emits annotations (::error::, ::warning::, ::notice::)
# - Sets output variables via GITHUB_OUTPUT
```

### 사용자 정의 주석

```python
from truthound.reporters.ci.base import CIAnnotation, AnnotationLevel

annotation = CIAnnotation(
    message="Null values exceed threshold (15% > 5%)",
    level=AnnotationLevel.ERROR,
    file="data/users.csv",
    line=42,
    title="Data Quality Issue",
    validator_name="NullValidator",
)

reporter.format_annotation(annotation)
# Output: ::error file=data/users.csv,line=42,title=Data Quality Issue::Null values exceed threshold (15% > 5%)
```

---

## CheckpointRunner

러너는 트리거를 사용하여 체크포인트의 자동 실행을 관리합니다.

```python
from truthound.checkpoint import Checkpoint, CheckpointRunner
from truthound.checkpoint.triggers import ScheduleTrigger, CronTrigger

# Create checkpoints with triggers
hourly_metrics_check = Checkpoint(
    name="hourly_metrics_check",
    data_source="data.csv",
    validators=["null", "duplicate"],
).add_trigger(ScheduleTrigger(interval_hours=1))

daily_data_validation = Checkpoint(
    name="daily_data_validation",
    data_source="data.parquet",
    validators=["range", "distribution"],
).add_trigger(CronTrigger(expression="0 0 * * *"))

# Create runner
runner = CheckpointRunner(
    max_workers=4,
    result_callback=lambda r: print(f"Completed: {r.checkpoint_name}"),
    error_callback=lambda e: print(f"Error: {e}"),
)

# Add checkpoints
runner.add_checkpoint(hourly_metrics_check)
runner.add_checkpoint(daily_data_validation)

# Start background execution
runner.start()

# Run specific checkpoint once
result = runner.run_once("hourly_metrics_check")

# Run all checkpoints
results = runner.run_all()

# Iterate over results
for result in runner.iter_results(timeout=60):
    print(result.summary())

# Stop runner
runner.stop()
```

---

## 레지스트리 <span id="registry"></span>

글로벌 액세스를 위한 체크포인트 등록:

```python
from truthound.checkpoint import (
    Checkpoint,
    CheckpointRegistry,
    register_checkpoint,
    get_checkpoint,
    list_checkpoints,
    load_checkpoints,
)

# Create registry
registry = CheckpointRegistry()

# Register checkpoints
checkpoint = Checkpoint(name="my_check", data_source="data.csv")
registry.register(checkpoint)

# Or use global registry
register_checkpoint(checkpoint)

# Retrieve
cp = get_checkpoint("my_check")
result = cp.run()

# List all
names = list_checkpoints()
print(names)  # ['my_check', ...]

# Load from file
checkpoints = load_checkpoints("truthound.yaml")
for cp in checkpoints:
    registry.register(cp)

# Check existence
if "my_check" in registry:
    print("Checkpoint exists")
```

---

## 고급 알림 <span id="advanced-notifications"></span>

Truthound은 라우팅, 중복 제거, 스로틀링 및 에스컬레이션을 포함한 엔터프라이즈급 알림 관리를 제공합니다.

### 룰 기반 라우팅

조건에 따라 다른 동작에 대한 경로 알림:

```python
from truthound.checkpoint.routing import ActionRouter, SeverityRule, Route
from truthound.checkpoint.actions import SlackNotification, PagerDutyAction

router = ActionRouter()

# Critical alerts go to PagerDuty
router.add_route(Route(
    name="critical",
    rule=SeverityRule(min_severity="critical"),
    actions=[PagerDutyAction(service_key="...")],
    priority=1,
))

# High severity goes to Slack
router.add_route(Route(
    name="high",
    rule=SeverityRule(min_severity="high"),
    actions=[SlackNotification(webhook_url="...")],
    priority=2,
))

# Use with checkpoint
checkpoint = Checkpoint(
    name="daily_data_validation",
    data_source="data.csv",
    router=router,
)
```

**사용 가능한 규칙**: SeverityRule, IssueCountRule, StatusRule, TagRule, PassRateRule, TimeWindowRule, DataAssetRule, MetadataRule, ErrorRule, AlwaysRule, NeverRule

**결합자**: 복잡한 조건에 대해 `AllOf`, `AnyOf`, `NotRule`

### 알림 중복 제거

시간 창 내에서 중복된 알림을 방지하려면:

```python
from truthound.checkpoint.deduplication import (
    NotificationDeduplicator,
    InMemoryDeduplicationStore,
    TimeWindow,
)

deduplicator = NotificationDeduplicator(
    store=InMemoryDeduplicationStore(),
    default_window=TimeWindow(seconds=300),  # 5 minutes
)

fingerprint = deduplicator.generate_fingerprint(
    checkpoint_name="daily_data_validation",
    action_type="slack",
    severity="high",
)

if not deduplicator.is_duplicate(fingerprint):
    await action.execute(result)
    deduplicator.mark_sent(fingerprint)
```

**창 전략**: 슬라이딩, 텀블링, 세션, 적응형

**저장소 백엔드**: InMemory, 레디스 스트림

### 속도 제한 / 스로틀링

알림 주파수 제어:

```python
from truthound.checkpoint.throttling import ThrottlerBuilder, ThrottlingMiddleware

throttler = (
    ThrottlerBuilder()
    .with_per_minute_limit(10)
    .with_per_hour_limit(100)
    .with_per_day_limit(500)
    .build()
)

middleware = ThrottlingMiddleware(throttler=throttler)
throttled_action = middleware.wrap(slack_action)
```

**알고리즘**: 토큰 버킷, 고정 창, 슬라이딩 창, 컴포지트

### 에스컬레이션 정책

다중 레벨 경고 확대:

```python
from truthound.checkpoint.escalation import (
    EscalationPolicy,
    EscalationLevel,
    EscalationEngine,
)

policy = EscalationPolicy(
    name="critical_alerts",
    levels=[
        EscalationLevel(level=1, delay_minutes=0, targets=["team-lead"]),
        EscalationLevel(level=2, delay_minutes=15, targets=["manager"]),
        EscalationLevel(level=3, delay_minutes=30, targets=["director"]),
    ],
)

engine = EscalationEngine(policy=policy)
await engine.trigger("incident-123", context={"severity": "critical"})

# Later: acknowledge or resolve
await engine.acknowledge("incident-123", acknowledged_by="john@company.com")
await engine.resolve("incident-123", resolved_by="jane@company.com")
```

**주**: 펜딩 → TRIGGERED → 인증 → 절연 → 해결

**저장소 백엔드**: InMemory, 레디스, SQLite

---

## 권장 사항 <span id="best-practices"></span>

### 1. 구성 파일 사용

버전 제어 YAML 파일에 체크포인트 정의 저장:

```yaml
# truthound.yaml
checkpoints:
  - name: production_daily
    data_source: ${DATA_PATH}  # Use environment variables
    validators:
      - "null"
      - duplicate
    actions:
      - type: store_result
        store_path: ${RESULTS_PATH}
```

### 2. 적절한 알림 설정

```python
actions = [
    # Always store results for audit
    StoreValidationResult(notify_on="always"),

    # Update docs on success
    UpdateDataDocs(notify_on="success"),

    # Alert only on failures
    SlackNotification(notify_on="failure"),
    PagerDutyAction(notify_on="failure_or_error"),
]
```

### 3. CI에서 Strict Mode 사용

```bash
truthound checkpoint run my_check --strict
```

strict mode (`--strict`)에서, 종료 코드 1은 다음과 같은 경우에 반환된다:
- 모든 유효성 검사 문제가 발견됨(중요도에 관계없이)
- 체크포인트 상태가 "failure" 또는 "error"인 경우

이를 통해 CI 파이프라인이 모든 데이터 품질 문제에 대해 적절하게 실패할 수 있습니다.

### 4. 큰 데이터 집합을 위한 Async 활용

```python
# For large datasets, use async execution
checkpoint = AsyncCheckpoint(
    name="large_data_check",
    data_source="large_dataset.parquet",
    sample_size=100000,  # Sample for faster validation
    max_concurrent_actions=10,
)

result = await checkpoint.run_async()
```

### 5. 운영을 위한 Idempotency 실시

```python
from truthound.checkpoint.idempotency import IdempotencyService

service = IdempotencyService(store="redis://localhost:6379")

# Prevent duplicate runs
if not service.is_duplicate(run_key):
    result = checkpoint.run()
    service.mark_completed(run_key, result)
```

### 6. 시간에 따른 추세 모니터링

```python
StoreValidationResult(
    store_path="s3://bucket/dq-results",
    partition_by="date",
    retention_days=90,
)
```

---

## API 레퍼런스 <span id="api-reference"></span>

### CheckpointResult

```python
result = checkpoint.run()

result.run_id              # Unique run identifier
result.checkpoint_name     # Checkpoint name
result.run_time           # When the checkpoint ran
result.status             # CheckpointStatus (success/failure/error/warning)
result.validation_run     # ValidationRunResult from check()
result.validation_view    # Compatibility statistics/results projection
result.action_results     # List of ActionResult
result.duration_ms        # Execution duration in milliseconds
result.error              # Error message if failed
result.metadata           # Custom metadata dict

# Methods
result.to_dict()          # Serialize to dictionary
result.from_dict(d)       # Deserialize from dictionary
result.summary()          # Human-readable summary string
```

### CheckpointStatus

```python
from truthound.checkpoint.checkpoint import CheckpointStatus

CheckpointStatus.SUCCESS    # All validations passed
CheckpointStatus.FAILURE    # Validation failures detected
CheckpointStatus.WARNING    # Non-critical issues found
CheckpointStatus.ERROR      # System error occurred
```

### ActionResult

```python
from truthound.checkpoint.actions.base import ActionResult, ActionStatus

result = ActionResult(
    action_name="slack_notification",
    action_type="notification",
    status=ActionStatus.SUCCESS,
    message="Notification sent successfully",
    started_at=datetime.now(),
    completed_at=datetime.now(),
    duration_ms=150.5,
    details={"message_id": "abc123"},
)
```

### CIEnvironment

```python
from truthound.checkpoint.ci import get_ci_environment

env = get_ci_environment()

env.platform        # CIPlatform enum
env.is_ci           # bool
env.is_pr           # bool (is pull request)
env.branch          # str
env.commit_sha      # str
env.commit_message  # str
env.pr_number       # int | None
env.pr_target_branch # str
env.repository      # str (owner/repo)
env.run_id          # str
env.run_url         # str
env.actor           # str (user who triggered)
env.job_name        # str
env.workflow_name   # str
```

---

## 기업 평가 <span id="enterprise-assessment"></span>

### 기능 완전성

| 기능 | 상태 | 참고 |
|---------|--------|-------|
| Core 체크포인트 | ✅ | 완전한 구현 |
| 다중 동작 | ✅ | 12 기본 제공 작업 |
| 4개의 방아쇠 유형 | ✅ | 일정, 크론, 이벤트, FileWatch |
| 비동기 실행 | ✅ | 네이티브 async/await |
| 거래 관리 | ✅ | 사가 패턴 |
| 이매진 | ✅ | 중복 방지 |
| 12개 CI 플랫폼 | ✅ | 업계 최고의 커버리지 |
| JUnit XML 출력 | ✅ | 젠킨스/CI |
| 룰 기반 라우팅 | ✅ | 11 규칙, 조합기, 파이썬 / Jinja2 엔진 |
| 알림 중복 제거 | ✅ | InMemory/레디스, 4가지 창 전략 |
| 요청 빈도 제한 | ✅ | 토큰 버킷, 5개의 스로틀러 타입 |
| 에스컬레이션 정책 | ✅ | 상태 기계, 3 스토리지 백엔드 |

### 코드 메트릭

| 지표 | 값 |
|--------|-------|
| **전체 LOC** | ~25,000 |
| **LOC 테스트** | ~4,600 |
| **테스트 파일** | 5 |
| **CI 플랫폼** | 12 |
| **동작 유형** | 12 |
| **트리거 유형** | 4 |

### Great Expectations과 비교

| 기능 | Great Expectations | Truthound |
|---------|-------------------|-----------|
| 체크포인트 정의 | ✅ | ✅ |
| 다중 동작 | ✅ | ✅ |
| 스케줄 트리거 | ✅ | (+ 크론) |
| 이벤트 트리거 | ♦ 제한 | ✅ 전체 지원 |
| 파일 감시 트리거 | ❌ | ✅ |
| 비동기 실행 | ❌ | ▸ 소녀 |
| 거래/사가 | ❌ | ✅ |
| 이매진 | ❌ | ✅ |
| CI 플랫폼 | 3-4 | 12 |
| JUnit 산출 | 플러그인 | ► 붙박이 |
| 룰 기반 라우팅 | ❌ | § 11 규칙 |
| 중복 제거 | ❌ | ₩ InMemory/레디 |
| 요청 빈도 제한 | ❌ | ✅ 토큰 버킷 |
| 에스컬레이션 정책 | ❌ | ✅ APScheduler |

---

## 관련 문서

- [데이터 소스](../datasources.md) - 다양한 데이터 백엔드에 연결
- [검증기 가이드](../validators.md) - 검증기 작성 및 마이그레이션 지침
- [저장소 백엔드](../stores.md) - 유효성 검사 결과 저장
- [리포터 SDK](../reporters.md) - 출력 형식 및 사용자 정의
- [예제](../../tutorials/examples.md) - 전체 사용 예제
