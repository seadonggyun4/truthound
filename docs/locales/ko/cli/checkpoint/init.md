# truthound checkpoint init

샘플 체크포인트 구성 파일을 초기화합니다. 이 명령은 빠른 설정을 위한 시작 설정을 생성합니다.

## 명령 구문

```bash
truthound checkpoint init [OPTIONS]
```

## 인수

이 명령은 필수 인수가 없습니다.

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--output` | `-o` | `truthound.yaml` | 출력 파일 경로 |
| `--format` | `-f` | `yaml` | 설정 형식 (yaml, json) |

## 설명

`checkpoint init` 명령은 샘플 구성 파일을 생성합니다.

1. **생성** 잘 문서화 된 구성 템플릿
2. **포함** 공통 검증기 구성 예제
3. **표시 내용** 작업 구성 패턴 (저장, 문서, 여유)
4. **제공** 트리거 구성 예제 (일정, cron)

## 예제

### 기본 초기화

```bash
truthound checkpoint init
```

출력:
```
Sample checkpoint config created: truthound.yaml

Edit the file to configure your checkpoints, then run:
  truthound checkpoint run <checkpoint_name> --config truthound.yaml
```

### 사용자 지정 출력 경로

```bash
truthound checkpoint init -o config/data-quality.yaml
```

### JSON 형식

```bash
truthound checkpoint init --format json -o truthound.json
```

## 생성된 설정

### YAML 출력 (기본값)

```yaml
checkpoints:
- name: daily_data_validation
  data_source: data/production.csv
  validators:
  - 'null'
  - duplicate
  - range
  validator_config:
    range:
      # Column-specific range constraints
      columns:
        age:
          min_value: 0
          max_value: 150
        price:
          min_value: 0
  # Note: For regex validation, use th.check() with RegexValidator directly:
  #   RegexValidator(pattern=r"^[\w.+-]+@[\w-]+\.[\w.-]+$", columns=["email"])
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
    run_on_weekdays:
    - 0
    - 1
    - 2
    - 3
    - 4

- name: hourly_metrics_check
  data_source: data/metrics.parquet
  validators:
  - 'null'
  - range
  validator_config:
    range:
      columns:
        value:
          min_value: 0
          max_value: 100
        count:
          min_value: 0
  actions:
  - type: webhook
    url: https://api.example.com/data-quality/events
    auth_type: bearer
    auth_credentials:
      token: ${API_TOKEN}
  triggers:
  - type: cron
    expression: 0 * * * *
```

### JSON 출력

```json
{
  "checkpoints": [
    {
      "name": "daily_data_validation",
      "data_source": "data/production.csv",
      "validators": ["null", "duplicate", "range"],
      "validator_config": {
        "range": {
          "columns": {
            "age": {"min_value": 0, "max_value": 150},
            "price": {"min_value": 0}
          }
        }
      },
      "min_severity": "medium",
      "auto_schema": true,
      "tags": {
        "environment": "production",
        "team": "data-platform"
      },
      "actions": [
        {
          "type": "store_result",
          "store_path": "./truthound_results",
          "partition_by": "date"
        },
        {
          "type": "update_docs",
          "site_path": "./truthound_docs",
          "include_history": true
        },
        {
          "type": "slack",
          "webhook_url": "https://hooks.slack.com/services/YOUR/WEBHOOK/URL",
          "notify_on": "failure",
          "channel": "#data-quality"
        }
      ],
      "triggers": [
        {
          "type": "schedule",
          "interval_hours": 24,
          "run_on_weekdays": [0, 1, 2, 3, 4]
        }
      ]
    },
    {
      "name": "hourly_metrics_check",
      "data_source": "data/metrics.parquet",
      "validators": ["null", "range"],
      "validator_config": {
        "range": {
          "columns": {
            "value": {"min_value": 0, "max_value": 100},
            "count": {"min_value": 0}
          }
        }
      },
      "actions": [
        {
          "type": "webhook",
          "url": "https://api.example.com/data-quality/events",
          "auth_type": "bearer",
          "auth_credentials": {"token": "${API_TOKEN}"}
        }
      ],
      "triggers": [
        {
          "type": "cron",
          "expression": "0 * * * *"
        }
      ]
    }
  ]
}
```

## 설정 섹션

### 체크포인트 정의

```yaml
checkpoints:
- name: my_checkpoint           # Required: unique identifier
  data_source: path/to/file.csv # Required: data file path
  validators:                   # Required: list of validators
  - 'null'
  - duplicate
```

### 검증기

```yaml
validators:
- 'null'        # Check for null values
- duplicate     # Check for duplicates
- range         # Check numeric ranges
```

!!! note "정규식 검증"
    RegexValidator은 단일 `pattern` 매개 변수를 필요로 하며 YAML 체크포인트 구성을 통해 구성 할 수 없습니다.
    Python API를 직접 사용:
    ```python
    from truthound.validators import RegexValidator
    th.check(data, validators=[RegexValidator(pattern=r"^[\w.+-]+@[\w-]+\.[\w.-]+$", columns=["email"])])
    ```

### 검증기 설정

```yaml
validator_config:
  range:
    columns:
      age:
        min_value: 0
        max_value: 150
```

### 동작

```yaml
actions:
- type: store_result          # Store validation results
  store_path: ./results
  partition_by: date

- type: update_docs           # Generate HTML documentation
  site_path: ./docs
  include_history: true

- type: slack                 # Slack notification
  webhook_url: ${SLACK_WEBHOOK_URL}
  notify_on: failure
  channel: '#data-quality'

- type: webhook               # Generic webhook
  url: https://api.example.com/webhook
  auth_type: bearer
  auth_credentials:
    token: ${API_TOKEN}
```

### 트리거

```yaml
triggers:
- type: schedule              # Time-interval based
  interval_hours: 24
  run_on_weekdays: [0, 1, 2, 3, 4]

- type: cron                  # Cron expression
  expression: "0 * * * *"     # Every hour
```

## 사용 사례

### 1. 새 프로젝트 설정

```bash
# Initialize new project
mkdir my-data-project && cd my-data-project
truthound checkpoint init
```

### 2. 빠른 시작

```bash
# Initialize, validate, and run
truthound checkpoint init

# Edit truthound.yaml to configure your data source...

# Run a checkpoint
truthound checkpoint run daily_data_validation --config truthound.yaml
```

### 3. CI/CD 템플렛

```bash
# Generate CI/CD-ready configuration
truthound checkpoint init -o .github/truthound.yaml
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류 (파일 쓰기 오류, 권한이 거부되거나 다른 오류가 있음) |

## 관련 명령

- [`checkpoint validate`](validate.md) - 구성 확인
- [`checkpoint run`](run.md) - 체크포인트 실행
- [`checkpoint list`](list.md) - 목록 체크포인트

## 관련 문서

- [시작 가이드](../../getting-started/quickstart.md)
- [CI/CD 연동](../../guides/ci-cd.md)
- [설정 레퍼런스](../../guides/configuration.md)
