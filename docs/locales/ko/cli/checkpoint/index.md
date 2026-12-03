# 체크포인트 명령

CI/CD 파이프라인 통합 명령을 통해 자동화된 데이터 품질 검증을 수행할 수 있습니다.

## 개요

| 명령 | 설명 | 주요 사용 사례 |
|---------|-------------|------------------|
| [`run`](run.md) | 검증 체크포인트 실행 | CI/CD 파이프라인 실행 |
| [`list`](list.md) | 사용 가능한 체크포인트 목록 | 설정 파일 탐색 |
| [`validate`](validate.md) | 설정 파일 검사 | 설정 검증 |
| [`init`](init.md) | 샘플 설정 초기화 | 빠른 설정 |

## 체크포인트 란 무엇입니까?

체크포인트는 다음을 정의하는 재사용 가능한 유효성 검사 구성입니다.

- **데이터 자산**: 유효성 검사할 파일 또는 데이터 원본
- **검증기**: 규칙 적용
- **알림**: 결과 전송 위치 (슬랙, 웹훅, GitHub)
- **저장소**: 결과를 지속하는 곳

## 워크플로우

```mermaid
graph LR
    A[checkpoint init] --> B[truthound.yaml]
    B --> C[checkpoint validate]
    C --> D{Valid?}
    D -->|Yes| E[checkpoint run]
    D -->|No| F[Fix Config]
    F --> C
    E --> G[Results]
    G --> H[Notifications]
    G --> I[Storage]
```

### 1. 설정 초기화

```bash
truthound checkpoint init -o truthound.yaml
```

### 2. 설정 검증

```bash
truthound checkpoint validate truthound.yaml --strict
```

### 3. 체크포인트 실행

```bash
truthound checkpoint run my_checkpoint --config truthound.yaml --strict
```

## 설정 파일

체크포인트 구성은 YAML 또는 JSON일 수 있습니다.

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
    run_on_weekdays: [0, 1, 2, 3, 4]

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

## 환경 변수

민감한 데이터에 환경 변수를 사용합니다.

```yaml
actions:
- type: slack
  webhook_url: ${SLACK_WEBHOOK_URL}
  notify_on: failure

- type: webhook
  url: ${WEBHOOK_URL}
  auth_type: bearer
  auth_credentials:
    token: ${API_TOKEN}
```

## CI/CD 연동

### GitHub 액션

```yaml
name: Data Quality Check

on:
  push:
    paths:
      - 'data/**'
  schedule:
    - cron: '0 6 * * *'

jobs:
  validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Install Truthound
        run: pip install truthound

      - name: Validate Config
        run: truthound checkpoint validate truthound.yaml --strict

      - name: Run Checkpoint
        run: |
          truthound checkpoint run daily_data_validation \
            --config truthound.yaml \
            --strict \
            --github-summary
        env:
          SLACK_WEBHOOK_URL: ${{ secrets.SLACK_WEBHOOK_URL }}
```

### GitLab CI는이

```yaml
data-quality:
  stage: test
  script:
    - pip install truthound
    - truthound checkpoint validate truthound.yaml --strict
    - truthound checkpoint run daily_data_validation --config truthound.yaml --strict
  artifacts:
    when: on_failure
    paths:
      - .truthound/results/
```

### 젠킨스

```groovy
pipeline {
    agent any
    stages {
        stage('Data Quality') {
            steps {
                sh 'pip install truthound'
                sh 'truthound checkpoint validate truthound.yaml --strict'
                sh 'truthound checkpoint run daily_data_validation --config truthound.yaml --strict'
            }
        }
    }
    post {
        failure {
            archiveArtifacts artifacts: '.truthound/results/**'
        }
    }
}
```

## 알림 제공자

| 공급자 | 설정 | 설명 |
|----------|---------------|-------------|
| 슬랙 | `webhook_url` | 슬랙 수신 웹훅 |
| 웹훅 | `url`, `headers` | 일반 HTTP 웹훅 |
| GitHub | `--github-summary` | GitHub 작업 작업 요약 |
| 이메일 | `smtp`, `to` | 이메일 알림 |
| PagerDuty | `routing_key` | PagerDuty 경고 |
| 팀 | `webhook_url` | 마이크로소프트 팀즈 |
| 불화 | `webhook_url` | 웹훅 설정 |
| 텔레그램 | `bot_token`, `chat_id` | 텔레그램 봇 |

## 저장소 백엔드

| 백엔드 | 설정 | 설명 |
|---------|---------------|-------------|
| 파일시스템 | `path` | 로컬 디렉토리 |
| S3 | `bucket`, `prefix` | AWS S3에서 |
| GCS | `bucket`, `prefix` | Google Cloud Storage |
| Azure Blob에서의 | `container`, `prefix` | Azure Blob 스토리지 |

## 다음 단계

- [run](run.md) - 유효성 체크포인트 실행
- [list](list.md) - 사용 가능한 체크포인트 목록
- [validate](validate.md) - 구성 확인
- [init](init.md) - 구성 초기화

## 관련 문서

- [CI/CD 통합 가이드](../../guides/ci-cd.md)
- [저장소 백엔드](../../guides/stores.md)
- [알림 설정](../../guides/notifications.md)
