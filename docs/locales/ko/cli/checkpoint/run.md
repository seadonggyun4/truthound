# truthound checkpoint run

유효성 체크포인트 실행. 이 명령은 구성 파일에서 명명된 체크포인트을 실행합니다.

## 명령 구문

```bash
truthound checkpoint run <name> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `name` | 예 | 실행할 체크포인트 이름 |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--config` | `-c` | None | 체크포인트 설정 파일 (YAML/JSON) |
| `--data` | `-d` | None | 데이터 원본 경로 재정의 |
| `--validators` | `-v` | None | 검증기 재정의 (comma-separated) |
| `--output` | `-o` | None | 출력 파일 경로 (JSON) |
| `--format` | `-f` | `console` | 출력 형식(console, json) |
| `--strict` | | `false` | 문제가 발견되면 코드 1로 종료 |
| `--store` | | None | 결과 저장소 디렉터리 |
| `--slack` | | None | 슬랙 웹훅 URL |
| `--webhook` | | None | 일반 웹훅 URL |
| `--github-summary` | | `false` | GitHub 작업 작업 요약 작성 |

## 설명

`checkpoint run` 명령은 지정된 체크포인트를 실행합니다:

1. **로드** 체크포인트 구성
2. **검사** 데이터 자산
3. **실행** 구성된 모든 검증기
4. **보내기** 알림 (구성된 경우)
5. **저장소** 결과 (구성된 경우)

## 예제

### 기본 실행

```bash
truthound checkpoint run daily_data_validation --config truthound.yaml
```

출력:
```
Checkpoint: daily_data_validation
=================================
Running validators on data/production.csv...

Validators:
  ✓ null
  ✓ duplicate
  ✗ range (age): 5 values outside [0, 150]
  ✓ regex (email)

Summary:
  Total Validators: 4
  Passed: 3
  Failed: 1
  Status: FAILED
```

### 엄격한 모드 (CI/CD)

문제가 발견되면 코드 1을 종료하십시오.

```bash
truthound checkpoint run daily_data_validation -c truthound.yaml --strict
```

### 데이터 원본 재정의

다른 데이터로 체크포인트 실행:

```bash
truthound checkpoint run daily_data_validation -c truthound.yaml --data /path/to/new/data.csv
```

### 검증기 재정의

특정 검증기만 실행:

```bash
truthound checkpoint run daily_data_validation -c truthound.yaml --validators null,duplicate,range
```

### JSON 출력

```bash
truthound checkpoint run daily_data_validation -c truthound.yaml --format json -o results.json
```

출력 파일(`results.json`):
```json
{
  "checkpoint": "daily_data_validation",
  "timestamp": "2024-01-15T10:30:00Z",
  "status": "failed",
  "data_source": "data/production.csv",
  "rows": 10000,
  "results": [
    {
      "validator": "null",
      "passed": true
    },
    {
      "validator": "duplicate",
      "passed": true
    },
    {
      "validator": "range",
      "passed": false,
      "issues": [
        {
          "severity": "high",
          "message": "5 values outside range [0, 150]"
        }
      ]
    },
    {
      "validator": "regex",
      "passed": true
    }
  ],
  "summary": {
    "total_validators": 4,
    "passed": 3,
    "failed": 1
  }
}
```

### 결과 저장

결과를 디렉토리에 저장:

```bash
truthound checkpoint run daily_data_validation -c truthound.yaml --store .truthound/results
```

결과는 다음과 같이 저장됩니다:
```
.truthound/results/
└── daily_data_validation/
    └── 2024-01-15T10-30-00/
        ├── report.json
        └── summary.txt
```

### 슬랙 알림

Slack 으로 결과 보내기:

```bash
truthound checkpoint run daily_data_validation -c truthound.yaml --slack $SLACK_WEBHOOK_URL
```

또는 YAML에서 구성:
```yaml
checkpoints:
- name: daily_data_validation
  data_source: data/production.csv
  validators:
  - 'null'
  - duplicate
  actions:
  - type: slack
    webhook_url: ${SLACK_WEBHOOK_URL}
    notify_on: failure
    channel: '#data-quality'
```

### 웹훅 알림

웹훅으로 결과 보내기:

```bash
truthound checkpoint run daily_data_validation -c truthound.yaml --webhook https://api.example.com/webhook
```

### GitHub 작업 요약

GitHub 액션에 요약 쓰기 :

```bash
truthound checkpoint run daily_data_validation -c truthound.yaml --github-summary
```

이것은 GitHub 작업 작업에서 볼 수 있는 요약을 만듭니다:

```markdown
## Data Quality Report: daily_data_validation

| Validator | Status |
|-----------|--------|
| null | Passed |
| duplicate | Passed |
| range | Failed |
| regex | Passed |

### Issues Found

- **range**: 5 values outside range [0, 150]
```

## 설정 파일

### 최소 설정

```yaml
checkpoints:
- name: my_checkpoint
  data_source: data.csv
  validators:
  - 'null'
```

### 전체 설정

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

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 (`--strict`없이 발견 된 문제 또는 문제 없음) |
| 1 | 오류(`--strict` 플래그, 구성 오류 또는 기타 오류가 있는 문제) |

## 환경 변수

| 변수 | 설명 |
|----------|-------------|
| `TRUTHOUND_CONFIG` | 기본 설정 파일 경로 |
| `SLACK_WEBHOOK_URL` | 슬랙 웹훅 URL |
| `WEBHOOK_URL` | 일반 웹훅 URL |
| `API_TOKEN` | API 인증 토큰 |

## 사용 사례

### 1. CI/CD 파이프라인

```yaml
# GitHub Actions
- name: Run Data Quality Check
  run: |
    truthound checkpoint run daily_data_validation \
      --config truthound.yaml \
      --strict \
      --github-summary
  env:
    SLACK_WEBHOOK_URL: ${{ secrets.SLACK_WEBHOOK_URL }}
```

### 2. 예약된 검증

```bash
# Cron job
0 6 * * * truthound checkpoint run daily_data_validation -c /app/truthound.yaml --store /var/log/truthound
```

### 3. 사전 배포 확인

```bash
# Before deployment
truthound checkpoint run daily_data_validation -c truthound.yaml --strict || exit 1
```

### 4. 여러 체크포인트

```bash
# Run multiple checkpoints
for checkpoint in daily_data_validation hourly_metrics_check; do
  truthound checkpoint run $checkpoint -c truthound.yaml --strict
done
```

## 관련 명령

- [`checkpoint list`](list.md) - 사용 가능한 체크포인트 목록
- [`checkpoint validate`](validate.md) - 구성 확인
- [`checkpoint init`](init.md) - 구성 초기화
- [`check`](../core/check.md) - 단일 파일 유효성 검사

## 관련 문서

- [CI/CD 통합 가이드](../../guides/ci-cd.md)
- [알림 설정](../../guides/notifications.md)
- [저장소 백엔드](../../guides/stores.md)
