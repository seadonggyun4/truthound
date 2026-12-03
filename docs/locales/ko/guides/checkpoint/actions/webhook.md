# 웹훅 동작

HTTP 웹훅을 통한 외부 시스템과의 통합을 위한 동작.

## WebhookAction

HTTP 엔드포인트에 요청을 보낼 수 있는 범용 웹훅 동작입니다.

### 구성 (WebhookConfig)

| 속성 | 유형 | 기본값 | 설명 |
|----------|------|---------|-------------|
| `url` | `str` | `""` | 웹훅 URL (필수) |
| `method` | `str` | `"POST"` | HTTP 방식: `GET`, `POST`, `PUT`, `PATCH`, `DELETE` |
| `headers` | `dict[str, str]` | `{}` | 추가 HTTP 헤더 |
| `auth_type` | `str` | `"none"` | 인증 유형: `none`, `basic`, `bearer`, `api_key` |
| `auth_credentials` | `dict[str, str]` | `{}` | 인증 자격 증명 |
| `payload_template` | `dict \| None` | `None` | 사용자 정의 페이로드 템플릿 |
| `include_full_result` | `bool` | `True` | 페이로드에 전체 결과 포함 |
| `ssl_verify` | `bool` | `True` | SSL 인증서 확인 |
| `success_codes` | `list[int]` | `[200, 201, 202, 204]` | HTTP 상태 코드 성공 |
| `notify_on` | `str` | `"always"` | 실행 조건 |

### 기본 사용법

```python
from truthound.checkpoint.actions import WebhookAction

# Basic POST request
action = WebhookAction(
    url="https://api.example.com/data-quality/events",
    notify_on="failure",
)

# PUT request
action = WebhookAction(
    url="https://api.example.com/status",
    method="PUT",
    notify_on="always",
)
```

### 인증 설정

#### 토큰 보유자 인증

```python
action = WebhookAction(
    url="https://api.example.com/webhook",
    auth_type="bearer",
    auth_credentials={
        "token": "${API_TOKEN}",  # Environment variable reference
    },
)
```

#### 기본 인증

```python
action = WebhookAction(
    url="https://api.example.com/webhook",
    auth_type="basic",
    auth_credentials={
        "username": "user",
        "password": "${API_PASSWORD}",
    },
)
```

#### API 키 인증

```python
action = WebhookAction(
    url="https://api.example.com/webhook",
    auth_type="api_key",
    auth_credentials={
        "header": "X-API-Key",  # Header name (default: "X-API-Key")
        "key": "${API_KEY}",
    },
)
```

### 사용자 정의 헤더

```python
action = WebhookAction(
    url="https://api.example.com/webhook",
    headers={
        "X-Custom-Header": "custom-value",
        "X-Request-ID": "${REQUEST_ID}",
        "Accept": "application/json",
    },
)
```

### 사용자 정의 페이로드

`payload_template`을 사용하여 페이로드를 사용자 정의하십시오. 자리 표시자가 지원됩니다.

```python
action = WebhookAction(
    url="https://api.example.com/webhook",
    payload_template={
        "event_type": "data_quality_check",
        "checkpoint": "${checkpoint}",
        "status": "${status}",
        "run_id": "${run_id}",
        "timestamp": "${run_time}",
        "metrics": {
            "total_issues": "${total_issues}",
            "critical": "${critical_issues}",
            "high": "${high_issues}",
            "pass_rate": "${pass_rate}",
        },
        "custom_field": "custom_value",
    },
)
```

#### 지원된 자리 표시자

| 위치 지정자 | 설명 |
|-------------|-------------|
| `${checkpoint}` | 체크포인트 이름 |
| `${run_id}` | 실행 ID |
| `${status}` | 결과 상태 |
| `${run_time}` | 실행 시간 (ISO 8601) |
| `${data_asset}` | 데이터 자산 이름 |
| `${total_issues}` | 총 발행량 |
| `${critical_issues}` | 중요 이슈 수 |
| `${high_issues}` | 높은 이슈 카운트 |
| `${medium_issues}` | 중간 문제 수 |
| `${low_issues}` | 낮은 이슈 수 |
| `${pass_rate}` | 패스 레이트 |

### 기본 페이로드

`payload_template`이 지정되지 않은 경우 기본 페이로드:

```json
{
  "event": "validation_completed",
  "checkpoint": "daily_data_validation",
  "run_id": "20240115_120000",
  "status": "failure",
  "run_time": "2024-01-15T12:00:00",
  "data_asset": "users.csv",
  "summary": {
    "total_issues": 150,
    "critical_issues": 5,
    "high_issues": 25,
    "medium_issues": 70,
    "low_issues": 50,
    "pass_rate": 0.85
  },
  "full_result": { ... }  // When include_full_result=True
}
```

### SSL 확인 사용 안 함

내부 네트워크에서 자체 서명된 인증서의 경우:

```python
action = WebhookAction(
    url="https://internal.example.com/webhook",
    ssl_verify=False,  # Warning: Not recommended for security reasons
)
```

### 사용자 정의 성공 코드

```python
action = WebhookAction(
    url="https://api.example.com/webhook",
    success_codes=[200, 201, 202, 204, 302],  # Treat 302 redirect as success
)
```

### 재시도 설정

```python
action = WebhookAction(
    url="https://api.example.com/webhook",
    timeout_seconds=30,    # Request timeout
    retry_count=3,         # Maximum 3 retries on failure
    retry_delay_seconds=2, # 2-second interval between retries
)
```

---

## GitHubAction

GitHub 작업과의 통합을 위한 동작입니다. 작업 요약, 주석 및 출력을 구성합니다.

### 설정

| 속성 | 유형 | 기본값 | 설명 |
|----------|------|---------|-------------|
| `token` | `str` | `""` | GitHub Token (제공되지 않을 경우 환경변수를 사용) |
| `repo` | `str` | `""` | 저장소 (소유자/레포) |
| `check_name` | `str` | `"Truthound"` | 실행 이름 확인 |
| `step_summary` | `bool` | `True` | 작업 요약 작성 |
| `set_output` | `bool` | `True` | 워크플로 출력 설정 |
| `annotations` | `bool` | `True` | 출력 오류/경고 주석 |
| `notify_on` | `str` | `"always"` | 실행 조건 |

### 사용 예

```python
from truthound.checkpoint.actions import GitHubAction

action = GitHubAction(
    token="${GITHUB_TOKEN}",
    repo="owner/repo",
    step_summary=True,
    set_output=True,
    annotations=True,
)
```

### GitHub 작업 워크플로 사용

```yaml
- name: Run Data Quality Check
  run: truthound checkpoint run my_check --config config.yaml
  env:
    GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}

- name: Use Outputs
  run: |
    echo "Status: ${{ steps.dq-check.outputs.status }}"
    echo "Issues: ${{ steps.dq-check.outputs.total_issues }}"
```

---

## YAML 설정 예제

```yaml
actions:
  # Basic webhook
  - type: webhook
    url: https://api.example.com/data-quality/events
    method: POST
    notify_on: failure

  # Authentication configuration
  - type: webhook
    url: https://api.example.com/webhook
    method: POST
    auth_type: bearer
    auth_credentials:
      token: ${API_TOKEN}
    headers:
      X-Custom-Header: custom-value
    notify_on: always

  # Custom payload
  - type: webhook
    url: https://api.example.com/webhook
    payload_template:
      event: data_quality
      checkpoint: "${checkpoint}"
      status: "${status}"
      issues: "${total_issues}"
    include_full_result: false
    notify_on: failure_or_error

  # GitHub Actions integration
  - type: github
    step_summary: true
    set_output: true
    annotations: true
    notify_on: always
```
