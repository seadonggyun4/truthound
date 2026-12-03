# 사건 행동

사고 관리 시스템과의 통합을위한 조치. PagerDuty 및 OpsGenie 지원.

## PagerDutyAction

PagerDuty Events API v2를 통해 인시던트를 생성하고 관리합니다.

### 구성 (PagerDutyConfig)

| 속성 | 유형 | 기본값 | 설명 |
|----------|------|---------|-------------|
| `routing_key` | `str` | `""` | 이벤트 API v2 라우팅 키 (통합 키) |
| `severity` | `str` | `"error"` | 기본 심각도: `critical`, `error`, `warning`, `info` |
| `auto_severity` | `bool` | `True` | 유효성 검사 결과에 기반한 자동 심각도 매핑 |
| `component` | `str` | `"data-quality"` | 구성 요소 이름 |
| `group` | `str` | `"truthound"` | 논리 그룹 |
| `class_type` | `str` | `"validation"` | 사고 클래스/유형 |
| `custom_details` | `dict` | `{}` | 추가 사용자 정의 세부 정보 |
| `dedup_key_template` | `str` | `"{checkpoint}_{data_asset}"` | 중복 제거 키 템플릿 |
| `resolve_on_success` | `bool` | `True` | 성공시 자동으로 해결 |
| `api_endpoint` | `str` | `"https://events.pagerduty.com/v2/enqueue"` | API 엔드포인트 |
| `notify_on` | `str` | `"failure_or_error"` | 실행 조건 |

### 사용 예시

```python
from truthound.checkpoint.actions import PagerDutyAction

# Basic usage
action = PagerDutyAction(
    routing_key="${PAGERDUTY_ROUTING_KEY}",
    auto_severity=True,
    resolve_on_success=True,
)

# Detailed configuration
action = PagerDutyAction(
    routing_key="${PAGERDUTY_ROUTING_KEY}",
    severity="critical",  # Used when auto_severity=False
    auto_severity=False,
    component="production-etl",
    group="data-platform",
    class_type="data-quality-validation",
    custom_details={
        "team": "data-engineering",
        "runbook": "https://wiki.example.com/dq-runbook",
    },
    resolve_on_success=True,
    notify_on="failure_or_error",
)

# Custom deduplication key
action = PagerDutyAction(
    routing_key="...",
    dedup_key_template="{checkpoint}_{data_asset}_{run_id}",  # Separate incident per execution
)
```

### auto_severity 매핑

`auto_severity=True`, PagerDuty 심각도 매핑은 유효성 검사 결과에 따라:

| 조건 | PagerDuty 심각도 |
|-----------|---------------------|
| `critical_issues > 0` | `critical` |
| `high_issues > 0` | `error` |
| `medium_issues > 0` | `warning` |
| 그렇지 않으면 | `info` |

### 사고 수명

1. **트리거**: 유효성 검사 실패 시 인시던트 생성
2. **데덥**: 동일한 `dedup_key`로 중복된 사고를 방지
3. **해결**: `resolve_on_success=True` 및 유효성 검사가 성공하면 자동으로 해결

```python
# Example flow
# 1. First run - failure → Create incident
# 2. Second run - failure → Update existing incident (same dedup_key)
# 3. Third run - success → Resolve incident
```

### 페이로드 예제

```json
{
  "routing_key": "xxx",
  "event_action": "trigger",
  "dedup_key": "daily_data_validation_users.csv",
  "payload": {
    "summary": "Data quality failure for 'daily_data_validation' on users.csv - 150 issues found (5 critical)",
    "severity": "critical",
    "source": "users.csv",
    "component": "data-quality",
    "group": "truthound",
    "class": "validation",
    "timestamp": "2024-01-15T12:00:00",
    "custom_details": {
      "checkpoint": "daily_data_validation",
      "run_id": "20240115_120000",
      "status": "failure",
      "data_asset": "users.csv",
      "statistics": {
        "total_issues": 150,
        "critical": 5,
        "high": 25,
        "medium": 70,
        "low": 50,
        "pass_rate": "85.0%"
      }
    }
  }
}
```

---

## OpsGenieAction

OpsGenie Alert API를 통해 경고를 만들고 관리합니다.

### 구성 (OpsGenieConfig)

| 속성 | 유형 | 기본값 | 설명 |
|----------|------|---------|-------------|
| `api_key` | `str` | `""` | OpsGenie API 키 |
| `region` | `str` | `"us"` | 지역: `us`, `eu` |
| `priority` | `AlertPriority` | `P3` | 기본 우선 순위 : `P1`-`P5` |
| `auto_priority` | `bool` | `True` | 유효성 검사 결과에 기반한 자동 우선 순위 매핑 |
| `responders` | `list[Responder]` | `[]` | 응답 목록 |
| `visible_to` | `list[Responder]` | `[]` | 알림 표시 대상 |
| `tags` | `list[str]` | `[]` | 태그 목록 |
| `actions` | `list[str]` | `[]` | 동작 버튼 목록 |
| `alias_template` | `str` | `"{checkpoint}_{data_asset}"` | Alert alias template (해제용) |
| `auto_close_on_success` | `bool` | `True` | 성공 시 자동으로 닫기 |
| `notify_on` | `str` | `"failure"` | 실행 조건 |

### 사용 예시

```python
from truthound.checkpoint.actions import OpsGenieAction
from truthound.checkpoint.actions.opsgenie import (
    AlertPriority,
    Responder,
    ResponderType,
)

# Basic usage
action = OpsGenieAction(
    api_key="${OPSGENIE_API_KEY}",
    auto_priority=True,
)

# Responder configuration
action = OpsGenieAction(
    api_key="${OPSGENIE_API_KEY}",
    responders=[
        Responder(type=ResponderType.TEAM, name="data-platform"),
        Responder(type=ResponderType.USER, username="oncall@example.com"),
        Responder(type=ResponderType.ESCALATION, name="data-quality-escalation"),
    ],
    visible_to=[
        Responder(type=ResponderType.TEAM, name="engineering"),
    ],
    priority=AlertPriority.P1,
    auto_priority=False,
    tags=["data-quality", "production", "automated"],
    auto_close_on_success=True,
)

# EU region
action = OpsGenieAction(
    api_key="${OPSGENIE_API_KEY}",
    region="eu",  # Uses api.eu.opsgenie.com
)
```

### auto_priority 매핑

`auto_priority=True`, OpsGenie 우선 순위 매핑 유효성 검사 결과에 따라:

| 조건 | OpsGenie 우선 순위 |
|-----------|-------------------|
| `critical_issues > 0` | `P1` (비판) |
| `high_issues > 0` | `P2` (높은) |
| `medium_issues > 0` | `P3` (적당히) |
| `low_issues > 0` | `P4` (낮음) |
| 그렇지 않으면 | `P5` (정보) |

### 응답자 유형

```python
class ResponderType(str, Enum):
    TEAM = "team"              # Team
    USER = "user"              # User (username)
    ESCALATION = "escalation"  # Escalation policy
    SCHEDULE = "schedule"      # Schedule
```

### 팩토리 함수

```python
from truthound.checkpoint.actions.opsgenie import (
    create_opsgenie_action,
    create_critical_alert,
    create_team_alert,
)

# Create critical alert
action = create_critical_alert(
    api_key="${OPSGENIE_API_KEY}",
    team="data-platform",
    escalation_policy="data-quality-escalation",
)

# Create team alert
action = create_team_alert(
    api_key="${OPSGENIE_API_KEY}",
    team="data-platform",
)
```

---

## YAML 설정 예제

```yaml
actions:
  # PagerDuty
  - type: pagerduty
    routing_key: ${PAGERDUTY_ROUTING_KEY}
    auto_severity: true
    resolve_on_success: true
    component: production-etl
    group: data-platform
    notify_on: failure_or_error

  # OpsGenie
  - type: opsgenie
    api_key: ${OPSGENIE_API_KEY}
    region: us
    auto_priority: true
    responders:
      - type: team
        name: data-platform
      - type: user
        username: oncall@example.com
    tags:
      - data-quality
      - production
    auto_close_on_success: true
    notify_on: failure
```

## 비교: PagerDuty 대 OpsGenie

| 기능 | PagerDuty | OpsGenie |
|---------|-----------|----------|
| **사건** | 이벤트 API v2 | 알림 API |
| **중복 제거** | `dedup_key` | `alias` |
| **자동 해상도** | `event_action: resolve` | 알림 API 닫기 |
| **중요도** | 심각도 (4 레벨) | 우선 순위 (P1-P5) |
| **응답자** | 에스컬레이션 정책 | 팀, 사용자, 일정, 정책 |
| **지역** | 단일 | 미국, EU |
