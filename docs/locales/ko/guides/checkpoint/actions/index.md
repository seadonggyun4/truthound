# 동작 개요

작업은 체크포인트 유효성 검사가 완료된 후에 실행됩니다. 결과 저장소, 알림 전달 및 외부 시스템 통합을 포함한 다양한 목적을 수행합니다.

## 액션 시스템 아키텍처

```
CheckpointResult
       │
       ▼
┌──────────────────────┐
│    Action Executor   │
│  (notify_on condition)│
└──────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────┐
│                   Actions                         │
├──────────┬──────────┬──────────┬────────────────┤
│ Storage  │Notify    │ Incident │ Integration    │
│          │          │          │                │
│ - Store  │ - Slack  │ - Pager  │ - Webhook      │
│ - Docs   │ - Email  │ - Ops    │ - GitHub       │
│          │ - Teams  │   Genie  │ - Custom       │
│          │ - Discord│          │                │
│          │ - Telegram          │                │
└──────────┴──────────┴──────────┴────────────────┘
```

## 작업 유형 비교

| 작업 | 목적 | 키 설정 | 기본값 notify_on |
|--------|---------|--------------|-------------------|
| **StoreValidationResult** | 결과 저장 | `store_path`, `partition_by`, `format` | `always` |
| **UpdateDataDocs** | HTML 보고서 생성 | `site_path`, `format`, `include_history` | `always` |
| **SlackNotification** | 슬랙 알림 | `webhook_url`, `channel`, `mention_on_failure` | `failure` |
| **EmailNotification** | 이메일 전송 | `smtp_host`, `to_addresses`, `provider` | `failure` |
| **TeamsNotification** | MS 팀 알림 | `webhook_url`, `card_builder` | `failure` |
| **DiscordNotification** | 알림 표시 | `webhook_url`, `embed_format` | `failure` |
| **TelegramNotification** | 텔레그램 알림 | `bot_token`, `chat_id` | `failure` |
| **PagerDutyAction** | 사건의 생성 | `routing_key`, `auto_severity` | `failure_or_error` |
| **OpsGenieAction** | OpsGenie 경고 | `api_key`, `responders`, `priority` | `failure` |
| **WebhookAction** | HTTP 웹훅 | `url`, `method`, `auth_type` | `always` |
| **GitHubAction** | GitHub 통합 | `token`, `repo`, `check_name` | `always` |
| **CustomAction** | 사용자 정의 | `callback`, `shell_command` | `always` |

## 기본 액션 클래스

모든 행동은 `BaseAction[ConfigT]`에서 상속됩니다.

```python
# src/truthound/checkpoint/actions/base.py

class NotifyCondition(str, Enum):
    """Action execution condition."""
    ALWAYS = "always"              # Always execute
    SUCCESS = "success"            # On success
    FAILURE = "failure"            # On failure
    ERROR = "error"                # On error
    WARNING = "warning"            # On warning
    FAILURE_OR_ERROR = "failure_or_error"  # On failure or error
    NOT_SUCCESS = "not_success"    # All cases except success


class ActionStatus(str, Enum):
    """Action execution result status."""
    SUCCESS = "success"     # Success
    FAILURE = "failure"     # Failure
    SKIPPED = "skipped"     # Skipped (condition not met)
    ERROR = "error"         # Error


@dataclass
class ActionConfig:
    """Base action configuration."""
    name: str | None = None            # Action name (auto-generated if omitted)
    enabled: bool = True               # Enable flag
    notify_on: NotifyCondition = NotifyCondition.ALWAYS
    timeout_seconds: int = 30          # Timeout in seconds
    retry_count: int = 0               # Retry count
    retry_delay_seconds: float = 1.0   # Retry interval
    fail_checkpoint_on_error: bool = False  # Fail checkpoint on action error
    metadata: dict[str, Any] = field(default_factory=dict)  # Additional metadata


@dataclass
class ActionResult:
    """Action execution result."""
    action_name: str                   # Action name
    action_type: str                   # Action type
    status: ActionStatus               # Result status
    message: str = ""                  # Result message
    error: str | None = None           # Error message
    details: dict[str, Any] = field(default_factory=dict)  # Detailed information
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_ms: float = 0.0
```

## notify_on 조건

| 조건 | 실행 시나리오 |
|-----------|-------------------|
| `always` | 모든 실행 |
| `success` | CheckpointStatus.성공 |
| `failure` | CheckpointStatus.실패 |
| `error` | CheckpointStatus.오류 |
| `warning` | CheckpointStatus.경고 |
| `failure_or_error` | 실패 또는 오류 |
| `not_success` | 성공사례를 제외한 모든 사례 |

```python
# Example: Condition-based action configuration
actions = [
    # Always store results
    StoreValidationResult(
        store_path="./results",
        notify_on="always",
    ),
    # Update docs only on success
    UpdateDataDocs(
        site_path="./docs",
        notify_on="success",
    ),
    # Slack notification on failure
    SlackNotification(
        webhook_url="...",
        notify_on="failure",
    ),
    # PagerDuty call on failure or error
    PagerDutyAction(
        routing_key="...",
        notify_on="failure_or_error",
    ),
]
```

## 사용자 지정 동작 기록

`BaseAction`에서 상속하여 사용자 지정 작업을 만듭니다.

```python
from dataclasses import dataclass
from truthound.checkpoint.actions.base import (
    BaseAction, ActionConfig, ActionResult, ActionStatus
)

@dataclass
class MyActionConfig(ActionConfig):
    """Custom action configuration."""
    my_setting: str = ""
    another_setting: int = 0


class MyCustomAction(BaseAction[MyActionConfig]):
    """Custom action."""

    action_type = "my_custom"

    @classmethod
    def _default_config(cls) -> MyActionConfig:
        return MyActionConfig()

    def _execute(self, checkpoint_result) -> ActionResult:
        """Action execution logic."""
        config = self._config

        # Implement custom logic here
        try:
            # ... perform work ...
            return ActionResult(
                action_name=self.name,
                action_type=self.action_type,
                status=ActionStatus.SUCCESS,
                message="Action completed",
                details={"my_setting": config.my_setting},
            )
        except Exception as e:
            return ActionResult(
                action_name=self.name,
                action_type=self.action_type,
                status=ActionStatus.ERROR,
                message="Action failed",
                error=str(e),
            )

    def validate_config(self) -> list[str]:
        """Configuration validation."""
        errors = []
        if not self._config.my_setting:
            errors.append("my_setting is required")
        return errors
```

## 하위 문서

- [저장소 작업](./storage.md) - 결과 저장 (StoreValidationResult, UpdateDataDocs)
- [알림 동작](./notifications.md) - 알림 (슬랙, 이메일, 팀, 불화, 전보)
- [사건 행동](./incident.md) - 사고 관리 (PagerDuty, OpsGenie)
- [웹훅 동작](./webhook.md) - HTTP 웹훅
- [사용자 지정 동작](./custom.md) - 사용자 정의 작업
