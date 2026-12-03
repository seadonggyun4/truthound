# 알림 동작

알림 전송을 위한 조치. 슬랙, 이메일, 팀, 불화 및 전보를 지원합니다.

## SlackNotification

Slack Incoming Webhook을 통해 알림을 보냅니다.

### 구성 (SlackConfig)

| 속성 | 유형 | 기본값 | 설명 |
|----------|------|---------|-------------|
| `webhook_url` | `str` | `""` | 슬랙 인커밍 웹훅 URL |
| `channel` | `str \| None` | `None` | 채널 재정의 |
| `username` | `str` | `"Truthound"` | 봇 표시 이름 |
| `icon_emoji` | `str` | `":mag:"` | 봇 아이콘 이모티콘 |
| `include_details` | `bool` | `True` | 자세한 통계 포함 |
| `mention_on_failure` | `list[str]` | `[]` | 실패에 대해 언급할 사용자 ID |
| `custom_message` | `str \| None` | `None` | 사용자 정의 메시지 템플릿 |
| `notify_on` | `str` | `"failure"` | 실행 조건 |

### 사용 예시

```python
from truthound.checkpoint.actions import SlackNotification

# Basic usage
action = SlackNotification(
    webhook_url="https://hooks.slack.com/services/T00/B00/XXX",
    notify_on="failure",
)

# Channel and mention configuration
action = SlackNotification(
    webhook_url="https://hooks.slack.com/services/T00/B00/XXX",
    channel="#data-quality",
    mention_on_failure=["U12345678", "@here"],  # User ID or @here/@channel
    include_details=True,
    notify_on="failure_or_error",
)

# Custom message
action = SlackNotification(
    webhook_url="...",
    custom_message="Checkpoint '{checkpoint}' {status}: {total_issues} issues found",
)
```

### 메시지 형식

메시지는 Block Kit 형식으로 전송됩니다.

- 상태 이모티콘 (`:white_check_mark:`, `:x:`, `:warning:`)
- 체크포인트 이름과 상태
- 데이터 자산, ID 실행, 이슈 수, 패스 레이트
- 심각도별 문제 수
- 실행 시간

---

## EmailNotification

이메일 알림을 보냅니다. SMTP, SendGrid 및 AWS SES를 지원합니다.

### 구성 (EmailConfig)

| 속성 | 유형 | 기본값 | 설명 |
|----------|------|---------|-------------|
| `smtp_host` | `str` | `"localhost"` | SMTP 서버 호스트 |
| `smtp_port` | `int` | `587` | SMTP 서버 포트 |
| `smtp_user` | `str \| None` | `None` | SMTP 인증 사용자 |
| `smtp_password` | `str \| None` | `None` | SMTP 인증 암호 |
| `use_tls` | `bool` | `True` | TLS 사용 |
| `use_ssl` | `bool` | `False` | SSL 사용 |
| `from_address` | `str` | `""` | 발신자 주소 |
| `to_addresses` | `list[str]` | `[]` | 받는 사람 주소 |
| `cc_addresses` | `list[str]` | `[]` | CC 주소 |
| `subject_template` | `str` | `"[Truthound] {status} - {checkpoint}"` | 제목 템플릿 |
| `include_html` | `bool` | `True` | HTML 본문 포함 |
| `provider` | `str` | `"smtp"` | 사업자번호: `smtp`, `sendgrid`, `ses` |
| `api_key` | `str \| None` | `None` | API 키 (SendGrid, 등등에 대 한) |
| `notify_on` | `str` | `"failure"` | 실행 조건 |

### SMTP 사용량

```python
from truthound.checkpoint.actions import EmailNotification

action = EmailNotification(
    smtp_host="smtp.gmail.com",
    smtp_port=587,
    smtp_user="alerts@example.com",
    smtp_password="${SMTP_PASSWORD}",  # Environment variable reference
    use_tls=True,
    from_address="alerts@example.com",
    to_addresses=["team@example.com", "lead@example.com"],
    cc_addresses=["manager@example.com"],
    notify_on="failure",
)
```

### SendGrid 사용

```python
action = EmailNotification(
    provider="sendgrid",
    api_key="${SENDGRID_API_KEY}",
    from_address="alerts@example.com",
    to_addresses=["team@example.com"],
    notify_on="failure",
)
```

요구사항: 없음 (표준 라이브러리 사용)

### AWS SES 사용

```python
action = EmailNotification(
    provider="ses",
    from_address="alerts@example.com",  # Email verified in SES
    to_addresses=["team@example.com"],
    notify_on="failure",
)

# AWS credentials via environment variables or IAM role
```

요구 사항: `pip install boto3`

---

## TeamsNotification

Microsoft Teams Incoming Webhook을 통해 적응형 카드 형식 알림을 보냅니다.

### 설정

| 속성 | 유형 | 기본값 | 설명 |
|----------|------|---------|-------------|
| `webhook_url` | `str` | `""` | 팀 웹훅 URL |
| `channel` | `str \| None` | `None` | 채널 이름 (표시용) |
| `include_details` | `bool` | `True` | 자세한 정보 포함 |
| `theme` | `MessageTheme` | `AUTO` | 메시지 테마 |
| `card_builder` | `AdaptiveCardBuilder \| None` | `None` | 사용자 정의 카드 빌더 |
| `notify_on` | `str` | `"failure"` | 실행 조건 |

### 사용 예시

```python
from truthound.checkpoint.actions import TeamsNotification

# Basic usage
action = TeamsNotification(
    webhook_url="https://outlook.office.com/webhook/...",
    notify_on="failure",
)

# Theme and detail configuration
from truthound.checkpoint.actions.teams_notify import MessageTheme

action = TeamsNotification(
    webhook_url="...",
    channel="Data Quality",
    include_details=True,
    theme=MessageTheme.CRITICAL,
    notify_on="failure_or_error",
)
```

### 적응형 카드 사용자 지정

```python
from truthound.checkpoint.actions.teams_notify import AdaptiveCardBuilder

builder = AdaptiveCardBuilder()
builder.add_header("Data Quality Alert")
builder.add_fact("Dataset", "users.csv")
builder.add_fact("Issues", "150")
builder.add_action_button("View Report", "https://...")

action = TeamsNotification(
    webhook_url="...",
    card_builder=builder,
)
```

---

## DiscordNotification

Discord Webhook을 통해 Embed 형식 알림을 보냅니다.

### 설정

| 속성 | 유형 | 기본값 | 설명 |
|----------|------|---------|-------------|
| `webhook_url` | `str` | `""` | Discord 웹훅 URL을 |
| `username` | `str` | `"Truthound Bot"` | 봇 표시 이름 |
| `avatar_url` | `str \| None` | `None` | 봇 아바타 URL |
| `embed_color` | `int` | 자동 | 포함 색상 (육각 정수) |
| `embed_title` | `str \| None` | `None` | 제목 포함 |
| `embed_description` | `str \| None` | `None` | 설명 포함 |
| `embed_fields` | `list[dict]` | `[]` | 사용자 정의 필드 |
| `include_mentions` | `list[str]` | `[]` | 언급 목록 (`@here`, 역할 ID 등) |
| `notify_on` | `str` | `"failure"` | 실행 조건 |

### 사용 예시

```python
from truthound.checkpoint.actions import DiscordNotification

# Basic usage
action = DiscordNotification(
    webhook_url="https://discord.com/api/webhooks/...",
    notify_on="failure",
)

# Custom configuration
action = DiscordNotification(
    webhook_url="...",
    username="Data Quality Bot",
    avatar_url="https://example.com/logo.png",
    embed_color=0xFF0000,  # Red
    include_mentions=["@here"],
    notify_on="failure_or_error",
)

# Custom Embed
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

---

## TelegramNotification

Telegram Bot API를 통해 알림을 보냅니다.

### 설정

| 속성 | 유형 | 기본값 | 설명 |
|----------|------|---------|-------------|
| `bot_token` | `str` | `""` | 텔레그램 봇 토큰 |
| `chat_id` | `str` | `""` | 채널/그룹 ID |
| `parse_mode` | `str` | `"Markdown"` | 모드 처리: `Markdown`, `HTML` |
| `message_template` | `str \| None` | `None` | 사용자 정의 메시지 템플릿 |
| `disable_notification` | `bool` | `False` | 자동 알림 |
| `notify_on` | `str` | `"failure"` | 실행 조건 |

### 사용 예시

```python
from truthound.checkpoint.actions import TelegramNotification

# Basic usage
action = TelegramNotification(
    bot_token="${TELEGRAM_BOT_TOKEN}",
    chat_id="-1001234567890",  # Channel/Group ID
    notify_on="failure",
)

# Custom message
action = TelegramNotification(
    bot_token="...",
    chat_id="...",
    parse_mode="Markdown",
    message_template="""
*Data Quality Alert*

Dataset: `{checkpoint_name}`
Status: {status}
Issues: {issue_count}

View Report: `{report_url}`
""",
)
```

### 사진 첨부

```python
from truthound.checkpoint.actions.telegram_notify import TelegramNotificationWithPhoto

action = TelegramNotificationWithPhoto(
    bot_token="...",
    chat_id="...",
    photo_url="https://example.com/chart.png",
    caption="Data quality trend chart",
)
```

---

## YAML 설정 예제

```yaml
actions:
  # Slack notification
  - type: slack
    webhook_url: ${SLACK_WEBHOOK_URL}
    channel: "#data-quality"
    mention_on_failure:
      - "U12345678"
    notify_on: failure

  # Email notification
  - type: email
    smtp_host: smtp.gmail.com
    smtp_port: 587
    smtp_user: ${SMTP_USER}
    smtp_password: ${SMTP_PASSWORD}
    use_tls: true
    from_address: alerts@example.com
    to_addresses:
      - team@example.com
      - lead@example.com
    notify_on: failure

  # Teams notification
  - type: teams
    webhook_url: ${TEAMS_WEBHOOK_URL}
    include_details: true
    notify_on: failure_or_error

  # Discord notification
  - type: discord
    webhook_url: ${DISCORD_WEBHOOK_URL}
    include_mentions:
      - "@here"
    notify_on: failure

  # Telegram notification
  - type: telegram
    bot_token: ${TELEGRAM_BOT_TOKEN}
    chat_id: "-1001234567890"
    notify_on: failure
```
