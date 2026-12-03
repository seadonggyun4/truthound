# 설정 소스

Truthound은 우선순위 기반 병합과 결합할 수 있는 여러 구성 소스를 지원합니다.

## 개요

| 원본 클래스 | 설명 | 기본 우선 순위 |
|--------------|-------------|------------------|
| `FileConfigSource` | YAML, JSON, TOML 파일들, 그리고 다른 파일들 | 10-30 |
| `EnvConfigSource` | 환경 변수 | 100 |
| `VaultConfigSource` | HashiCorp Vault KV v2 | 200 |
| `AwsSecretsSource` | AWS Secrets Manager | 200 |

## FileConfigSource

YAML, JSON 또는 TOML 파일에서 구성을 로드합니다.

### 기본 사용법

```python
from truthound.infrastructure.config import ConfigManager, FileConfigSource

manager = ConfigManager()

# Add file source
manager.add_source(FileConfigSource(
    path="config/base.yaml",
    required=True,
    priority=10,
    watch=True,  # Enable file watching for hot reload
))

config = manager.load()
```

### 생성자 파라미터

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `path` | `str \| Path` | required | 설정 파일 경로 |
| `required` | `bool` | `False` | 파일을 찾을 수 없을 때 오류 발생 |
| `priority` | `int` | `50` | 원본 우선 순위 (높은 값보다 낮음) |
| `watch` | `bool` | `False` | 핫 재장전 시 파일 감시 활성화 |

### 지원되는 형식

| 확장 기능 | 형식 | 의존성 |
|-----------|--------|------------|
| `.yaml`, `.yml` | YAML | `pyyaml` |
| `.json` | JSON | 내장 |
| `.toml` | TOML | `tomllib` (파이썬 3.11+) 또는 `tomli` |

### 파일 로드 동작

- 파일 형식이 확장자에서 자동 감지됩니다.
- 누락 된 옵션 파일은 빈 dict `{}`을 반환합니다.
- 누락 된 필수 파일 `ConfigSourceError` 인상
- 핫 재장전의 파일 수정 시간을 추적합니다

### 핫 리로드 지원

```python
source = FileConfigSource(
    path="config.yaml",
    watch=True,
)

# Later, check for changes
new_config = source.reload()  # Only reloads if file changed
```

## EnvConfigSource

자동 타입 추론을 가진 환경 변수로부터 설정을 불러옵니다.

### 기본 사용법

```python
from truthound.infrastructure.config import EnvConfigSource

manager.add_source(EnvConfigSource(
    prefix="TRUTHOUND",
    separator="_",
    priority=100,
))
```

### 생성자 파라미터

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `prefix` | `str` | `"TRUTHOUND"` | 환경 변수 접두사 |
| `separator` | `str` | `"_"` | 중첩 키 구분자 |
| `priority` | `int` | `100` | 원본 우선 순위 |

### 환경 변수 매핑

환경 변수는 중첩된 사전으로 변환됩니다.

```bash
# Environment variables
TRUTHOUND_DATABASE_HOST=localhost
TRUTHOUND_DATABASE_PORT=5432
TRUTHOUND_LOGGING_LEVEL=DEBUG
```

이음:

```python
{
    "database": {
        "host": "localhost",
        "port": 5432,
    },
    "logging": {
        "level": "DEBUG",
    },
}
```

### 자동 형식 추론

값은 자동으로 적절한 유형으로 변환됩니다.

| 값 | 변환된 형식 | 예제 |
|-------|----------------|---------|
| `true`, `yes`, `1`, `on` | `bool` (참) | `TRUTHOUND_DEBUG=true` → `True` |
| `false`, `no`, `0`, `off` | `bool` (거짓) | `TRUTHOUND_DEBUG=false` → `False` |
| `null`, `none`, `` | `None` | `TRUTHOUND_VALUE=null` → `None` |
| 정수 문자열 | `int` | `TRUTHOUND_PORT=5432` → `5432` |
| 부동소수점 수를 나타내는 문자열 | `float` | `TRUTHOUND_TIMEOUT=30.5` → `30.5` |
| JSON 배열/객체 | `list`/`dict` | `TRUTHOUND_HOSTS=["a","b"]` → `["a", "b"]` |
| 기타 | `str` | `TRUTHOUND_NAME=app` → `"app"` |

## VaultConfigSource

HashiCorp Vault KV v2 엔진에서 비밀 값을 불러옵니다.

### 기본 사용법

```python
from truthound.infrastructure.config import VaultConfigSource

manager.add_source(VaultConfigSource(
    url="https://vault.example.com",
    path="truthound/config",
    token=None,  # Uses VAULT_TOKEN env var
    mount_point="secret",
    priority=200,
))
```

### 생성자 파라미터

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `url` | `str` | required | Vault 서버 URL |
| `path` | `str` | required | 비밀 경로 |
| `token` | `str \| None` | `None` | Vault 토큰 (`VAULT_TOKEN` env var로 떨어짐) |
| `role` | `str \| None` | `None` | AppRole 인증 |
| `mount_point` | `str` | `"secret"` | KV 산 점 |
| `priority` | `int` | `200` | 원본 우선 순위 |

### Vault 경로 구조

KV v2 엔진의 경우 URL은 다음과 같이 구성됩니다.

```
{url}/v1/{mount_point}/data/{path}
```

예:
- URL: `https://vault.example.com` 다운로드
- 마운트 포인트 : `secret`
- 경로: `truthound/production`
- 전체 URL: `https://vault.example.com/v1/secret/data/truthound/production`

### Vault에 비밀 기록하기

```bash
# Write secrets to Vault
vault kv put secret/truthound/production \
    database_host=prod-db.example.com \
    database_password=secret123 \
    api_keys='{"slack":"xoxb-...","pagerduty":"..."}'
```

### 인증

이 소스는 토큰 기반 인증을 지원합니다.

```python
# Explicit token
VaultConfigSource(
    url="https://vault.example.com",
    path="truthound/config",
    token="hvs.CAESIE...",
)

# Token from environment variable
VaultConfigSource(
    url="https://vault.example.com",
    path="truthound/config",
    # token defaults to os.getenv("VAULT_TOKEN")
)
```

### 핫 리로드 지원

```python
source = VaultConfigSource(...)
source.supports_reload  # True

# Reload from Vault
new_secrets = source.reload()
```

## AwsSecretsSource

AWS Secrets Manager에서 비밀을 로드합니다.

### 기본 사용법

```python
from truthound.infrastructure.config import AwsSecretsSource

manager.add_source(AwsSecretsSource(
    secret_name="truthound/production",
    region="us-east-1",  # Or uses AWS_REGION env var
    priority=200,
))
```

### 생성자 파라미터

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `secret_name` | `str` | required | 비밀 이름 또는 ARN |
| `region` | `str \| None` | `None` | AWS 리전 (`AWS_REGION` env var 또는 `us-east-1`)으로 다시 떨어짐 |
| `priority` | `int` | `200` | 원본 우선 순위 |

### 비밀 형식

비밀은 JSON으로 저장되어야합니다 :

```json
{
    "database_host": "prod-db.amazonaws.com",
    "database_password": "secret123",
    "api_keys": {
        "slack": "xoxb-...",
        "pagerduty": "..."
    }
}
```

### AWS에서 비밀 만들기

```bash
# Using AWS CLI
aws secretsmanager create-secret \
    --name truthound/production \
    --secret-string '{"database_host":"prod-db.example.com","database_password":"secret123"}'

# Or update existing secret
aws secretsmanager put-secret-value \
    --secret-id truthound/production \
    --secret-string '{"database_host":"prod-db.example.com","database_password":"secret123"}'
```

### 인증

기본 AWS 자격 증명 체인을 사용합니다.

1. 환경 변수 (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`)
2. 공유 자격 증명 파일 (`~/.aws/credentials`)
3. IAM 역할 (EC2/ECS/Lambda를 위해)

### 핫 리로드 지원

```python
source = AwsSecretsSource(...)
source.supports_reload  # True

# Reload from AWS
new_secrets = source.reload()
```

## 여러 소스 결합

소스는 우선순위가 낮은 소스로부터 값을 우선 순위가 높은 소스와 함께 우선순위순서(최저 우선)로 처리됩니다.

### 예: 운영 설정

```python
from truthound.infrastructure.config import (
    ConfigManager,
    Environment,
    FileConfigSource,
    EnvConfigSource,
    VaultConfigSource,
)

manager = ConfigManager(environment=Environment.PRODUCTION)

# Base config (priority 10)
manager.add_source(FileConfigSource("config/base.yaml", priority=10))

# Environment-specific config (priority 20)
manager.add_source(FileConfigSource("config/production.yaml", priority=20))

# Environment variables (priority 100)
manager.add_source(EnvConfigSource(prefix="TRUTHOUND", priority=100))

# Vault secrets (priority 200)
manager.add_source(VaultConfigSource(
    url="https://vault.example.com",
    path="truthound/production",
    priority=200,
))

config = manager.load()
```

### 주문 합치기

1. 짐 `config/base.yaml` (우선권 10)
2. 맨 위에 `config/production.yaml` 병합 (우선 순위 20)
3. 상위 환경 변수 병합(우선 순위 100)
4. 우선순위 200인 Vault 비밀 값을 마지막으로 병합

### load_config 도우미 사용

`load_config` 함수는 일반적인 설정을 단순화합니다.

```python
from truthound.infrastructure.config import load_config

config = load_config(
    environment="production",
    config_path="config/",
    env_prefix="TRUTHOUND",
    use_vault=True,
    vault_url="https://vault.example.com",
    vault_path="truthound/production",
    use_aws_secrets=False,
    auto_reload=True,
    validate=True,
)
```

이것은 자동으로 설정:

- `base.{yaml|yml|json|toml}` (우선 순위 10)
- `{environment}.{yaml|yml|json|toml}` (우선 순위 20)
- `local.{yaml|yml|json|toml}` (우선권 30)
- 환경변수 (우선순위 100)
- Vault 또는 AWS의 비밀 값(우선순위 200)

## 사용자 정의 소스 만들기

`ConfigSource` 추상 기본 클래스 구현:

```python
from truthound.infrastructure.config import ConfigSource
from typing import Any

class CustomConfigSource(ConfigSource):
    def __init__(self, priority: int = 50) -> None:
        super().__init__(priority)

    def load(self) -> dict[str, Any]:
        """Load configuration from custom source."""
        # Implement your loading logic
        return {"key": "value"}

    def reload(self) -> dict[str, Any]:
        """Reload configuration (optional)."""
        return self.load()

    @property
    def supports_reload(self) -> bool:
        """Whether this source supports hot reload."""
        return True

# Use custom source
manager.add_source(CustomConfigSource(priority=150))
```

## 파일 형식 예

### YAML 설정

```yaml
# config/base.yaml
logging:
  level: INFO
  format: console

database:
  host: localhost
  port: 5432
  pool_size: 10

validation:
  timeout: 300
  max_workers: 4

metrics:
  enabled: true
  port: 9090
```

### JSON 설정

```json
{
  "logging": {
    "level": "INFO",
    "format": "console"
  },
  "database": {
    "host": "localhost",
    "port": 5432,
    "pool_size": 10
  }
}
```

### TOML 설정

```toml
[logging]
level = "INFO"
format = "console"

[database]
host = "localhost"
port = 5432
pool_size = 10
```
