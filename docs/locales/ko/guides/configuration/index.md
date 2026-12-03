# 설정 가이드

이 가이드는 Truthound의 Python API를 사용하여 구성 관리를 다룹니다. 환경 설정, 비밀 관리, 로깅, 메트릭 및 복원력 패턴에 대한 실용적인 워크플로가 포함됩니다.

---

## 빠른 시작

```python
from truthound.infrastructure.config import load_config

# Load configuration (auto-detects environment)
config = load_config()

# Access values with type safety
db_host = config.get("database.host", default="localhost")
db_port = config.get_int("database.port", default=5432)
debug = config.get_bool("debug", default=False)
```

---

## 주요 워크플로우

### 작업 흐름 1: 운영 환경 설정

```python
from truthound.infrastructure.config import load_config, Environment

# Production configuration with Vault secrets
config = load_config(
    environment=Environment.PRODUCTION,
    config_path="config/",
    env_prefix="TRUTHOUND",
    use_vault=True,
    vault_url="http://vault:8200",
    vault_path="truthound/production",
    validate=True,
)

# Access secrets (fetched from Vault)
db_password = config.get("database.password")
api_key = config.get("external_api.key")
```

### 워크 플로우 2 : 구조적 로깅 설정

```python
from truthound.infrastructure.logging import setup_logging, LogConfig

# Configure structured JSON logging
log_config = LogConfig(
    level="INFO",
    format="json",
    correlation_id_header="X-Request-ID",
    include_timestamp=True,
    include_hostname=True,
)

logger = setup_logging(log_config)

# Log with correlation ID
logger.info(
    "Validation completed",
    extra={
        "data_asset": "customers.csv",
        "issue_count": 5,
        "duration_ms": 1234,
    }
)
```

### 워크 플로우 3 : Prometheus 메트릭

```python
from truthound.infrastructure.metrics import MetricsCollector, start_http_server

# Initialize metrics
metrics = MetricsCollector()

# Start Prometheus endpoint
start_http_server(port=9090)

# Record validation metrics
with metrics.validation_duration.time():
    report = th.check("data.csv")

metrics.validation_total.inc(labels={"status": "success"})
metrics.issues_found.inc(len(report.issues))
```

### 워크 플로우 4 : 복원력 패턴

```python
from truthound.common.resilience import ResilienceBuilder
import truthound as th

# Build resilience policy
resilience = (
    ResilienceBuilder()
    .with_retry(max_attempts=3, backoff_factor=2.0)
    .with_circuit_breaker(failure_threshold=5, recovery_timeout=30)
    .with_timeout(seconds=60)
    .with_bulkhead(max_concurrent=10)
    .build()
)

# Execute with resilience
from truthound.datasources import PostgreSQLDataSource
source = PostgreSQLDataSource(table="users", host="db.example.com")

result = resilience.execute(lambda: th.check(source=source))
```

### 워크플로우 5: 규정 준수를 위한 감사 로깅

```python
from truthound.infrastructure.audit import AuditLogger, AuditConfig

# Configure audit logging
audit_config = AuditConfig(
    enabled=True,
    storage="elasticsearch",
    elasticsearch_url="http://elasticsearch:9200",
    index_prefix="truthound-audit",
    retention_days=365,  # SOC 2 compliance
)

audit = AuditLogger(audit_config)

# Log validation operations
audit.log(
    operation="validation",
    actor="system",
    resource="customers.csv",
    result="success",
    metadata={"issue_count": 0},
)
```

---

## 전체 문서

Truthound은 엔터프라이즈급 구성 관리 시스템을 제공하여 여러 환경, 구성 소스, 유효성 검사 및 핫 리로딩을 지원합니다.

## 아키텍처

```
ConfigSource[] (ordered by priority)
     |
     +---> EnvConfigSource (environment variables)
     +---> FileConfigSource (YAML, JSON, TOML)
     +---> VaultConfigSource (HashiCorp Vault)
     +---> AwsSecretsSource (AWS Secrets Manager)
     |
     v
ConfigManager
     |
     +---> Merge & Validate
     |
     v
ConfigProfile (typed access)
```

## 설정 우선 순위

구성 소스는 우선 순위 순서로 처리됩니다. 우선 순위가 높은 소스는 우선 순위가 낮은 소스보다 우선 순위가 낮은 소스를 우선합니다.

| 소스 | 중요도 | 설명 |
|--------|----------|-------------|
| 기본 파일 (`base.yaml`) | 10 | 일반적인 구성 |
| 환경 파일 (`production.yaml`) | 20 | 환경 관련 |
| 로컬 파일 (`local.yaml`) | 30 | 로컬 재정의 (git-ignored) |
| 환경 변수 | 100 | 런타임 오버라이드 |
| HashiCorp Vault | 200 | 우선순위 (Priority) |
| AWS Secrets Manager | 200 | 우선순위 (Priority) |

## 빠른 시작

### 기본 설정 로드

```python
from truthound.infrastructure.config import load_config, get_config

# Load configuration (uses defaults + environment variables)
config = load_config()

# Access configuration values
db_host = config.get("database.host", default="localhost")
db_port = config.get_int("database.port", default=5432)
debug = config.get_bool("debug", default=False)
```

### 모든 소스로 전체 설정

```python
from truthound.infrastructure.config import (
    load_config,
    Environment,
)

config = load_config(
    environment=Environment.PRODUCTION,
    config_path="config/",
    env_prefix="TRUTHOUND",
    use_vault=True,
    vault_url="http://vault:8200",
    vault_path="truthound/production",
    use_aws_secrets=True,
    aws_secret_name="truthound/production",
    auto_reload=True,
    validate=True,
)
```

## 환경

Truthound은 다섯 가지 환경 유형을 지원합니다.

```python
from truthound.infrastructure.config import Environment

class Environment(Enum):
    DEVELOPMENT = "development"
    TESTING = "testing"
    STAGING = "staging"
    PRODUCTION = "production"
    LOCAL = "local"
```

### 환경 감지

환경 변수는 다음과 같은 순서로 환경 변수를 감지합니다.

1. `TRUTHOUND_ENV`
2. `ENVIRONMENT`
3. `ENV`

설정되지 않은 경우 기본값은 `DEVELOPMENT`입니다.

### 환경 별명

| 입력 | 환경 |
|-------|-------------|
| `dev`, `development` | DEVELOPMENT |
| `test`, `testing` | TESTING |
| `stage`, `staging` | STAGING |
| `prod`, `production` | PRODUCTION |
| `local` | LOCAL |

### 환경 속성

```python
config = load_config()

# Check environment type
if config.is_production:  # True for PRODUCTION and STAGING
    # Production-specific logic
    pass

if config.is_development:  # True for DEVELOPMENT, LOCAL, and TESTING
    # Development-specific logic
    pass
```

## 입력된 구성 액세스

`ConfigProfile`은 구성 값에 대한 유형 안전 액세스를 제공합니다.

```python
config = load_config()

# String (default)
host = config.get("database.host", default="localhost")
host = config.get_str("database.host", default="localhost")

# Integer
port = config.get_int("database.port", default=5432)

# Float
timeout = config.get_float("request.timeout", default=30.0)

# Boolean
debug = config.get_bool("debug", default=False)

# List
hosts = config.get_list("database.hosts", default=[])

# Dictionary
options = config.get_dict("database.options", default={})

# Required values (raises ConfigError if missing)
secret = config.get("api.secret", required=True)
```

## 설정 검사

구성을 검증하기 위한 스키마를 정의합니다.

```python
from truthound.infrastructure.config import (
    ConfigSchema,
    ConfigField,
    ConfigValidator,
)

# Define schema
schema = ConfigSchema()
schema.add_field("database.host", str, required=True)
schema.add_field(
    "database.port",
    int,
    default=5432,
    min_value=1,
    max_value=65535,
)
schema.add_field(
    "logging.level",
    str,
    choices=["DEBUG", "INFO", "WARNING", "ERROR"],
)

# Validate
validator = ConfigValidator(schema)
errors = validator.validate(config_dict)
if errors:
    raise ConfigValidationError(errors)
```

### ConfigField의 선택권

| 옵션 | 유형 | 설명 |
|--------|------|-------------|
| `name` | str | 설정 키 (점별로 구분) |
| `type` | type | 예상된 Python 유형 |
| `required` | bool | 필드가 필요한지 여부 |
| `default` | 모두 | 찾을 수 없는 경우 기본값 |
| `min_value` | float | 최소값 (숫자) |
| `max_value` | float | 최대값 (숫자) |
| `pattern` | str | 정규식 패턴 (문자열에 대한) |
| `choices` | list | 허용된 값 |
| `description` | str | 필드 설명 |

## 기본 스키마

Truthound은 공통 구성 필드가 있는 기본 스키마를 포함합니다.

```python
from truthound.infrastructure.config import create_default_schema

schema = create_default_schema()
```

### 기본 필드

| 필드 | 유형 | 기본값 | 제약 |
|-------|------|---------|-------------|
| `logging.level` | str | `"INFO"` | TRACE, 제충, 정보, 경고, 과오, 비판적 |
| `logging.format` | str | `"console"` | 콘솔, json, 로그 |
| `metrics.enabled` | bool | `True` | - |
| `metrics.port` | int | `9090` | 1-65535 |
| `database.host` | str | `"localhost"` | - |
| `database.port` | int | `5432` | 1-65535 |
| `database.pool_size` | int | `10` | 1-100 |
| `validation.timeout` | int | `300` | >= 1 |
| `validation.max_workers` | int | `4` | 1-32 |

## 핫 리로드

소스가 변경될 때 자동으로 다시 로드를 지원합니다.

```python
from truthound.infrastructure.config import load_config, reload_config

# Enable auto-reload
config = load_config(auto_reload=True)

# Manual reload
config = reload_config()
```

### 콜백 새로 고침

설정이 변경될 때 알 수 있는 콜백 등록:

```python
from truthound.infrastructure.config import ConfigManager

manager = ConfigManager(auto_reload=True)

def on_config_change(new_config):
    print("Configuration changed!")
    # Re-initialize services with new config

manager.on_reload(on_config_change)
config = manager.load()
```

## 파일 구조

권장 설정 파일 구조:

```
config/
├── base.yaml        # Common configuration (priority 10)
├── development.yaml # Development-specific (priority 20)
├── staging.yaml     # Staging-specific (priority 20)
├── production.yaml  # Production-specific (priority 20)
└── local.yaml       # Local overrides, git-ignored (priority 30)
```

### 예: base.yaml

```yaml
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

### 예: production.yaml

```yaml
logging:
  level: WARNING
  format: json

database:
  pool_size: 50

metrics:
  enable_http: true
  push_gateway_url: http://pushgateway:9091
```

## 구성 가이드 페이지

다음 절에서 각 항목을 자세히 설명합니다.

- **[설정 소스](sources.md)** - 파일, 환경 변수, Vault, AWS 비밀 관리자
- **[탄력 패턴](resilience.md)** - 회로 차단기, 재시도, 벌크 헤드, 속도 제한기
- **[로깅 설정](logging.md)** - 여러 개의 싱크로 엔터프라이즈 로깅
- **[지표 설정](metrics.md)** - 프로메테우스 측정치
- **[감사 로깅](audit.md)** - 규정 준수 및 감사 추적
- **[암호화](encryption.md)** - 데이터 암호화 및 클라우드 KMS
- **[환경 변수](environment-vars.md)** - 완전한 참조

## 관련 문서

- [CI/CD 연동](../ci-cd.md) - CI/CD의 체크포인트 구성
- [데이터 소스](../datasources/index.md) - DataSource 구성 세부사항
- [저장소 백엔드](../stores/index.md) - 스토어 구성 옵션
- [데이터 프로파일링](../profiler/index.md) - 프로파일러 구성
