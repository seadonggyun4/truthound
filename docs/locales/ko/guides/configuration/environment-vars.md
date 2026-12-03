# 환경 변수 참조

Truthound 환경 변수에 대한 완전한 참조.

## Core 설정

| 변수 | 설명 | 기본값 |
|----------|-------------|---------|
| `TRUTHOUND_ENV` | 환경(개발, 준비, 운영) | `development` |
| `ENVIRONMENT` | 대체 환경 변수 | - |
| `ENV` | 대체 환경 변수 | - |

## 로깅

| 변수 | 설명 | 기본값 |
|----------|-------------|---------|
| `LOG_LEVEL` | 로그 수준 (TRACE, DEBUG, INFO, 경고, 오류, CRITICAL) | `INFO` |
| `LOG_FORMAT` | 로그 형식 (콘솔, json, logfmt) | `console` |
| `SERVICE_NAME` | 서비스 식별자 | `""` |
| `LOG_INCLUDE_CALLER` | 로그에 file:line:func 포함 | `false` |

## 지표

| 변수 | 설명 | 기본값 |
|----------|-------------|---------|
| `METRICS_ENABLED` | 메트릭 수집 사용하기 | `true` |
| `METRICS_HTTP_ENABLED` | HTTP 메트릭 엔드포인트 활성화 | `false` |
| `METRICS_PORT` | 메트릭 HTTP 포트 | `9090` |
| `METRICS_PUSH_GATEWAY_URL` | Push Gateway URL을 설정하세요 | `""` |

## 데이터베이스

| 변수 | 설명 | 기본값 |
|----------|-------------|---------|
| `TRUTHOUND_DATABASE_HOST` | 데이터베이스 호스트 | `localhost` |
| `TRUTHOUND_DATABASE_PORT` | 데이터베이스 포트 | `5432` |
| `TRUTHOUND_DATABASE_POOL_SIZE` | 연결 풀 크기 | `10` |

## 검사

| 변수 | 설명 | 기본값 |
|----------|-------------|---------|
| `TRUTHOUND_VALIDATION_TIMEOUT` | 몇 초 단위의 검사 시간 제한 | `300` |
| `TRUTHOUND_VALIDATION_MAX_WORKERS` | 최대 워커 스레드 수 | `4` |

## 스위트 생성기

| 변수 | 설명 | 기본값 |
|----------|-------------|---------|
| `TRUTHOUND_SUITE_STRICTNESS` | 스위트 엄격 수준 (엄격, 중간, 느슨한) | `medium` |
| `TRUTHOUND_SUITE_MIN_CONFIDENCE` | 최소 신뢰 수준(낮음, 중간, 높음) | `medium` |
| `TRUTHOUND_SUITE_FORMAT` | 출력 형식(yaml, json, 파이썬, toml) | `yaml` |
| `TRUTHOUND_SUITE_INCLUDE_CATEGORIES` | 콤마로 구분된 (comma-separated) | all |
| `TRUTHOUND_SUITE_EXCLUDE_CATEGORIES` | 제외할 항목(comma-separated) | none |

## 비밀 값 관리 서비스

### HashiCorp Vault

| 변수 | 설명 |
|----------|-------------|
| `VAULT_TOKEN` | Vault 인증 토큰 |
| `VAULT_ADDR` | Vault 서버 주소 |

### AWS

| 변수 | 설명 |
|----------|-------------|
| `AWS_REGION` | AWS 리전 |
| `AWS_ACCESS_KEY_ID` | AWS 액세스 키 ID |
| `AWS_SECRET_ACCESS_KEY` | AWS 비밀 액세스 키 |
| `AWS_SESSION_TOKEN` | AWS 세션 토큰(임시 자격 증명) |

### GCP

| 변수 | 설명 |
|----------|-------------|
| `GCP_PROJECT_ID` | GCP 프로젝트 ID |
| `GOOGLE_APPLICATION_CREDENTIALS` | 서비스 계정 키 파일 경로 |

### Azure에서

| 변수 | 설명 |
|----------|-------------|
| `AZURE_TENANT_ID` | Azure 테넌트 ID |
| `AZURE_CLIENT_ID` | Azure 클라이언트 ID |
| `AZURE_CLIENT_SECRET` | Azure 클라이언트 비밀 |
| `AZURE_STORAGE_CONNECTION_STRING` | Azure Storage 연결 문자열 |

## 암호화

| 변수 | 설명 | 기본값 |
|----------|-------------|---------|
| `TRUTHOUND_MASTER_KEY` | 로컬 키 공급자 암호 | - |

## 중첩된 설정

`TRUTHOUND_` 접두사가 있는 환경 변수는 자동으로 중첩된 구성으로 변환됩니다.

```bash
# Sets database.host
TRUTHOUND_DATABASE_HOST=localhost

# Sets database.port
TRUTHOUND_DATABASE_PORT=5432

# Sets logging.level
TRUTHOUND_LOGGING_LEVEL=DEBUG

# Sets validation.timeout
TRUTHOUND_VALIDATION_TIMEOUT=300

# Sets validation.max_workers
TRUTHOUND_VALIDATION_MAX_WORKERS=4
```

## 유형 추론

값은 자동으로 적절한 유형으로 변환됩니다.

| 값 | 유형 | 예제 |
|-------|------|---------|
| `true`, `yes`, `1`, `on` | `bool` (참) | `TRUTHOUND_DEBUG=true` |
| `false`, `no`, `0`, `off` | `bool` (거짓) | `TRUTHOUND_DEBUG=false` |
| `null`, `none`, `` | `None` | `TRUTHOUND_VALUE=null` |
| 정수 문자열 | `int` | `TRUTHOUND_PORT=5432` |
| 부동소수점 수를 나타내는 문자열 | `float` | `TRUTHOUND_TIMEOUT=30.5` |
| JSON 배열/객체 | `list`/`dict` | `TRUTHOUND_HOSTS=["a","b"]` |
| 기타 | `str` | `TRUTHOUND_NAME=app` |

## 예제

### 개발 설정

```bash
export TRUTHOUND_ENV=development
export LOG_LEVEL=DEBUG
export LOG_FORMAT=console
export METRICS_ENABLED=false
```

### 프로덕션 설정

```bash
export TRUTHOUND_ENV=production
export LOG_LEVEL=INFO
export LOG_FORMAT=json
export SERVICE_NAME=truthound-api
export ENVIRONMENT=production

# Metrics
export METRICS_ENABLED=true
export METRICS_HTTP_ENABLED=true
export METRICS_PORT=9090

# Database
export TRUTHOUND_DATABASE_HOST=prod-db.example.com
export TRUTHOUND_DATABASE_PORT=5432
export TRUTHOUND_DATABASE_POOL_SIZE=50

# Validation
export TRUTHOUND_VALIDATION_TIMEOUT=600
export TRUTHOUND_VALIDATION_MAX_WORKERS=8

# AWS
export AWS_REGION=us-east-1

# Vault
export VAULT_TOKEN=hvs.CAESIE...
export VAULT_ADDR=https://vault.example.com
```

### Docker 작성

```yaml
version: '3.8'
services:
  truthound:
    image: truthound:latest
    environment:
      TRUTHOUND_ENV: production
      LOG_LEVEL: INFO
      LOG_FORMAT: json
      SERVICE_NAME: truthound
      ENVIRONMENT: production
      METRICS_ENABLED: 'true'
      METRICS_HTTP_ENABLED: 'true'
      METRICS_PORT: '9090'
      TRUTHOUND_DATABASE_HOST: postgres
      TRUTHOUND_DATABASE_PORT: '5432'
      TRUTHOUND_DATABASE_POOL_SIZE: '20'
      AWS_REGION: us-east-1
    secrets:
      - vault_token
      - aws_credentials

secrets:
  vault_token:
    external: true
  aws_credentials:
    external: true
```

### 쿠버네티스 ConfigMap

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: truthound-config
data:
  TRUTHOUND_ENV: production
  LOG_LEVEL: INFO
  LOG_FORMAT: json
  SERVICE_NAME: truthound
  ENVIRONMENT: production
  METRICS_ENABLED: "true"
  METRICS_HTTP_ENABLED: "true"
  METRICS_PORT: "9090"
  TRUTHOUND_DATABASE_HOST: postgres-service
  TRUTHOUND_DATABASE_PORT: "5432"
  TRUTHOUND_DATABASE_POOL_SIZE: "20"
  TRUTHOUND_VALIDATION_TIMEOUT: "600"
  TRUTHOUND_VALIDATION_MAX_WORKERS: "8"
```

### Kubernetes Secret

```yaml
apiVersion: v1
kind: Secret
metadata:
  name: truthound-secrets
type: Opaque
stringData:
  VAULT_TOKEN: hvs.CAESIE...
  AWS_ACCESS_KEY_ID: AKIA...
  AWS_SECRET_ACCESS_KEY: ...
```

## 중요도

여러 위치에 동일한 구성이 설정된 경우:

1. **환경 변수** (최우선 순위)
2. **로컬 설정 파일** (`local.yaml`)
3. **환경별 설정** (`production.yaml`)
4. **기본 설정 파일** (`base.yaml`)

환경 변수는 항상 파일 기반 구성을 재정의합니다.
