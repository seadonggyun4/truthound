# 로깅 설정

Truthound은 상관 ID, 다중 출력 싱크 및 비동기 버퍼링 로깅을 갖춘 엔터프라이즈급 구조 로깅 시스템을 제공합니다.

## 아키텍처

```
CorrelationContext (thread-local)
       |
       v
EnterpriseLogger
       |
       +---> LogSink[] (parallel dispatch)
               |
               +---> ConsoleSink
               +---> FileSink
               +---> JsonFileSink
               +---> ElasticsearchSink
               +---> LokiSink
               +---> FluentdSink
```

## 빠른 시작

```python
from truthound.infrastructure.logging import (
    configure_logging,
    get_logger,
    correlation_context,
)

# Configure for production
configure_logging(
    level="info",
    format="json",
    service="truthound",
    environment="production",
    sinks=[
        {"type": "console"},
        {"type": "elasticsearch", "url": "http://elk:9200"},
    ],
)

# Get logger
logger = get_logger(__name__)
logger.info("Application started", version="1.0.0")

# Use correlation context
with correlation_context(request_id="req-123", user_id="user-456"):
    logger.info("Processing request")  # Includes request_id and user_id
```

## 로그 수준

| 수준 | 값 | 설명 |
|-------|-------|-------------|
| `TRACE` | 5 | 자세한 디버깅 정보 |
| `DEBUG` | 10 | 디버그 정보 |
| `INFO` | 20 | 정보 메시지 |
| `WARNING` | 30 | 경고 메시지 |
| `ERROR` | 40 | 오류 메시지 |
| `CRITICAL` | 50 | 심각한 오류 |
| `AUDIT` | 60 | 감사 이벤트를위한 특별 수준 |

```python
from truthound.infrastructure.logging import LogLevel

# Convert from string
level = LogLevel.from_string("info")  # LogLevel.INFO
level = LogLevel.from_string("warn")  # LogLevel.WARNING
level = LogLevel.from_string("fatal") # LogLevel.CRITICAL
```

## LogConfig

로깅을 위한 설정 데이터 클래스입니다.

```python
from truthound.infrastructure.logging import LogConfig, LogLevel

config = LogConfig(
    level=LogLevel.INFO,         # Log level (str or LogLevel)
    format="json",               # Output format: console, json, logfmt
    service="truthound",         # Service name for identification
    environment="production",    # Environment name
    include_caller=False,        # Include file:line:function
    include_meta=True,           # Include thread/process info
    sinks=[{"type": "console"}], # Sink configurations
    async_logging=True,          # Enable async buffered logging
    buffer_size=1000,            # Buffer size for async logging
    flush_interval=1.0,          # Flush interval in seconds
)
```

### 미리 설정

```python
# Development preset
# level=DEBUG, format=console, include_caller=True, async_logging=False
config = LogConfig.development()

# Production preset
# level=INFO, format=json, async_logging=True
config = LogConfig.production("my-service")

# From environment variables
# Uses LOG_LEVEL, LOG_FORMAT, SERVICE_NAME, ENVIRONMENT
config = LogConfig.from_environment()
```

### 환경 변수

| 변수 | LogConfig 필드 | 기본값 |
|----------|-----------------|---------|
| `LOG_LEVEL` | `level` | `INFO` |
| `LOG_FORMAT` | `format` | `console` |
| `SERVICE_NAME` | `service` | `""` |
| `ENVIRONMENT` | `environment` | `development` |
| `LOG_INCLUDE_CALLER` | `include_caller` | `false` |

## 로그 싱크

### ConsoleSink

선택적인 착색을 가진 stdout/stderr에 산출 통나무.

```python
from truthound.infrastructure.logging import ConsoleSink, LogLevel

sink = ConsoleSink(
    stream=None,                 # Output stream (None for auto)
    color=True,                  # Enable ANSI colors
    format="console",            # console, json, logfmt
    split_stderr=True,           # Send warnings+ to stderr
    timestamp_format="%Y-%m-%d %H:%M:%S",
    level=LogLevel.DEBUG,        # Minimum level to accept
)
```

dict를 통한 설정:

```python
sinks = [
    {
        "type": "console",
        "color": True,
        "format": "json",
    }
]
```

### FileSink

파일 출력을 지원하는 로테이션.

```python
from truthound.infrastructure.logging import FileSink

sink = FileSink(
    path="/var/log/truthound.log",
    format="json",               # json, logfmt, text
    max_bytes=10 * 1024 * 1024,  # 10MB before rotation
    backup_count=5,              # Number of backup files
    encoding="utf-8",
)
```

dict를 통한 설정:

```python
sinks = [
    {
        "type": "file",
        "path": "/var/log/truthound.log",
        "format": "json",
        "max_bytes": 10485760,
        "backup_count": 5,
    }
]
```

### JsonFileSink

JSON 파일 출력을 위한 편리한 래퍼.

```python
from truthound.infrastructure.logging import JsonFileSink

sink = JsonFileSink(
    path="/var/log/truthound.jsonl",
    max_bytes=10 * 1024 * 1024,
    backup_count=5,
)
```

dict를 통한 설정:

```python
sinks = [
    {
        "type": "json_file",
        "path": "/var/log/truthound.jsonl",
    }
]
```

### ElasticsearchSink

대량 인덱싱으로 Elasticsearch/OpenSearch에 로그를 보냅니다.

```python
from truthound.infrastructure.logging import ElasticsearchSink

sink = ElasticsearchSink(
    url="http://elasticsearch:9200",
    index_prefix="truthound-logs",
    index_pattern="daily",       # daily, weekly, monthly
    username=None,               # Basic auth username
    password=None,               # Basic auth password
    api_key=None,                # API key for auth
    batch_size=100,              # Records per bulk request
    flush_interval=5.0,          # Flush interval in seconds
)
```

dict를 통한 설정:

```python
sinks = [
    {
        "type": "elasticsearch",
        "url": "https://es.example.com:9200",
        "index_prefix": "truthound-logs",
        "index_pattern": "daily",
        "api_key": "${ES_API_KEY}",
    }
]
```

패턴에 따른 인덱스 이름:

| 패턴 | 인덱스 이름 예 |
|---------|-------------------|
| `daily` | `truthound-logs-2024.01.15` |
| `weekly` | `truthound-logs-2024.03` |
| `monthly` | `truthound-logs-2024.01` |

### LokiSink

레이블을 사용하여 Grafana Loki에 로그를 보냅니다.

```python
from truthound.infrastructure.logging import LokiSink

sink = LokiSink(
    url="http://loki:3100/loki/api/v1/push",
    labels={
        "app": "truthound",
        "env": "production",
    },
    batch_size=100,
    flush_interval=5.0,
)
```

dict를 통한 설정:

```python
sinks = [
    {
        "type": "loki",
        "url": "http://loki:3100/loki/api/v1/push",
        "labels": {"app": "truthound", "env": "production"},
    }
]
```

### FluentdSink

Forward 프로토콜을 사용하여 Fluentd에 로그를 보냅니다.

```python
from truthound.infrastructure.logging import FluentdSink

sink = FluentdSink(
    host="localhost",
    port=24224,
    tag="truthound",             # Tag prefix
)
```

dict를 통한 설정:

```python
sinks = [
    {
        "type": "fluentd",
        "host": "fluentd.example.com",
        "port": 24224,
        "tag": "truthound.logs",
    }
]
```

## 상관 관계 컨텍스트

분산 추적을 위한 스레드-로컬 컨텍스트.

### 기본 사용법

```python
from truthound.infrastructure.logging import (
    correlation_context,
    get_correlation_id,
    set_correlation_id,
    generate_correlation_id,
)

# Auto-generate correlation ID
with correlation_context():
    logger.info("Processing")  # Includes auto-generated correlation_id

# With explicit fields
with correlation_context(
    request_id="req-123",
    user_id="user-456",
    trace_id="trace-789",
):
    logger.info("User action")  # Includes all context fields
    call_downstream_service()   # Context propagates

# Manual management
set_correlation_id("custom-id-456")
current_id = get_correlation_id()
```

### HTTP 헤더 전파

```python
from truthound.infrastructure.logging import CorrelationContext

# Convert context to HTTP headers for outgoing requests
headers = CorrelationContext.to_headers()
# {'X-Correlation-Request-Id': 'req-123', 'X-Correlation-User-Id': 'user-456'}

# Extract context from incoming HTTP headers
context = CorrelationContext.from_headers(request.headers)
with correlation_context(**context):
    process_request()
```

### 중첩된 컨텍스트

```python
with correlation_context(request_id="req-123"):
    logger.info("Outer context")  # request_id=req-123

    with correlation_context(span_id="span-456"):
        logger.info("Inner context")  # request_id=req-123, span_id=span-456

    logger.info("Back to outer")  # request_id=req-123
```

## EnterpriseLogger

필드 바인딩 및 상관 관계가 지원되는 완전한 기능의 로거.

### 기본 사용법

```python
from truthound.infrastructure.logging import EnterpriseLogger, LogConfig

logger = EnterpriseLogger(
    "my.module",
    config=LogConfig.production("my-service"),
)

logger.info("Request received", path="/api/users", method="GET")
logger.warning("Rate limit approaching", current=95, limit=100)
logger.error("Database connection failed", host="db.example.com")
```

### 필드 바인딩

바인딩된 필드로 자식 로거 만들기:

```python
# Create logger with bound fields
request_logger = logger.bind(
    request_id="abc123",
    user_id="user-456",
    ip_address="192.168.1.1",
)

# All logs include bound fields automatically
request_logger.info("Authentication successful")
request_logger.info("Processing order", order_id="ord-789")
```

### 예외 로깅

```python
try:
    risky_operation()
except Exception as e:
    logger.exception("Operation failed", operation="risky")
    # Automatically includes exception type, message, and traceback
```

### 로깅 방법

| 방법 | 수준 | 설명 |
|--------|-------|-------------|
| `trace(msg, **fields)` | TRACE | 자세한 디버깅 |
| `debug(msg, **fields)` | DEBUG | 디버그 정보 |
| `info(msg, **fields)` | INFO | 정보 메시지 |
| `warning(msg, **fields)` | WARNING | 경고 메시지 |
| `warn(msg, **fields)` | WARNING | 경고에 대한 별명 |
| `error(msg, **fields)` | ERROR | 오류 메시지 |
| `critical(msg, **fields)` | CRITICAL | 심각한 오류 |
| `fatal(msg, **fields)` | CRITICAL | Critical 에 대한 설명 |
| `exception(msg, exc, **fields)` | ERROR | 예외로 기록 |
| `audit(msg, **fields)` | AUDIT | 감사 이벤트 |

## 출력 형식

### 콘솔 형식

개발을 위한 사람이 읽을 수 있는 형식:

```
2024-01-15 10:30:45 INFO     [abc12345] [my.module] Request received path=/api/users method=GET
```

### JSON 형식

로그 집계를 위한 구조화된 형식:

```json
{
  "timestamp": "2024-01-15T10:30:45.123456+00:00",
  "@timestamp": "2024-01-15T10:30:45.123456+00:00",
  "level": "info",
  "message": "Request received",
  "logger": "my.module",
  "correlation_id": "abc12345",
  "service": "truthound",
  "environment": "production",
  "path": "/api/users",
  "method": "GET",
  "thread_id": 12345,
  "thread_name": "MainThread",
  "process_id": 6789,
  "hostname": "web-1"
}
```

### Logfmt 형식

구조화된 로깅을 위한 키-값 형식:

```
ts=2024-01-15T10:30:45.123456+00:00 level=info msg="Request received" logger=my.module correlation_id=abc12345 path=/api/users method=GET
```

## 전역 설정

### configure_logging

```python
from truthound.infrastructure.logging import configure_logging

configure_logging(
    level="info",
    format="json",
    service="truthound",
    environment="production",
    sinks=[
        {"type": "console"},
        {"type": "file", "path": "/var/log/truthound.log"},
        {"type": "elasticsearch", "url": "http://elk:9200"},
    ],
    async_logging=True,
    buffer_size=1000,
    include_caller=False,
)
```

### get_logger

```python
from truthound.infrastructure.logging import get_logger

# Get or create logger (uses global config)
logger = get_logger(__name__)
logger = get_logger("my.module.name")
```

### reset_logging

```python
from truthound.infrastructure.logging import reset_logging

# Reset to defaults (closes all loggers)
reset_logging()
```

## 운영 예

```python
from truthound.infrastructure.logging import (
    configure_logging,
    get_logger,
    correlation_context,
)

# Configure for production
configure_logging(
    level="info",
    format="json",
    service="truthound-api",
    environment="production",
    sinks=[
        # Console for container logs
        {"type": "console", "format": "json"},
        # File backup
        {
            "type": "file",
            "path": "/var/log/truthound/api.log",
            "max_bytes": 52428800,  # 50MB
            "backup_count": 10,
        },
        # Elasticsearch for centralized logging
        {
            "type": "elasticsearch",
            "url": "https://es.example.com:9200",
            "index_prefix": "truthound-api",
            "api_key": "${ES_API_KEY}",
        },
        # Loki for Grafana
        {
            "type": "loki",
            "url": "http://loki:3100/loki/api/v1/push",
            "labels": {"app": "truthound-api", "env": "production"},
        },
    ],
    async_logging=True,
    buffer_size=2000,
)

# Application code
logger = get_logger(__name__)

def handle_request(request):
    with correlation_context(
        request_id=request.headers.get("X-Request-ID"),
        user_id=request.user_id,
    ):
        logger.info("Request started", path=request.path, method=request.method)
        try:
            result = process_request(request)
            logger.info("Request completed", status=200)
            return result
        except Exception as e:
            logger.exception("Request failed", status=500)
            raise
```
