---
title: "로깅"
---

# 로깅

구조화된 로깅, 민감한 데이터 마스킹 및 플랫폼별 어댑터를 제공합니다.

## 기본 사용법

```python
from common.logging import get_logger, LogContext

logger = get_logger(__name__)

# Structured logging
logger.info("Processing data", rows=1000, platform="airflow")

# Context propagation
with LogContext(operation="validate", task_id="task_1"):
    logger.info("Starting validation")  # operation, task_id automatically included
    with LogContext(column="email"):
        logger.warning("Null values found")  # All context included
```

## 성능 로깅

```python
from common.logging import get_performance_logger

perf = get_performance_logger(__name__)

with perf.timed("database_query", table="users"):
    result = execute_query()
# Automatic logging: "database_query completed in 123.45ms"

@perf.timed_decorator()
def process_batch(data):
    return transform(data)
```

## 민감한 데이터 마스킹

민감한 정보를 자동으로 마스킹합니다:

```python
from common.logging import SensitiveDataMasker

# Automatic masking (password, api_key, token, etc.)
logger.info("Connecting", password="secret")  # password=***MASKED***

# URL credential masking
logger.info("DB: postgres://user:pass@host/db")  # pass -> ***MASKED***
```

## 플랫폼 어댑터

각 플랫폼에 대한 로깅 핸들러를 제공합니다.

```python
from common.logging import AirflowLoggerAdapter, DagsterLoggerAdapter, PrefectLoggerAdapter

# Airflow task logging
adapter = AirflowLoggerAdapter(task_instance)
logger.add_handler(adapter)

# Dagster op logging
adapter = DagsterLoggerAdapter(context)

# Prefect flow logging
adapter = PrefectLoggerAdapter()
```

## 로거 컴포넌트

### TruthoundLogger

코어 로거 클래스:

```python
from common.logging import TruthoundLogger

logger = TruthoundLogger(name="my_module")
logger.info("Message", key="value")
logger.warning("Warning", code=123)
logger.error("Error", exception=e)
```

### 핸들러

| 핸들러 | 설명 |
|---------|-------------|
| `StreamHandler` | 콘솔 출력 |
| `BufferingHandler` | 메모리 버퍼링 |
| `NullHandler` | 출력 없음 (테스트용) |

### 포맷터

| 포맷터 | 설명 |
|-----------|-------------|
| `JSONFormatter` | JSON 형식 출력 |
| `TextFormatter` | 텍스트 형식 출력 |

### 필터

| 필터 | 설명 |
|--------|-------------|
| `ContextFilter` | 컨텍스트 기반 필터링 |
| `LevelFilter` | 로그 수준 필터링 |
| `RegexFilter` | Regex 기반 필터링 |

## LogContext

중첩 가능한 컨텍스트 관리:

```python
from common.logging import LogContext

with LogContext(request_id="abc123"):
    # All logs within this block include request_id
    with LogContext(user_id="user_1"):
        # Both request_id and user_id included
        logger.info("Processing request")
```

## TimingResult

성능 측정 결과:

```python
from common.logging import get_performance_logger

perf = get_performance_logger(__name__)

result = perf.time_sync(expensive_function)
print(f"Duration: {result.duration_ms}ms")
```
