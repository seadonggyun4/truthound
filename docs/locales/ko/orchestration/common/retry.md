---
title: "재시도"
---

# 재시도

재시도 데코레이터와 다양한 백오프 전략을 제공하여 일시적인 고장을 처리합니다.

## 기본 사용법

```python
from common.retry import retry, RetryConfig, RetryStrategy

# Simple decorator usage
@retry(max_attempts=3, exceptions=(ConnectionError, TimeoutError))
def fetch_data():
    return api.get("/data")

# Detailed control with configuration object
config = RetryConfig(
    max_attempts=5,
    base_delay_seconds=1.0,
    max_delay_seconds=60.0,
    strategy=RetryStrategy.EXPONENTIAL,
    jitter=True,
)

@retry(config=config)
async def async_fetch():
    return await api.async_get("/data")
```

## 프리셋 설정

```python
from common.retry import (
    DEFAULT_RETRY_CONFIG,      # Default: 3 attempts, exponential backoff
    AGGRESSIVE_RETRY_CONFIG,   # Aggressive: 10 attempts, 0.5s start
    CONSERVATIVE_RETRY_CONFIG, # Conservative: 3 attempts, 5s start
    NO_DELAY_RETRY_CONFIG,     # No delay: for testing
)

@retry(config=AGGRESSIVE_RETRY_CONFIG)
def unreliable_operation():
    return external_service.call()
```

## 재시도 전략

| 전략 | 설명 | 예제 (base=1s) |
|----------|-------------|-------------------|
| `FIXED` | 고정 지연 | 1s, 1s, 1s |
| `EXPONENTIAL` | 지수 역회전 | 1s, 2s, 4s, 8s |
| `LINEAR` | 선형 증가 | 1s, 2s, 3s, 4s |
| `FIBONACCI` | 피보나치 수열 | 1s, 1s, 2s, 3s, 5s |

## 빌더 패턴

변경 불가능한 설정 객체를 유창하게 수정합니다:

```python
from common.retry import RetryConfig, RetryStrategy

config = RetryConfig()
config = config.with_max_attempts(5)
config = config.with_delays(base_delay_seconds=2.0, max_delay_seconds=120.0)
config = config.with_strategy(RetryStrategy.LINEAR)
config = config.with_exceptions(
    exceptions=(ValueError, ConnectionError),
    non_retryable=(KeyError,),
)
```

## 훅

재시도 이벤트 모니터링:

```python
from common.retry import retry, LoggingRetryHook, MetricsRetryHook

# Logging hook: automatic retry event logging
logging_hook = LoggingRetryHook()

# Metrics hook: retry statistics collection
metrics_hook = MetricsRetryHook()

@retry(max_attempts=3, hooks=[logging_hook, metrics_hook])
def monitored_operation():
    return do_something()

# Query metrics
print(metrics_hook.total_retries)
print(metrics_hook.successful_retries)
print(metrics_hook.failed_operations)
```

## 데코레이터 없이 사용

```python
from common.retry import retry_call, retry_call_async, RetryExecutor

# Synchronous function
result = retry_call(
    external_api.fetch,
    endpoint="/data",
    config=RetryConfig(max_attempts=3),
)

# Asynchronous function
result = await retry_call_async(
    async_api.fetch,
    endpoint="/data",
    config=RetryConfig(max_attempts=3),
)

# Using RetryExecutor
executor = RetryExecutor(config)
result = executor.execute(function, *args, **kwargs)
```

## 지연 계산기

| 계산기 | 설명 |
|------------|-------------|
| `FixedDelayCalculator` | 고정 지연 |
| `ExponentialDelayCalculator` | 지수 역회전 |
| `LinearDelayCalculator` | 선형 증가 |
| `FibonacciDelayCalculator` | 피보나치 수열 |

## 예외 필터

| 필터 | 설명 |
|--------|-------------|
| `TypeBasedExceptionFilter` | 예외 유형 기반 필터링 |
| `CallableExceptionFilter` | 기능 기반 필터링 |
| `CompositeExceptionFilter` | 복합 필터 |
