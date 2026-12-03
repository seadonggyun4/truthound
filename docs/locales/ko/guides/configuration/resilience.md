# 복원 패턴 구성

Truthound은 데이터베이스, API 및 메시지 큐와 같은 외부 종속성에서의 실패를 방지하기 위해 복원 패턴을 제공합니다.

## 개요

| 패턴 | 목적 | 사용 사례 |
|---------|---------|----------|
| 서킷 브레이커 | 계단식 실패 방지 | 외부 API, 데이터베이스 |
| 재시도 | 일시적인 실패로부터 회복 | 네트워크 문제, 시간 초과 |
| 벌크헤드 | 자원 분리 | 연결 풀, 스레드 풀 |
| 속도 제한기 | 요청 비율 제어 | API 속도 제한, 할당량 |

## CircuitBreakerConfig

오류율을 모니터링하고 서비스 실패에 대한 요청을 일시적으로 중지하여 계단식 실패를 방지합니다.

### 설정

```python
from truthound.common.resilience import CircuitBreakerConfig

config = CircuitBreakerConfig(
    failure_threshold=5,           # Failures to open circuit
    success_threshold=3,           # Successes to close circuit
    timeout_seconds=30.0,          # Time before half-open
    half_open_max_calls=3,         # Test calls in half-open state
    failure_rate_threshold=50.0,   # Failure rate % to open
    slow_call_threshold_ms=1000.0, # Slow call definition
    slow_call_rate_threshold=50.0, # Slow call % to open
    window_size=100,               # Measurement window
    excluded_exceptions=(),        # Exceptions that don't count as failures
    record_slow_calls=True,        # Whether to track slow calls
)
```

### 매개변수

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `failure_threshold` | `int` | `5` | 회로를 열기 전에 실패의 수 |
| `success_threshold` | `int` | `3` | 반쯤 열린 회로에서의 성공 수 |
| `timeout_seconds` | `float` | `30.0` | 반으로 전환하기 전에 열린 상태에서 시간 |
| `half_open_max_calls` | `int` | `3` | 반 개방 상태에서 허용되는 최대 통화 수 |
| `failure_rate_threshold` | `float` | `50.0` | 실패 비율 백분율 (0-100) 열리는 방아쇠를 당기기 위하여 |
| `slow_call_threshold_ms` | `float` | `1000.0` | 느린 통화 시 대기 시간 기준(ms) |
| `slow_call_rate_threshold` | `float` | `50.0` | 느린 통화 속도 비율 (0-100)이 열려 트리거 |
| `window_size` | `int` | `100` | 속도 계산을 추적할 통화 수 |
| `excluded_exceptions` | `tuple` | `()` | 실패로 간주되지 않는 예외 |
| `record_slow_calls` | `bool` | `True` | 느린 통화를 추적할 지 여부 |

### 회로 상태

```
     ┌──────────────────────────────────────┐
     │                                      │
     ▼                                      │
 ┌───────┐    failure_threshold    ┌───────┐
 │ CLOSED │ ─────────────────────► │  OPEN │
 └───────┘                         └───────┘
     ▲                                  │
     │                                  │ timeout_seconds
     │                                  ▼
     │    success_threshold      ┌───────────┐
     └─────────────────────────  │ HALF-OPEN │
                                 └───────────┘
```

### 미리 설정

```python
# Aggressive - opens quickly, recovers slowly
# failure_threshold=3, success_threshold=3, timeout_seconds=60.0, failure_rate_threshold=30.0
config = CircuitBreakerConfig.aggressive()

# Lenient - tolerates more failures
# failure_threshold=10, success_threshold=1, timeout_seconds=15.0, failure_rate_threshold=80.0
config = CircuitBreakerConfig.lenient()

# Disabled - effectively disabled (high threshold)
# failure_threshold=1_000_000, timeout_seconds=0.1
config = CircuitBreakerConfig.disabled()

# Database optimized
# failure_threshold=5, success_threshold=2, timeout_seconds=30.0, slow_call_threshold_ms=5000.0
config = CircuitBreakerConfig.for_database()

# External API optimized
# failure_threshold=3, success_threshold=2, timeout_seconds=60.0, slow_call_threshold_ms=2000.0
config = CircuitBreakerConfig.for_external_api()
```

## RetryConfig

구성 가능한 백오프 전략으로 실패한 작업을 자동으로 다시 시도합니다.

### 설정

```python
from truthound.common.resilience import RetryConfig

config = RetryConfig(
    max_attempts=3,                # Maximum number of attempts (1 = no retry)
    base_delay=0.1,                # Base delay in seconds
    max_delay=30.0,                # Maximum delay cap in seconds
    exponential_base=2.0,          # Multiplier for exponential backoff
    jitter=True,                   # Whether to add random jitter
    jitter_factor=0.5,             # Maximum jitter as a fraction (0.0-1.0)
    retryable_exceptions=(ConnectionError, TimeoutError, OSError),
    non_retryable_exceptions=(ValueError, TypeError, KeyError),
)
```

### 매개변수

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `max_attempts` | `int` | `3` | 최대 시도 횟수 (1 = 재시도 없음) |
| `base_delay` | `float` | `0.1` | 초 단위의 기본 지연 시간 |
| `max_delay` | `float` | `30.0` | 최대 지연 시간(초) |
| `exponential_base` | `float` | `2.0` | 지수 배율 계산을 위한 승수 |
| `jitter` | `bool` | `True` | 지연에 임의의 지터를 추가할 지 여부 |
| `jitter_factor` | `float` | `0.5` | 분수로 최대 지터 (0.0-1.0) |
| `retryable_exceptions` | `tuple` | `(ConnectionError, TimeoutError, OSError)` | 재시도를 트리거하는 예외 |
| `non_retryable_exceptions` | `tuple` | `(ValueError, TypeError, KeyError)` | 다시 시도하지 말아야 할 예외 |

### 지연 계산

시도 지연 `n` (0-인덱스)은 다음과 같이 계산됩니다.

```
delay = min(base_delay * (exponential_base ** n), max_delay)

# With jitter:
jitter_range = delay * jitter_factor
delay = delay + random.uniform(-jitter_range, jitter_range)
```

기본 설정의 예:
- 시도 0: ~0.1s
- 시도 1: ~0.2s
- 시도 2: ~0.4s
- 시도 3: ~0.8s

### 미리 설정

```python
# No retry - fail immediately
# max_attempts=1
config = RetryConfig.no_retry()

# Quick retry for transient failures
# max_attempts=3, base_delay=0.05, max_delay=1.0
config = RetryConfig.quick()

# Persistent retry for important operations
# max_attempts=5, base_delay=0.5, max_delay=30.0
config = RetryConfig.persistent()

# Standard exponential backoff
# max_attempts=4, base_delay=0.1, max_delay=10.0, exponential_base=2.0
config = RetryConfig.exponential()
```

### 도움말

```python
config = RetryConfig()

# Calculate delay for a specific attempt
delay = config.calculate_delay(attempt=2)  # Returns delay in seconds

# Check if an exception should trigger retry
should_retry = config.is_retryable(ConnectionError())  # True
should_retry = config.is_retryable(ValueError())       # False
```

## BulkheadConfig

자원을 분리하여 한 구성 요소가 모든 사용 가능한 리소스를 소비하지 못하도록 합니다.

### 설정

```python
from truthound.common.resilience import BulkheadConfig

config = BulkheadConfig(
    max_concurrent=10,             # Maximum concurrent executions
    max_wait_time=0.0,             # Maximum time to wait for a slot (0 = fail immediately)
    fairness=True,                 # FIFO ordering for waiting requests
)
```

### 매개변수

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `max_concurrent` | `int` | `10` | 최대 동시 실행 |
| `max_wait_time` | `float` | `0.0` | 최대 슬롯 대기 시간(초) (0 = 즉시 실패) |
| `fairness` | `bool` | `True` | 대기 요청에 대해 공정한(FIFO) 주문을 사용할지 여부 |

### 미리 설정

```python
# Small bulkhead for limited resources
# max_concurrent=5
config = BulkheadConfig.small()

# Medium bulkhead for moderate concurrency
# max_concurrent=20
config = BulkheadConfig.medium()

# Large bulkhead for high concurrency
# max_concurrent=50
config = BulkheadConfig.large()

# Database optimized (with wait time)
# max_concurrent=10, max_wait_time=5.0
config = BulkheadConfig.for_database()
```

## RateLimiterConfig

서비스 부담을 줄이거나 할당량을 초과하지 않도록 요청 비율을 제어합니다.

### 설정

```python
from truthound.common.resilience import RateLimiterConfig

config = RateLimiterConfig(
    rate=100,                      # Number of permits per period
    period_seconds=1.0,            # Period duration in seconds
    burst_size=None,               # Maximum burst size (defaults to rate)
    algorithm="token_bucket",      # Rate limiting algorithm
)
```

### 매개변수

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `rate` | `int` | `100` | 기간 당 허용 횟수 |
| `period_seconds` | `float` | `1.0` | 초 단위의 주기 기간 |
| `burst_size` | `int \| None` | `None` | 최대 버스트 크기 (설정하지 않으면 기본값은 `rate`) |
| `algorithm` | `str` | `"token_bucket"` | 속도 제한 알고리즘 |

### 알고리즘

| 알고리즘 | 설명 |
|-----------|-------------|
| `token_bucket` | 토큰은 안정적인 속도로 리필되며 최대 burst_size까지 파열 할 수 있습니다. |
| `sliding_window` | 슬라이딩 시간 창에서 요청 횟수 계산 |
| `fixed_window` | 고정된 시간 간격으로 요청을 계산합니다 |

### 미리 설정

```python
# N requests per second
config = RateLimiterConfig.per_second(rate=100, burst=150)

# N requests per minute
config = RateLimiterConfig.per_minute(rate=1000, burst=1200)

# N requests per hour
config = RateLimiterConfig.per_hour(rate=10000, burst=12000)
```

### 속성

```python
config = RateLimiterConfig(rate=100, burst_size=None)

# Get effective burst size (defaults to rate if not set)
burst = config.effective_burst_size  # Returns 100
```

## 결합 된 무늬

`ResilienceBuilder`을 사용하여 여러 패턴을 결합하십시오.

```python
from truthound.common.resilience import (
    ResilienceBuilder,
    CircuitBreakerConfig,
    RetryConfig,
    BulkheadConfig,
    RateLimiterConfig,
)

wrapper = (
    ResilienceBuilder("my-service")
    .with_circuit_breaker(CircuitBreakerConfig.for_external_api())
    .with_retry(RetryConfig.exponential())
    .with_bulkhead(BulkheadConfig.medium())
    .with_rate_limit(RateLimiterConfig.per_second(100))
    .build()
)

# Execute with all resilience patterns
result = wrapper.execute(my_function, args)

# Or use as decorator
@wrapper
def risky_operation():
    return external_service.call()
```

### 패턴 실행 순서

결합 할 때, 패턴은이 순서로 적용됩니다 (외부에서 내부까지).

1. **속도 제한기** - 요청 비율을 제어합니다
2. **벌크헤드** - 동시 실행 제한
3. **서킷 브레이커** - 실패를 감시하고 회로를 엽니다
4. **재시도** - 실패한 작업을 다시 시도

```
Request → Rate Limiter → Bulkhead → Circuit Breaker → Retry → Actual Call
```

## 사례 예 사용

### 데이터베이스 연결

```python
db_config = (
    ResilienceBuilder("database")
    .with_circuit_breaker(CircuitBreakerConfig.for_database())
    .with_retry(RetryConfig(
        max_attempts=3,
        base_delay=0.5,
        retryable_exceptions=(ConnectionError, TimeoutError),
    ))
    .with_bulkhead(BulkheadConfig.for_database())
    .build()
)
```

### 외부 API

```python
api_config = (
    ResilienceBuilder("external-api")
    .with_circuit_breaker(CircuitBreakerConfig.for_external_api())
    .with_retry(RetryConfig.exponential())
    .with_rate_limit(RateLimiterConfig.per_second(100))
    .build()
)
```

### 메시지 큐 소비자

```python
queue_config = (
    ResilienceBuilder("message-queue")
    .with_circuit_breaker(CircuitBreakerConfig.lenient())
    .with_retry(RetryConfig.persistent())
    .with_bulkhead(BulkheadConfig(max_concurrent=50, max_wait_time=10.0))
    .build()
)
```

## 검증 파이프라인 통합(VE-5)

`ValidationResiliencePolicy`은 위의 복원력 패턴과 함께 Truthound의 검증 엔진을 연결해 주며, 검증당 회로 차단기와 재시도 로직을 제공합니다.

### ValidationResiliencePolicy

```python
from truthound.validators.resilience_bridge import (
    ValidationResiliencePolicy,
    create_default_policy,
    create_strict_policy,
)

# Default: lenient circuit breaker (10 failures to open, 15s timeout)
policy = create_default_policy(max_retries=2)

# Strict: no retries, aggressive circuit breaker
policy = create_strict_policy()

# Custom policy
from truthound.common.resilience import CircuitBreakerConfig

policy = ValidationResiliencePolicy(
    circuit_breaker_config=CircuitBreakerConfig(
        failure_threshold=5,
        success_threshold=2,
        timeout_seconds=30.0,
    ),
    max_retries=3,
    on_retry=lambda attempt, exc, delay: logger.warning(
        f"Retry {attempt} after {delay:.1f}s: {exc}"
    ),
)
```

### 실행 흐름

```
policy.execute(validator, lf)
    │
    ├── Circuit breaker check → OPEN? → return SKIPPED result
    │
    ├── _validate_safe(validator, lf, max_retries=policy.max_retries)
    │       │
    │       ├── Attempt 1 → success? → record success → return
    │       ├── Attempt 2 → exponential backoff (0.1s × 2^n, cap 5s)
    │       └── Attempt N → max_retries exceeded → record failure
    │
    └── Circuit breaker update → failure count → maybe OPEN
```

### Per-Validator 회로 상태

각 검증자는 자체 회로 차단기 인스턴스를 받습니다.

```python
# Check circuit state for a specific validator
state = policy.get_circuit_state("null_check")  # "CLOSED" | "OPEN" | "HALF_OPEN"

# Reset a specific validator's circuit
policy.reset("null_check")

# Reset all circuits
policy.reset()
```

### 예외 분류

`ExceptionInfo.from_exception()` 팩토리은 자동으로 예외를 분류합니다.

| 분류 | 재시도 가능 | 예외 유형 |
|----------|-----------|----------------|
| `transient` | 예 | `TimeoutError`, `ConnectionError`, `OSError`, `ValidationTimeoutError` |
| `configuration` | 아니요 | `ValueError`, `TypeError`, `KeyError`, `ColumnNotFoundError` |
| `data` | 아니요 | Polars `ComputeError`, `SchemaError` |
| `permanent` | 아니요 | 다른 모든 예외 |

논리를 다시 시도하면 `transient` 카테고리 예외만 다시 시도합니다.

### th.check()과의 통합

`th.check()`의 `catch_exceptions` 및 `max_retries` 매개변수는 모든 실행 경로에 전달됩니다.

```python
import truthound as th

# All validators wrapped with exception isolation and retry
run = th.check(
    "data.csv",
    catch_exceptions=True,   # Default: True
    max_retries=3,            # Retry transient errors
)

# Access execution issues captured on the ValidationRunResult
if run.execution_issues:
    print(f"Exceptions: {len(run.execution_issues)}")
    categories: dict[str, int] = {}
    for execution_issue in run.execution_issues:
        category = execution_issue.failure_category or "unknown"
        categories[category] = categories.get(category, 0) + 1
    print(f"By category: {categories}")
```

---

## 검사

모든 구성 클래스는 초기화 시 매개변수를 검증합니다.

```python
# Raises ValueError: failure_threshold must be positive
CircuitBreakerConfig(failure_threshold=0)

# Raises ValueError: max_attempts must be at least 1
RetryConfig(max_attempts=0)

# Raises ValueError: max_concurrent must be positive
BulkheadConfig(max_concurrent=0)

# Raises ValueError: algorithm must be one of {'token_bucket', 'sliding_window', 'fixed_window'}
RateLimiterConfig(algorithm="invalid")
```
