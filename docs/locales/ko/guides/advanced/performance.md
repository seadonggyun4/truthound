# 공연안내

이 문서는 Truthound에 대한 포괄적인 성능 특성, 벤치마크 및 최적화 지침을 제공합니다.

---

## 목차

1. [성능 개요](#1-performance-overview)
2. [시간 복잡도 분석](#2-time-complexity-analysis)
3. [메모리 복잡성 분석](#3-memory-complexity-analysis)
4. [벤치마크](#4-benchmarks)
5. [최적화 전략](#5-optimization-strategies)
6. [대용량 데이터셋 처리](#6-large-dataset-handling)
7. [스트리밍 검증](#7-streaming-validation)
8. [권장 사항](#8-best-practices)
9. [내부 성능 최적화](#9-internal-performance-optimizations)

---

## 1. 성능 개요 <span id="1-performance-overview"></span>

### 디자인 철학

Truthound은 Polars에 내장되어 있습니다.
- **지연 평가**: 실행 전에 쿼리 계획이 최적화됨
- **열상 저장소**: 분석 작업을 위한 효율적인 메모리 레이아웃
- **SIMD 운영**: 최신 CPU를 위한 벡터화된 처리
- **멀티스레딩**: CPU 코어에서 병렬 실행

### 핵심 성능 특성

| 가로 | 설명 |
|--------|-------------|
| **데이터 형식** | Polars LazyFrame (게으른 평가) |
| **처리 중** | 컬럼, 벡터화된 연산 |
| **병렬** | 기본적으로 멀티 스레드 |
| **메모리** | 효율적인 컬럼 메모리 레이아웃 |
| **I/O** | 대용량 파일에 대한 스트리밍 지원 |

---

## 2. 시간 복잡도 분석 <span id="2-time-complexity-analysis"></span>

### 검증기 카테고리

#### O(n) - 선형 복잡성

대부분의 검증기는 행 수에 대해 선형 시간으로 작동합니다.

| 검증기 종류 | 시간 복잡도 | 참고 |
|----------------|-----------------|-------|
| 결측값 검사 | O(n) | 단일 열 스캔 |
| 범위 검증 | O(n) | 단일 열 스캔 |
| 패턴 매칭 | O(n * m) | n 행, m 패턴 길이 |
| 유형 확인 | O(n) | 단일 열 스캔 |
| 완전성 | O(n) | 통합 운영 |

#### O(n log n) - 선형화 복잡성

분류 또는 주문이 필요한 검증자:

| 검증기 종류 | 시간 복잡도 | 참고 |
|----------------|-----------------|-------|
| 고유성 | O(n 로그 n) | 해시 기반 중복 제거 |
| 백분위 | O(n 로그 n) | 부분 정렬 |
| 중앙값 | O(n 로그 n) | 부분 정렬 |
| 시계열 주문 | O(n 로그 n) | 정렬 필요 |

#### O(n * m) - 멀티 컬럼 작동

교차 열 또는 교차 테이블 검증자:

| 검증기 종류 | 시간 복잡도 | 참고 |
|----------------|-----------------|-------|
| 외래 키 | O(n + m) | n 자식 행, m 부모 행 |
| 열 비교 | O(n * k) | n 행, k 열 |
| 다 란 본 | O(n * k) | n 행, k 열 |

#### O(n^2) - 사분면 복잡성 (피한다)

이 연산은 이차 복잡도를 피하기 위해 샘플링을 사용합니다.

| 검증기 종류 | 네이티브 복잡성 | 샘플링과 |
|----------------|-------------------|---------------|
| 쌍방향 상관 관계 | O(n^2) | O(sample_size * k) |
| 중복 감지 | O(n^2) | O(n log n) 해시를 사용하는 |
| 이상 탐지 | O(n^2) | O(n * sample_size) |

### 통계적 검증자

| 검증기 | 시간 복잡도 | 우주 복잡성 |
|-----------|-----------------|------------------|
| KS 테스트 (유도) | O(n 로그 n) | O(n) |
| 카이제곱 | O(n + k) | O(k) 카테고리 |
| PSI | O(n + b) | O (b) 버킷 |
| IQR 이상치 | O(n) | O(1) |
| Z 점수 | O(n) | O(1) |
| 고립 숲 | O(n * t * 로그) | O(t * s) |

위치:
- n = 행 수
- k = 카테고리/컬럼 수
- b = 버킷 수
- T = 나무의 숫자
- s = 트리 당 샘플 크기

---

## 3. 메모리 복잡도 분석 <span id="3-memory-complexity-analysis"></span>

### 기본 메모리 사용량

| 구성 요소 | 메모리 사용량 | 참고 |
|-----------|--------------|-------|
| LazyFrame 참조 | O(1) | 메타데이터만 |
| 수집 DataFrame | O(n * k * w) | n 행, k 열, w 바이트/값 |
| 검사 문제 | O(i) | I = 문제의 숫자 |

### 검증자 메모리 패턴

#### 낮은 메모리 검증기(스트리밍 호환)

| 검증기 | 메모리 사용량 | 참고 |
|-----------|--------------|-------|
| 결측값 검사 | O(1) | 집계 결과만 |
| 범위 체크 | O(1) | 최소/최대 추적 |
| 행 수 | O(1) | 카운터만 |
| 유형 확인 | O(k) | k 구분되는 타입 |

#### 중간 메모리 검증기

| 검증기 | 메모리 사용량 | 참고 |
|-----------|--------------|-------|
| 고유성 | O(d) | d = 구별되는 값 |
| 패턴 매치 | O(m) | m = 패턴 길이 |
| 값 세트 | O(s) | S = 허용된 값 |
| 통계 | O(k) | K = 통계적 조치 |

#### 높은 메모리 검증자

| 검증기 | 메모리 사용량 | 참고 |
|-----------|--------------|-------|
| 이상 탐지 | O(n * f) | n 샘플, f 기능 |
| 상관 행렬 | O(k^2) | k 열 |
| 크로스테이블 조인 | O (분 (n, m)) | 반대로 결합 결과 |
| 프로파일링 | O(n * k) | 전체 데이터 스캔 |

### 메모리 최적화 기능

```python
# Sample-based validation for large datasets
from truthound.validators.referential import ForeignKeyValidator

validator = ForeignKeyValidator(
    child_table="orders",
    child_columns=["customer_id"],
    parent_table="customers",
    parent_columns=["id"],
    sample_size=100_000,  # Validate on 100k sample
    sample_seed=42,       # Reproducible results
)
```

---

## 4. 벤치마크 <span id="4-benchmarks"></span>

### 중요 사항

이 섹션의 벤치마크 값은 Polars 기반 작업의 예상 동작을 기반으로 한 예시적인 예입니다. 실제 성능은 다음 사항에 따라 다릅니다.

- 하드웨어 사양(CPU, RAM, 스토리지)
- 데이터 특성(열 유형, 카디널리티, null 비율)
- Polars 버전 및 구성
- 운영 체제 및 Python 버전

**사용자들은 자신의 벤치마크를 실행해야 합니다.**은 특정 환경과 워크로드에 대한 기준 성능을 설정합니다.

### CLI로 벤치마크 실행

Truthound은 성능 측정을 위한 내장 벤치마크 CLI를 제공합니다.

```bash
# Quick benchmark (~5 seconds)
truthound benchmark run --suite quick

# CI/CD optimized benchmark (~15 seconds)
truthound benchmark run --suite ci

# Full benchmark suite (~30 seconds)
truthound benchmark run --suite full

# Single operation benchmark
truthound benchmark run profile --size medium --iterations 5
```

**벤치마크 스위트:**

| 검증 스위트 | 예상 시간 | 데이터 크기 | 사용 사례 |
|-------|---------------|-----------|----------|
| `quick` | ~5 초 | 1K 행 | 개발 피드백 |
| `ci` | ~15 초 | 10K 행 | CI/CD 파이프라인 |
| `full` | ~30 초 | 10K 행 | 종합적인 테스트 |

자세한 CLI 옵션은 [벤치마크 명령 참조](../../cli/benchmark/index.md)을 참조하십시오.

### 사용자 지정 벤치마크 실행

```python
import time
import polars as pl
from truthound.validators.completeness import NullValidator

# Load your data
lf = pl.scan_parquet("your_data.parquet")
row_count = lf.select(pl.count()).collect().item()

# Benchmark a validator
validator = NullValidator(column="your_column")
start = time.perf_counter()
issues = validator.validate(lf)
duration = time.perf_counter() - start

print(f"Rows: {row_count:,}")
print(f"Duration: {duration:.3f}s")
print(f"Throughput: {row_count / duration / 1_000_000:.2f}M rows/s")
```

### 성능 특성

다음은 일반적인 성능 특성에 대한 설명이며, 특정 벤치마크가 아닙니다.

| 작동 유형 | 복잡성 | 참고 |
|----------------|------------|-------|
| 영/범위 검사 | O(n) | 선형 스캔, 고효율 |
| 고유성 검사 | O(n 로그 n) | 해시 기반 중복 제거 |
| 크로스 테이블 조인 | O(n + m) | 조인 전략에 따라 다름 |
| 스트리밍 검증 | O(n) | 청크로 바운스된 메모리 |
| ML 기반 탐지 | O (n * 특징) | 알고리즘에 따라 다름 |

---

## 5. 최적화 전략 <span id="5-optimization-strategies"></span>

### 5.1 평가

```python
import polars as pl
from truthound.validators.completeness import NullValidator

# Use LazyFrame for deferred execution
lf = pl.scan_parquet("large_file.parquet")

# Validator adds operations to query plan
validator = NullValidator(column="customer_id")

# Execution happens only when needed
issues = validator.validate(lf)
```

### 5.2 필요한 열만 선택하기

```python
# Only load required columns
lf = pl.scan_parquet(
    "large_file.parquet",
    columns=["customer_id", "order_date", "amount"]  # Explicit selection
)
```

### 5.3 프레디트 푸시다운

```python
# Filter early in the pipeline
lf = pl.scan_parquet("orders.parquet").filter(
    pl.col("order_date") >= "2024-01-01"
)

# Validation runs on filtered data
issues = validator.validate(lf)
```

### 5.4 샘플 기반 검증

```python
from truthound.validators.referential import ForeignKeyValidator

# For large datasets, use sampling
validator = ForeignKeyValidator(
    child_table="transactions",
    child_columns=["account_id"],
    parent_table="accounts",
    parent_columns=["id"],
    sample_size=100_000,  # Validate representative sample
    sample_seed=42,       # Reproducibility
)

# Results include estimated total violations
issues = validator.validate(transactions_lf)
# Output: "Found 523 violations in sample of 100,000 rows (0.52%).
#          Estimated 52,300 total violations in 10,000,000 rows."
```

### 5.5 병렬 실행

Truthound은 종속성을 자동으로 처리하는 내장 DAG 기반 병렬 실행을 제공합니다.

```python
import truthound as th

# Simple parallel execution via API
report = th.check("data.csv", parallel=True)

# With custom worker count
report = th.check("data.csv", parallel=True, max_workers=8)
```

고급 제어:

```python
from truthound.validators.optimization import (
    ValidatorDAG,
    ParallelExecutionStrategy,
    AdaptiveExecutionStrategy,
)

# Build execution plan
dag = ValidatorDAG()
dag.add_validators([
    NullValidator(column="id"),
    RangeValidator(column="amount", min_value=0),
    PatternValidator(column="email", pattern=r"^[\w.-]+@[\w.-]+\.\w+$"),
])

plan = dag.build_execution_plan()

# Execute with parallel strategy
strategy = ParallelExecutionStrategy(max_workers=4)
result = plan.execute(lf, strategy)

print(f"Total issues: {len(result.all_issues)}")
print(f"Execution time: {result.total_duration_ms:.2f}ms")
```

수동 병렬 실행(레거시 접근):

```python
from concurrent.futures import ThreadPoolExecutor
from truthound.validators import NullValidator, RangeValidator, PatternValidator

validators = [
    NullValidator(column="id"),
    RangeValidator(column="amount", min_value=0),
    PatternValidator(column="email", pattern=r"^[\w.-]+@[\w.-]+\.\w+$"),
]

def run_validator(v, lf):
    return v.validate(lf)

with ThreadPoolExecutor(max_workers=4) as executor:
    futures = [executor.submit(run_validator, v, lf) for v in validators]
    all_issues = [f.result() for f in futures]
```

### 5.6 기업 규모 샘플링

100M+ 행 데이터 세트의 경우 엔터프라이즈 샘플링 전략을 사용합니다.

```python
from truthound.profiler.enterprise_sampling import (
    EnterpriseScaleSampler,
    EnterpriseScaleConfig,
    MemoryBudgetConfig,
)

# Configure for large dataset
config = EnterpriseScaleConfig(
    target_rows=100_000,
    memory_budget=MemoryBudgetConfig(max_memory_mb=512),
    time_budget_seconds=60.0,
)

sampler = EnterpriseScaleSampler(config)

# Auto-select best strategy based on data size
result = sampler.sample(lf)

# Or specify strategy explicitly
result = sampler.sample(lf, strategy="block")       # For 10M-100M rows
result = sampler.sample(lf, strategy="multi_stage") # For 100M+ rows
```

사용 가능한 전략:

| 전략 | 권장 용도 | 메모리 | 속도 |
|----------|----------|--------|-------|
| `block` | 1,000만~1억 행 | O(1) | 빠른 |
| `multi_stage` | 1억~10억 행 | O(1) | 중간 |
| `column_aware` | 혼합 열 종류 | O(1) | 중간 |
| `progressive` | 알 수 없는 분포 | O(1) | 적응형 |

---

## 6. 대규모 데이터셋 처리 <span id="6-large-dataset-handling"></span>

### 6.1 메모리 효율적인 처리

```python
from truthound.validators.streaming import (
    stream_validate,
    stream_validate_many,
    ParquetStreamingSource,
)

# Single validator streaming
validator = NullValidator(column="customer_id")
issues = stream_validate(
    validator,
    "huge_file.parquet",
    chunk_size=100_000,
)

# Multiple validators in single pass
validators = [
    NullValidator(column="customer_id"),
    RangeValidator(column="amount", min_value=0, max_value=1_000_000),
]
results = stream_validate_many(
    validators,
    "huge_file.parquet",
    chunk_size=100_000,
)
```

### 6.2 스케일에서의 교차 테이블 검증

```python
from truthound.validators.referential import ForeignKeyValidator

# For billion-row tables, use sampling
validator = ForeignKeyValidator(
    child_table="events",
    child_columns=["user_id"],
    parent_table="users",
    parent_columns=["id"],
    sample_size=500_000,   # 500K sample from child table
    sample_seed=42,
)

# Parent table keys are loaded in full (usually smaller)
# Child table is sampled for memory efficiency
validator.register_table("events", events_lf)
validator.register_table("users", users_lf)
issues = validator.validate(events_lf)
```

### 6.3 분할된 데이터 처리

```python
import polars as pl
from pathlib import Path

# Process partitioned data efficiently
partition_dir = Path("data/events/")
all_issues = []

for partition_file in partition_dir.glob("year=*/month=*/*.parquet"):
    lf = pl.scan_parquet(partition_file)
    issues = validator.validate(lf)
    all_issues.extend(issues)
```

---

## 7. 스트리밍 검증 <span id="7-streaming-validation"></span>

### 7.1 기본 스트리밍

```python
from truthound.validators.streaming import (
    ParquetStreamingSource,
    CSVStreamingSource,
    StreamingValidatorAdapter,
)

# Wrap any validator for streaming
adapter = StreamingValidatorAdapter(
    NullValidator(column="id"),
    chunk_size=100_000,
)

# Stream through file
issues = adapter.validate_streaming("huge_file.parquet")
```

### 7.2 진행 모니터링

```python
def progress_callback(chunk_idx: int, total_chunks: int):
    pct = (chunk_idx + 1) / total_chunks * 100 if total_chunks > 0 else 0
    print(f"Processing chunk {chunk_idx + 1}/{total_chunks} ({pct:.1f}%)")

issues = adapter.validate_streaming(
    "huge_file.parquet",
    on_chunk=progress_callback,
)
```

### 7.3 초기 종료

```python
# Use iterator for early termination on critical issues
for chunk_idx, chunk_issues in adapter.validate_streaming_iter("data.parquet"):
    critical_issues = [i for i in chunk_issues if i.severity == "critical"]
    if len(critical_issues) > 100:
        print(f"Too many critical issues at chunk {chunk_idx}, stopping.")
        break
```

### 7.4 사용자 정의 누산기

```python
from truthound.validators.streaming import (
    StreamingAccumulator,
    CountingAccumulator,
    SamplingAccumulator,
)

# Count issues across chunks
counting_acc = CountingAccumulator()

# Keep sample of issues (max 100)
sampling_acc = SamplingAccumulator(max_samples=100)

issues = adapter.validate_streaming(
    "data.parquet",
    accumulator=sampling_acc,  # Only keep 100 sample issues
)
```

---

## 8. 모범 사례 <span id="8-best-practices"></span>

### 8.1 데이터 로드

| 연습 | 추천 |
|----------|----------------|
| 파일 형식 | 대용량 파일의 경우 CSV보다 Parquet 선호 |
| 열 선택 | 유효성 검사에 필요한 로드 열만 |
| 필터링 | LazyFrame을 사용하여 초기 필터 적용 |
| 스트리밍 | 파일 스트리밍 사용 > 10GB |

### 8.2 검증자 선택

| 시나리오 | 추천 |
|----------|----------------|
| 간단한 검사 | 특정 검증기 사용(Null, Range) |
| 복잡한 규칙 | QueryValidator SQL 사용 |
| 큰 테이블 | 교차 테이블 검증기에 샘플링 활성화 |
| 실시간 | 스트리밍 검증기 사용 |

### 8.3 메모리 관리

| 연습 | 추천 |
|----------|----------------|
| LazyFrame | 항상 LazyFrame을 선호하십시오. DataFrame |
| 청크 크기 | 스트리밍을 위한 청크 당 100K 행 |
| 표본 크기 | 교차 테이블 검증을 위한 100K-500K |
| 프로파일링 | > 1M 행에 대한 샘플 기반 프로파일링 사용 |

### 8.4 성능 모니터링

```python
import time
from truthound.validators.base import ValidationIssue

class TimedValidator:
    """Wrapper to measure validator performance."""

    def __init__(self, validator):
        self.validator = validator
        self.last_duration = 0.0

    def validate(self, lf):
        start = time.perf_counter()
        issues = self.validator.validate(lf)
        self.last_duration = time.perf_counter() - start
        return issues

    def get_stats(self) -> dict:
        return {
            "validator": self.validator.name,
            "duration_ms": self.last_duration * 1000,
        }
```

### 8.5 SQL 쿼리 보안

```python
from truthound.validators.query import QueryValidator

# SQL queries are validated for security by default
validator = QueryValidator(
    query="SELECT * FROM data WHERE amount > 1000",
    validate_sql=True,          # Enable SQL injection protection
    allowed_tables=["data"],     # Whitelist allowed tables
)

# Dangerous patterns are blocked:
# - DDL statements (CREATE, DROP, ALTER)
# - DCL statements (GRANT, REVOKE)
# - Multiple statements (;SELECT...)
# - SQL injection patterns (UNION ALL SELECT)
```

---

## 9. 내부 성능 최적화 <span id="9-internal-performance-optimizations"></span>

Truthound에는 여러 성능 최적화가 있습니다. 다만 일부는 기본 공개 경로에 항상 적용되고, 일부는 명시적으로 사용하는 유틸리티이거나 조건을 만족하는 검증기에만 적용됩니다.

<!--
FACT-CHECK LOCK, 2026-07-01:
Do not describe ExpressionBatchExecutor or SharedMetricStore as automatically
used by every default th.check() run. ValidationRuntime._execute_sequential()
calls _validate_safe() per validator on the default local path.
-->

### 9.1 식 기반 검증자 아키텍처

표현식 기반 실행을 지원하는 검증기는 `ExpressionBatchExecutor`를 통해 실행할 때 단일 `collect()` 호출로 배치될 수 있습니다. 기본 로컬 `th.check()` 순차 경로가 모든 suite를 이 executor로 자동 라우팅하지는 않습니다.

**구현**: `src/truthound/validators/base.py`

| 구성 요소 | 설명 |
|-----------|-------------|
| `ValidationExpressionSpec` | 검증 표현 사양 정의 (열, 유형, count_expr, non_null_expr) |
| `ExpressionValidatorMixin` | 단일 검증자 표현식 기반 실행을 위한 믹스인 |
| `ExpressionBatchExecutor` | 여러 검증자를 단일 collect()로 일괄 처리 |

```python
from truthound.validators.base import ExpressionBatchExecutor
from truthound.validators.completeness.null import NullValidator
from truthound.validators.distribution.range import RangeValidator

# Batch execution utility (single collect for eligible expression validators)
executor = ExpressionBatchExecutor()
executor.add_validator(NullValidator())
executor.add_validator(RangeValidator(min_value=0))
all_issues = executor.execute(lf)
```

**지원되는 검증기**:
- `NullValidator`, `NotNullValidator`, `CompletenessRatioValidator` (완전성)
- `BetweenValidator`, `RangeValidator`, `PositiveValidator`, `NonNegativeValidator` (범위)

### 9.2 게으른 로드 검증자 레지스트리

검증기 레지스트리는 시작 시간을 최소화하기 위해 지연 로딩을 사용합니다.

**구현**: `src/truthound/validators/_lazy.py`

```python
# Fact-check lock, 2026-07-01:
# - 302 lazy-loadable symbols are mapped to modules.
# - 266 mapped symbols end with "Validator".
# - registry.list_all() returns 263 registered built-in validators.
VALIDATOR_IMPORT_MAP: dict[str, str] = {
    "NullValidator": "truthound.validators.completeness.null",
    "BetweenValidator": "truthound.validators.distribution.range",
    # ... lazy-loadable validator and helper symbols
}

# Category-based lazy loading
CATEGORY_MODULES: dict[str, str] = {
    "completeness": "truthound.validators.completeness",
    "distribution": "truthound.validators.distribution",
# ... 21 runtime categories
}
```

**메트릭스 추적**: `ValidatorImportMetrics` 클래스는 가져오기 성공/실패 횟수와 타이밍을 추적합니다.

### 9.3 xxhash 캐시 최적화

캐시 지문은 ~10배 빠른 해싱에 사용할 수 있을 때 xxhash를 사용합니다.

**구현**: `src/truthound/cache.py`

```python
try:
    import xxhash
    _HAS_XXHASH = True
except ImportError:
    _HAS_XXHASH = False

def _fast_hash(content: str) -> str:
    if _HAS_XXHASH:
        return xxhash.xxh64(content.encode()).hexdigest()[:16]
    return hashlib.sha256(content.encode()).hexdigest()[:16]
```

활성화하려면: `pip install xxhash`

### 9.4 네이티브 Polars 표현식 (No map_elements)

모든 마스킹 작업은 Python 콜백 대신 네이티브 Polars 표현식을 사용합니다.

**구현**: `src/truthound/maskers.py`

| 함수 | 최적화 |
|----------|-------------|
| `_apply_redact()` | `pl.when/then/otherwise` 체인, `str.replace_all()` |
| `_apply_hash()` | Polars 기본 `hash()` (내부 xxhash3) |
| `_apply_fake()` | 해시 기반 결정론적 생성 |

```python
# Hash masking - no Python callbacks
def _apply_hash(df: pl.DataFrame, col: str) -> pl.DataFrame:
    c = pl.col(col)
    hashed = c.hash().cast(pl.String).str.slice(0, 16)
    return df.with_columns(
        pl.when(c.is_null()).then(pl.lit(None)).otherwise(hashed).alias(col)
    )
```

**스트리밍 모드**: 대용량 데이터 세트 (> 1M 행)는 스트리밍 엔진을 사용합니다.
```python
df = lf.collect(engine="streaming")
```

### 9.5 힙 기반 보고서 정렬

유효성 검사 보고서는 O(1) 가장 심각한 문제에 대한 힙 기반 정렬을 사용합니다.

**구현**: `src/truthound/report.py`

```python
_SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}

def add_issue(self, issue: ValidationIssue) -> None:
    self.issues.append(issue)
    heapq.heappush(
        self._issues_heap,
        (_SEVERITY_ORDER[issue.severity], self._heap_counter, issue),
    )

def add_issues(self, issues: Iterable[ValidationIssue]) -> None:
    for issue in issues:
        self.issues.append(issue)
        self._issues_heap.append(...)
        self._heap_counter += 1
    heapq.heapify(self._issues_heap)  # Single heapify after batch
```

### 9.6 일괄 통계 수집

스키마 학습은 단일 `select()` 통화에서 모든 통계를 수집합니다.

**구현**: `src/truthound/schema.py`

```python
# Single select() for null_count, n_unique, etc.
stats_exprs = [
    pl.col(col).null_count().alias(f"{col}_null_count"),
    pl.col(col).n_unique().alias(f"{col}_n_unique"),
    # ...
]
stats = lf.select(stats_exprs).collect()
```

### 9.7 최적화 요약

| 최적화 | 위치 | 효과 |
|-------------|----------|--------|
| 표현 일괄 실행기 | `validators/base.py` | 적격 검증자를 위한 일괄 처리 유틸리티 옵션 |
| 게으른 로드 레지스트리 | `validators/_lazy.py` | 302 lazy-loadable symbols, 266 `*Validator` 기호, 263 등록 된 내장 검증기 |
| xxhash 캐시 | `cache.py` | ~10x 더 빠른 지문 |
| 천연 Polars 마스킹 | `maskers.py` | 제거 map_elements |
| 힙 기반 정렬 | `report.py` | O(1) 심각도 접근 |
| 일괄 통계 | `schema.py` | 통계에 대한 단일 선택() |
| 벡터화된 검증 | `validators/distribution/range.py` | 벡터화된 범위 검사 |
| 스트리밍 모드 | `maskers.py` | 대용량 데이터 스트리밍 |

---

## 관련 문서

- [아키텍처 개요](../../concepts/architecture.md) - 시스템 설계
- [검증기 가이드](../validators.md) - 검증기 작성 및 마이그레이션 지침
- [스트리밍 검증](../../concepts/advanced.md#streaming-sources) - 스트리밍 세부 정보
- [데이터 소스](../datasources.md) - 데이터 소스 최적화
