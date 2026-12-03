# 엔터프라이즈 샘플링 가이드

이 가이드는 1억~수십억 행의 데이터셋을 다루는 Truthound의 대규모 표본 추출 기능을 설명합니다.

---

## 개요

Truthound은 엔터프라이즈급 데이터 처리를 위해 설계된 특수 샘플링 전략을 제공합니다.

- **O(1) 메모리 풋프린트**: 상수 메모리로 모든 데이터 세트 크기 처리
- **병렬 처리**: 작업 훔치기로 멀티 스레드 블록 처리
- **확률적 데이터 구조**: HyperLogLog의 조사 분 밑그림, 꽃 여과기
- **통계적 보증**: 신뢰 수준과 오차 범위를 설정할 수 있음
- **시간/기억 예산 인식**: 리소스 제약 조건에 대한 자동 적응

---

## 빠른 시작

```python
from truthound.profiler.enterprise_sampling import (
    EnterpriseScaleSampler,
    EnterpriseScaleConfig,
    sample_large_dataset,
)

# Quick sampling with defaults
result = sample_large_dataset(lf, target_rows=100_000)
print(f"Sampled {result.metrics.sample_size:,} rows")
print(f"Strategy: {result.metrics.strategy_used}")

# Advanced configuration
config = EnterpriseScaleConfig(
    target_rows=100_000,
    time_budget_seconds=60.0,
    quality=SamplingQuality.HIGH,
)
sampler = EnterpriseScaleSampler(config)
result = sampler.sample(lf)
```

---

## 크기 분류

| 분류 | 행 수 | 기본 전략 | 일반적인 사용 사례 |
|----------|-----------|------------------|------------------|
| SMALL | < 1M | 샘플링 없음 | 빠른 분석 |
| MEDIUM | 1M - 10M | 열 인식 | 일일 보고서 |
| LARGE | 10M - 100M | 블록 샘플링 | 데이터 웨어하우스 |
| XLARGE | 100M - 1B | 다단계 | 엔터프라이즈 분석 |
| XXLARGE | > 1B | 스케치 + 다단계 | 빅 데이터 플랫폼 |

```python
from truthound.profiler.enterprise_sampling import classify_dataset_scale

scale = classify_dataset_scale(500_000_000)  # Returns ScaleCategory.XLARGE
```

---

## 샘플링 전략

### 1. 블록 샘플링

데이터를 각 블록의 고정 크기 블록과 샘플로 비례하여 분할합니다. 데이터 세트 전체에서 커버리지를 보장합니다.

```python
from truthound.profiler.enterprise_sampling import BlockSamplingStrategy

config = EnterpriseScaleConfig(
    target_rows=100_000,
    block_size=1_000_000,  # 1M rows per block (0 = auto)
)
strategy = BlockSamplingStrategy(config)
result = strategy.sample(lf, base_config)

# Access block-specific metrics
print(f"Blocks processed: {result.metrics.blocks_processed}")
print(f"Time per block: {result.metrics.time_per_block_ms:.1f}ms")
```

**권장 용도**: 자료의 맞은편에 적용이 중요할 때, Datasets 10M-100M 줄

### 2. 다 단계 표본 추출

여러 단계에서 데이터를 점진적으로 줄이는 계층적 샘플링. 수십억 행 데이터 세트에 이상적입니다.

```python
from truthound.profiler.enterprise_sampling import MultiStageSamplingStrategy

strategy = MultiStageSamplingStrategy(
    config,
    num_stages=3,  # 3 progressive reduction stages
)
result = strategy.sample(lf, base_config)
print(f"Strategy: {result.metrics.strategy_used}")  # "multi_stage(3)"
```

**감소 공식**: 각 단계가 `(total_rows / target)^(1/stages)`만큼 감소

**권장 용도**: 빠른 견적이 수락가능한 경우, 데이터 세트 > 100M 줄

### 3. 컬럼 인식 샘플링

열 유형을 분석하고 복잡성에 따라 샘플 크기를 조정합니다.
- 문자열: 2.0x 샘플 승수 (높은 카디널리티)
- 카테고리: 0.5배 승수 (낮은 카디널리티)
- 복잡한 유형(목록/구조): 3.0x multiplier
- 숫자: 1.0x 기준선

```python
from truthound.profiler.enterprise_sampling import ColumnAwareSamplingStrategy

strategy = ColumnAwareSamplingStrategy(config)
result = strategy.sample(lf, base_config)
```

**권장 용도**: 정확도가 열에 따라 다를 때 혼합 열 유형이 있는 데이터 세트

### 4. 진보적인 표본 추출

수렴할 때까지 반복적으로 샘플 크기를 늘립니다.

```python
from truthound.profiler.enterprise_sampling import ProgressiveSamplingStrategy

strategy = ProgressiveSamplingStrategy(
    config,
    convergence_threshold=0.01,  # Stop when estimates stabilize within 1%
    max_stages=5,
)
result = strategy.sample(lf, base_config)
```

**권장 용도**: 빠른 추정이 필요한 탐색적 분석

---

## 병렬 블록 처리

최대 처리량을 위해 구성 가능한 동시성으로 병렬 블록 샘플러를 사용하십시오.

```python
from truthound.profiler.parallel_sampling import (
    ParallelBlockSampler,
    ParallelSamplingConfig,
    sample_parallel,
)

# Quick parallel sampling
result = sample_parallel(lf, target_rows=100_000, max_workers=4)

# Advanced configuration
config = ParallelSamplingConfig(
    target_rows=100_000,
    max_workers=4,  # 0 = auto (CPU count)
    enable_work_stealing=True,  # Dynamic load balancing
    backpressure_threshold=0.75,  # GC trigger threshold
    chunk_timeout_seconds=30.0,  # Per-block timeout
)
sampler = ParallelBlockSampler(config)
result = sampler.sample(lf)

# Access parallel metrics
print(f"Workers used: {result.metrics.workers_used}")
print(f"Parallel speedup: {result.metrics.parallel_speedup:.2f}x")
print(f"Worker utilization: {result.metrics.worker_utilization:.1%}")
```

### 일 을 훔치는 일

블록 처리 시간이 다를 때 더 나은 부하 분산을 위해 작업 훔칠 수 있습니다.

```python
config = ParallelSamplingConfig(
    target_rows=100_000,
    max_workers=8,
    enable_work_stealing=True,
    scheduling_policy=SchedulingPolicy.WORK_STEALING,
)
```

### 메모리 인식 스케줄링

병렬 샘플러는 메모리를 자동으로 모니터링하고 백프레셔를 적용합니다.

```python
config = ParallelSamplingConfig(
    target_rows=100_000,
    memory_budget=MemoryBudgetConfig(
        max_memory_mb=2048,
        gc_threshold_mb=1536,
        backpressure_enabled=True,
    ),
    backpressure_threshold=0.75,
)
```

---

## 확률적 데이터 구조

10B+ 행 데이터 집합의 경우 O(1) 메모리 집계에 확률적 스케치를 사용합니다.

### HyperLogLog (카드네임 추정)

정밀도를 지정해 고유값 개수를 추정합니다.

```python
from truthound.profiler.sketches import HyperLogLog, HyperLogLogConfig

# Create with specific precision
hll = HyperLogLog(HyperLogLogConfig(precision=14))  # ~16KB, ±0.41% error

# Or create with target error rate
from truthound.profiler.sketches import create_sketch
hll = create_sketch("hyperloglog", target_error=0.01)  # Auto-select precision

# Add values
for user_id in user_ids:
    hll.add(user_id)

# Or batch add (more efficient)
hll.add_batch(user_ids)

# Get estimate
distinct_count = hll.estimate()
error = hll.standard_error()
print(f"Distinct users: ~{distinct_count:,} (±{error:.2%})")
```

**정밀 대 메모리 대 오류**:

| 정밀 | 메모리 | 오류 |
|-----------|--------|-------|
| 10 | ~1KB입니다 | ±1.04% |
| 12 | ~4KB까지 | ±0.65% |
| 14 | ~16KB의 | ±0.41% |
| 16 | ~64KB의 용량 | ±0.26% |
| 18 | ~256KB의 | ±0.16% |

### Count-Min Sketch (주파수 추정)

원소의 주파수를 추정하고 무거운 타자를 찾습니다.

```python
from truthound.profiler.sketches import CountMinSketch, CountMinSketchConfig

# Create with specific dimensions
cms = CountMinSketch(CountMinSketchConfig(width=2000, depth=5))

# Or create with target accuracy
cms = create_sketch(
    "countmin",
    epsilon=0.001,  # Error bound (0.1% of total count)
    delta=0.01,     # 99% confidence
)

# Add values
for item in stream:
    cms.add(item)

# Estimate frequency
freq = cms.estimate_frequency("popular_item")
print(f"Frequency: ~{freq:,}")

# Find heavy hitters (items appearing in >1% of stream)
heavy_hitters = cms.get_heavy_hitters(threshold=0.01)
for item, count in heavy_hitters:
    print(f"  {item}: ~{count:,}")
```

### 블룸 필터(집합 원소 포함 여부 검사)

공간을 절약하면서 미탐 없이 집합에 속하는지 확인합니다.

```python
from truthound.profiler.sketches import BloomFilter, BloomFilterConfig

# Create filter for expected capacity
bf = BloomFilter(BloomFilterConfig(
    capacity=10_000_000,  # Expected items
    error_rate=0.01,      # 1% false positive rate
))

# Add items
for item in items:
    bf.add(item)

# Test membership
if bf.contains(query_item):
    print("Item possibly in set")
else:
    print("Item definitely not in set")  # Guaranteed!

# Check current false positive rate
print(f"FP rate: {bf.false_positive_rate():.2%}")
```

### 스케치를 통한 분산 처리

모든 스케치는 분산 처리에 대한 병합을 지원합니다.

```python
# Process partitions in parallel
def process_partition(partition_data):
    hll = HyperLogLog(HyperLogLogConfig(precision=14))
    hll.add_batch(partition_data)
    return hll

# Merge results
with ThreadPoolExecutor(max_workers=8) as executor:
    partition_hlls = list(executor.map(process_partition, partitions))

merged_hll = partition_hlls[0]
for hll in partition_hlls[1:]:
    merged_hll = merged_hll.merge(hll)

print(f"Total distinct: ~{merged_hll.estimate():,}")
```

---

## 설정 레퍼런스

### EnterpriseScaleConfig

```python
@dataclass
class EnterpriseScaleConfig:
    # Sampling targets
    target_rows: int = 100_000          # Target sample size
    quality: SamplingQuality = STANDARD  # Quality level

    # Resource budgets
    memory_budget: MemoryBudgetConfig   # Memory limits
    time_budget_seconds: float = 0.0    # 0 = unlimited

    # Block processing
    block_size: int = 0                  # 0 = auto
    max_parallel_blocks: int = 4

    # Statistical parameters
    confidence_level: float = 0.95
    margin_of_error: float = 0.05

    # Adaptive parameters
    min_sample_ratio: float = 0.001     # At least 0.1%
    max_sample_ratio: float = 0.10      # At most 10%

    # Reproducibility
    seed: int | None = None
    enable_progressive: bool = True
```

### 품질 사전 설정

```python
from truthound.profiler.enterprise_sampling import SamplingQuality

# Available quality levels
SKETCH   # Fast approximation, 10K samples
QUICK    # 90% confidence, 50K samples
STANDARD # 95% confidence, 100K samples (default)
HIGH     # 99% confidence, 500K samples
EXACT    # Full scan, 100% accuracy

# Use preset
config = EnterpriseScaleConfig.for_quality("high")
```

### 메모리 예산 설정

```python
from truthound.profiler.enterprise_sampling import MemoryBudgetConfig

# Default configuration
config = MemoryBudgetConfig()  # 1GB max, 256MB reserved

# Auto-detect from system
config = MemoryBudgetConfig.auto_detect()  # Uses 25% of available RAM

# For specific scale
config = MemoryBudgetConfig.for_scale(ScaleCategory.XLARGE)  # 2GB

# Custom configuration
config = MemoryBudgetConfig(
    max_memory_mb=4096,
    reserved_memory_mb=512,
    gc_threshold_mb=3072,
    backpressure_enabled=True,
)
```

---

## Enterprise 샘플링을 사용한 검증자

사용자 정의 검증기에서 `EnterpriseScaleSamplingMixin` 사용:

```python
from truthound.validators.base import Validator, EnterpriseScaleSamplingMixin

class MyLargeDataValidator(Validator, EnterpriseScaleSamplingMixin):
    """Validator optimized for large datasets."""

    sampling_threshold = 10_000_000   # Enable sampling above 10M rows
    sampling_target_rows = 100_000    # Target sample size
    sampling_quality = "standard"

    def validate(self, lf: pl.LazyFrame) -> list[ValidationIssue]:
        # Automatically samples if dataset is large
        sampled_lf, metrics = self._sample_for_validation(lf)

        # Validate on sampled data
        issues = self._do_validation(sampled_lf)

        # Extrapolate counts if sampled
        if metrics.is_sampled:
            issues = self._extrapolate_issues(issues, metrics)

        return issues
```

---

## 성과 지침

### 올바른 전략을 선택

| 데이터 세트 크기 | 전략 | 작업자 | 예상된 처리량 |
|--------------|----------|---------|---------------------|
| < 1M | 열 인식 | 1 | 초당 1,000만 행 이상 |
| 1M - 10M | 열 인식 | 2-4 | 초당 500만 행 이상 |
| 10M - 100M | 차단 | 4-8 | 초당 200만 행 이상 |
| 100M - 1B | 다단계 | 4-8 | 초당 100만 행 이상 |
| > 1B | 스케치 | 8+ | 초당 50만 행 이상 |

### 메모리 최적화

1. **적절한 메모리 예산 설정**:
   ```python
   config = EnterpriseScaleConfig(
       memory_budget=MemoryBudgetConfig(max_memory_mb=2048),
   )
   ```

2. **역압 사용**:
   ```python
   config = ParallelSamplingConfig(
       backpressure_threshold=0.7,  # GC at 70% memory
   )
   ```

3. **스케치에 스트리밍 사용**:
   ```python
   hll = HyperLogLog()
   for chunk in lf.iter_slices(100_000):
       hll.add_batch(chunk["user_id"].to_list())
   ```

### 시간 예산 관리

```python
config = EnterpriseScaleConfig(
    target_rows=100_000,
    time_budget_seconds=30.0,  # Stop after 30 seconds
)
sampler = EnterpriseScaleSampler(config)
result = sampler.sample(lf)

if result.metrics.sampling_time_ms > 25_000:
    print("Warning: Approaching time budget")
```

---

## 권장 사항

### 1. 자동 선택으로 시작

샘플러가 최고의 전략을 선택하게하십시오.

```python
sampler = EnterpriseScaleSampler(config)
result = sampler.sample(lf)  # Auto-selects based on data size
```

### 2. 운영을 위해 재현 가능한 씨앗을 사용하십시오.

```python
config = EnterpriseScaleConfig(
    seed=42,  # Reproducible results
)
```

### 3. 병렬 처리에서 메모리 모니터링

```python
result = sampler.sample(lf)
if result.metrics.backpressure_events > 0:
    print(f"Memory pressure detected: {result.metrics.backpressure_events} events")
```

### 4. 표본 Representativeness를 유효하게 하십시오

```python
# Compare sample statistics with known population
sample_df = result.data.collect()
if abs(sample_df["amount"].mean() - known_mean) > margin:
    print("Warning: Sample may not be representative")
```

### 5. 정확한 집계를 위해 스케치 사용

```python
# For exact distinct count on 10B rows:
hll = HyperLogLog(HyperLogLogConfig(precision=16))  # ±0.26% error
# Process in chunks
for chunk in data_source.iter_chunks(1_000_000):
    hll.add_batch(chunk["user_id"])
print(f"Distinct users: ~{hll.estimate():,}")
```

---

## API 레퍼런스

### 핵심 수업

- `EnterpriseScaleSampler`: 자동 전략 선택 기능이 있는 주 샘플링 인터페이스
- `BlockSamplingStrategy`: 블록 기반 병렬 샘플링
- `MultiStageSamplingStrategy`: 수십억 행 데이터 집합에 대한 계층적 샘플링
- `ColumnAwareSamplingStrategy`: 타입 인식 적응 샘플링
- `ProgressiveSamplingStrategy`: 조기 정지를 통한 반복 샘플링
- `ParallelBlockSampler`: 멀티 스레드 병렬 처리

### 확률적 구조

- `HyperLogLog`: 카디널리티 추정
- `CountMinSketch`: 주파수 추정
- `BloomFilter`: 회원 테스트
- `SketchFactory`: 스케치 생성 팩토리

### 편의 함수

- `sample_large_dataset()`: 품질 사전 설정이 포함된 빠른 샘플링
- `sample_parallel()`: 구성 가능한 작업자와의 병렬 샘플링
- `estimate_optimal_sample_size()`: 통계적으로 최적의 샘플 크기 계산
- `classify_dataset_scale()`: 스케일 범주별 데이터 집합 분류
- `create_sketch()`: 스케치를 만들기 위한 팩토리 기능

---

## 관련 문서

- [데이터 프로파일링 가이드](index.md) - 코어 프로파일링 문서
- [분산 처리](distributed.md) - 멀티 노드 처리
- [통계 기법](../statistical-methods.md) - 샘플링 이론 배경
