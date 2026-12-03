# 데이터 프로파일링 가이드

이 가이드는 Truthound의 Python API를 사용한 자동 데이터 프로파일링을 다룹니다. 스키마 학습, 규칙 생성 및 검증 파이프라인과의 통합을 위한 실용적인 워크플로우가 포함됩니다.

---

## 빠른 시작 <span id="quick-start"></span>

```python
import truthound as th

# Profile a file
profile = th.profile("data.csv")
print(f"Rows: {profile.row_count}, Columns: {profile.column_count}")

# Generate validation rules from profile
from truthound.profiler import generate_suite
from truthound.profiler.generators import save_suite

suite = generate_suite(profile)
save_suite(suite, "rules.yaml", format="yaml")
```

---

## 네이티브 완료 상태와 설정

`DataProfiler(config=ProfilerConfig(...))`는 키워드 설정을 받습니다.
`sample_size`는 앞부분 행을 선택하고, 생성자에 명시한 기존 `sample_size` 인수가
설정값을 재정의합니다. 기본 분석기는 `include_patterns`,
`include_correlations`, `include_distributions`를 따릅니다. 별도로 전달한
`ColumnProfiler`는 자체 설정을 유지합니다. 이 앞부분 표본 경로는 `random_seed`를
사용하지 않으며, 다른 표본 알고리즘은 별도의 sampling API를 사용합니다.

고급 `TableProfile`을 사용하기 전에 `profile.complete`를 확인합니다.
분석기·타입 추론기·병렬 컬럼의 실패는 테이블 또는 컬럼의 `execution_issues`에
예외 본문 없이 기록됩니다. 부분 결과는 확인할 수 있으며 `save_profile`/
`load_profile`, `ProfileSerializer`, 사전 변환 후에도 실패 상태를 유지합니다.
불완전 컬럼에는 검증기를 제안하지 않습니다. `generate_suite`는 불완전 입력에
`IncompleteProfileError`를 발생시키며 선택한 규칙 생성기가 실패하면 부분 규칙을
성공으로 반환하지 않고 `ProfilerError`를 발생시킵니다.

고급 프로파일 복원기는 손상되거나 다른 형식인 입력을 성공한 빈 프로파일·생성
suite로 만들지 않고 거부합니다. 복원 실패 시 원래 파일을 보존합니다. 증분 결과는
`content_fingerprint`를 저장하며 네이티브 재사용은 표본 설정·hash와 개수를 비교합니다.
불완전 컬럼과 지문 없는 기존 프로파일은 다시 분석합니다. 결정적 modulo 표본 밖
변경은 놓칠 수 있습니다. `StreamingProfiler.profile_chunks(chunks)`는 네이티브
`ChunkIterator`를 받아 오류 시 iterator를 닫고, 청크 스키마 변경을 거부하며,
현재 실행의 컬럼 실패를 예외 본문 로그 없이 `execution_issues`에 보관합니다.
이전 collector 오류가 새 실행을 불완전하게 만들지는 않습니다.

## 주요 워크플로우

### 워크플로 1: 파이프라인 프로파일링 및 검증

```python
import truthound as th
from truthound.profiler import generate_suite

# Step 1: Profile baseline data
profile = th.profile("baseline.csv")

# Step 2: Generate validation rules
suite = generate_suite(profile, strictness="medium")

# Step 3: Validate new data using generated rules
execution = suite.execute("new_data.csv")

# Step 4: Inspect native execution accounting
print(execution.report["summary"])
if not execution.success:
    print(execution.failed_rules, execution.skipped_rules)
    print([type(error).__name__ for error in execution.errors])
```

### 작업 흐름 2: 스키마 진화 감지

```python
from truthound.profiler import DataProfiler, ProfilerConfig, profile_file
from truthound.profiler.evolution import SchemaEvolutionDetector

# Profile old and new data
config = ProfilerConfig(sample_size=10000)
profiler = DataProfiler(config=config)

old_profile = profile_file("data_v1.csv", config=config)
new_profile = profile_file("data_v2.csv", config=config)

# Detect schema changes
detector = SchemaEvolutionDetector()
changes = detector.detect_changes(
    pl.scan_csv("data_v2.csv").collect_schema(),
    pl.scan_csv("data_v1.csv").collect_schema(),
)

for change in changes:
    print(f"{change.change_type}: {change.description}")
    if change.breaking:
        print(f"  WARNING: Breaking change detected!")
```

### 워크플로우 3: 네이티브 프로파일 캐시

```python
from truthound.profiler import profile_file
from truthound.profiler.caching import ProfileCache, FileCacheBackend, FileHashCacheKey

cache = ProfileCache(backend=FileCacheBackend(".truthound/cache"))
key = FileHashCacheKey.from_file("data.csv")
profile = cache.get_or_compute(key, lambda: profile_file("data.csv"))
```

### 워크플로우 4: 네이티브 청크 프로파일링

```python
from truthound.profiler.streaming import StreamingProfiler

profile = StreamingProfiler(chunk_size=100_000).profile_file("large_file.csv")
print(profile.row_count, profile.complete)
for column in profile.columns:
    print(column.name, column.null_ratio, column.execution_issues)
```

---

## 전체 문서

이 문서는 스키마 버전 관리 및 분산 처리 기능을 갖춘 스트리밍 프로파일러인 Truthound의 자동 프로파일링 시스템에 대해 설명합니다. 이 시스템은 수동 구성 없이 자동으로 데이터 세트를 분석하고 유효성 검사 규칙을 생성합니다.

## 목차

1. [개요](#overview)
2. [빠른 시작](#quick-start)
3. [핵심 구성 요소](#core-components)
4. [CLI 명령](#cli-commands)
5. [샘플링 전략](#sampling-strategies)
6. [스트리밍 패턴 매칭](#streaming-pattern-matching)
7. [규칙 생성](#rule-generation)
8. [캐싱 & 증분 프로파일링](#caching-incremental-profiling)
9. [복원력 & 타임아웃](#resilience-timeout)
10. [관측성](#observability)
11. [분산 처리](#distributed-processing)
12. [프로필 비교 및 드리프트 감지](#profile-comparison-drift-detection)
13. [품질 점수](#quality-scoring)
14. [ML 기반 타입 추론](#ml-based-type-inference)
15. [자동 임계값 조정](#automatic-threshold-tuning)
16. [프로필 시각화](#profile-visualization)
17. [국제화 (i18n)](#internationalization-i18n)
18. [증분 검증](#incremental-validation)
19. [설정 레퍼런스](#configuration-reference)
20. [API 레퍼런스](#api-reference)

---

## 개요 <span id="overview"></span>

자동 프로파일링 시스템은 데이터 품질 분석을 위한 엔터프라이즈급 기능을 제공합니다.

- **자동 데이터 프로파일링**: 100M+ 행/초 처리량을 가진 열 통계, 패턴 및 데이터 유형
- **규칙 생성**: 프로파일 결과에서 구성 가능한 엄격도를 통해 유효성 검사 규칙 생성
- **검증 스위트 내보내기**: 규칙을 YAML, JSON, Python 또는 TOML 형식으로 내보내기
- **스트리밍 지원**: 패턴 집계 전략으로 대량의 파일 처리
- **메모리 안전**: LazyFrame 아키텍처를 통한 샘플링 전략 및 OOM 방지
- **프로세스 격리**: 멀티프로세싱 및 회로 차단기 패턴으로 타임아웃 처리
- **스키마 버전 관리**: 자동 마이그레이션을 통한 전방/후방 호환 프로필 직렬화
- **캐싱**: 지문 기반 캐시 무효화로 증분 프로파일링
- **분산 처리**: Spark, Dask 및 Ray에 대한 프레임워크 지원을 통해 다중 스레드 로컬 처리

### 아키텍처

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         Data Input                                       │
│  CSV / Parquet / JSON / DataFrame / LazyFrame                           │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      Sampling Layer                                      │
│  Random / Stratified / Reservoir / Adaptive / Head / Hash               │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     Data Profiler                                        │
├─────────────────────────────────────────────────────────────────────────┤
│  ColumnProfiler          │  TableProfiler          │  PatternMatcher    │
│  • Basic stats           │  • Row count            │  • Email           │
│  • Null analysis         │  • Column correlations  │  • Phone           │
│  • Distribution          │  • Duplicate detection  │  • UUID            │
│  • Type inference        │  • Schema extraction    │  • Date formats    │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     Rule Generators                                      │
├─────────────────────────────────────────────────────────────────────────┤
│  SchemaRuleGenerator     │  StatsRuleGenerator     │  PatternRuleGenerator│
│  • Column existence      │  • Range constraints    │  • Regex patterns   │
│  • Type constraints      │  • Null thresholds      │  • Format rules     │
│  • Nullable rules        │  • Uniqueness rules     │  • PII detection    │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     Suite Export                                         │
│  YAML / JSON / Python / TOML / Checkpoint                               │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 빠른 시작

### Python API

```python
from truthound.profiler import (
    DataProfiler,
    ProfilerConfig,
    profile_file,
    generate_suite,
)

# Simple profiling
profile = profile_file("data.csv")
print(f"Rows: {profile.row_count}, Columns: {profile.column_count}")

# Generate validation suite
from truthound.profiler.generators import save_suite
suite = generate_suite(profile)
save_suite(suite, "rules.yaml", format="yaml")

# Or use to_yaml() method
with open("rules.yaml", "w") as f:
    f.write(suite.to_yaml())

# Advanced configuration
config = ProfilerConfig(
    sample_size=10000,
    include_patterns=True,
    include_correlations=False,
)
profiler = DataProfiler(config=config)
profile = profile_file("large_data.parquet", config=config)
```

### CLI

```bash
# Profile a file
truthound auto-profile data.csv -o profile.json

# Generate validation suite from profile
truthound generate-suite profile.json -o rules.yaml

# One-step: profile + generate suite
truthound quick-suite data.csv -o rules.yaml

# List available options
truthound list-formats      # yaml, json, python, toml, checkpoint
truthound list-presets      # default, strict, loose, minimal, comprehensive
truthound list-categories   # schema, stats, pattern, completeness, etc.
```

---

## 핵심 구성 요소 <span id="core-components"></span>

### DataProfiler

컬럼과 테이블 분석을 오케스트레이션하는 주 프로파일링 클래스.

```python
from truthound.profiler import DataProfiler, ProfilerConfig, profile_file

config = ProfilerConfig(
    sample_size=50000,            # Max rows to analyze (None = all)
    include_patterns=True,        # Enable pattern detection
    include_correlations=False,   # Compute correlations
    pattern_sample_size=1000,     # Samples for pattern matching
    top_n_values=10,              # Top/bottom values count
)

profiler = DataProfiler(config=config)

# Profile from various sources
profile = profiler.profile(df.lazy())           # LazyFrame
profile = profile_file("data.csv")     # File path
profile = profiler.profile(df.lazy())        # DataFrame
```

### ColumnProfiler

통계 및 패턴에 대한 개별 열을 분석합니다.

```python
from truthound.profiler import ColumnProfiler

column_profiler = ColumnProfiler()
col_profile = column_profiler.profile(lf, "email")

print(f"Type: {col_profile.inferred_type}")       # DataType.EMAIL
print(f"Null ratio: {col_profile.null_ratio}")    # 0.02
print(f"Unique ratio: {col_profile.unique_ratio}") # 0.95
print(f"Patterns: {col_profile.patterns}")        # [PatternMatch(...)]
```

### TableProfile

데이터 세트에 대한 전체 분석 결과를 포함합니다.

```python
@dataclass(frozen=True)
class TableProfile:
    # Table info
    name: str = ""
    row_count: int = 0
    column_count: int = 0

    # Memory estimation
    estimated_memory_bytes: int = 0

    # Column profiles (immutable tuple)
    columns: tuple[ColumnProfile, ...] = field(default_factory=tuple)

    # Table-level metrics
    duplicate_row_count: int = 0
    duplicate_row_ratio: float = 0.0

    # Correlation matrix (column pairs with high correlation)
    correlations: tuple[tuple[str, str, float], ...] = field(default_factory=tuple)

    # Metadata
    source: str = ""
    profiled_at: datetime = field(default_factory=datetime.now)
    profile_duration_ms: float = 0.0

    # Methods
    def to_dict(self) -> dict[str, Any]
    def get(self, column_name: str) -> ColumnProfile | None
    @property
    def column_names(self) -> list[str]
```

**참고**: `TableProfile`은 불변입니다(`frozen=True`). 직렬화에는 `to_dict()`과 `json.dumps()`를 사용하십시오.

---

## CLI 명령 <span id="cli-commands"></span>

### 자동 프로필

데이터 파일 및 출력 분석 결과를 프로파일링합니다.

```bash
truthound auto-profile <file> [OPTIONS]

Options:
  -o, --output PATH          Output file path (default: stdout)
  -f, --format [json|yaml]   Output format (default: json)
  --sample-size INTEGER      Maximum rows to sample
  --timeout INTEGER          Timeout in seconds per column
  --no-patterns              Disable pattern detection
  --streaming                Enable streaming mode for large files
  --chunk-size INTEGER       Chunk size for streaming (default: 100000)
```

### generate-suite

프로필에서 유효성 검사 규칙을 생성합니다.

```bash
truthound generate-suite <profile> [OPTIONS]

Options:
  -o, --output PATH          Output file path (required)
  -f, --format FORMAT        Output format: yaml, json, python, toml, checkpoint
  -s, --strictness LEVEL     Strictness: loose, medium, strict
  -p, --preset PRESET        Configuration preset
  --min-confidence LEVEL     Minimum confidence: low, medium, high
  -i, --include CATEGORY     Include only these categories (repeatable)
  -e, --exclude CATEGORY     Exclude these categories (repeatable)
```

### quick-suite

프로파일과 규칙을 한 번에 생성합니다.

```bash
truthound quick-suite <file> [OPTIONS]

Options:
  -o, --output PATH          Output file path (required)
  -f, --format FORMAT        Output format (default: yaml)
  -s, --strictness LEVEL     Strictness level
  -p, --preset PRESET        Configuration preset
  --sample-size INTEGER      Maximum rows to sample
```

### 목록-* 명령

```bash
# List available export formats
truthound list-formats
# Output: yaml, json, python, toml, checkpoint

# List available presets
truthound list-presets
# Output: default, strict, loose, minimal, comprehensive, ci_cd, ...

# List rule categories
truthound list-categories
# Output: schema, stats, pattern, completeness, uniqueness, ...
```

---

## 샘플링 전략 <span id="sampling-strategies"></span>

프로파일러는 대규모 데이터 세트를 효율적으로 처리하기 위한 여러 샘플링 전략을 지원합니다.

### 사용 가능한 전략

| 전략 | 설명 | 권장 용도 |
|----------|-------------|----------|
| `NONE` | 샘플링 없음, 모든 데이터 사용 | 작은 데이터 세트 (<100K 행) |
| `HEAD` | 처음 N개 행 추출 | 빠른 미리보기 |
| `RANDOM` | 무작위 행 선택 | 일반 용도 |
| `SYSTEMATIC` | 모든 N번째 행 | 주문된 데이터 |
| `STRATIFIED` | 분포 유지 | 범주형 열 |
| `RESERVOIR` | 공기통 표본 추출 | 스트리밍 데이터 |
| `ADAPTIVE` | 크기에 따라 선택 자동 실행 | 기본 선택 |
| `HASH` | 해시 기반 결정론 | 재현성 |

### 사용법

```python
from truthound.profiler.sampling import Sampler, SamplingConfig, SamplingMethod

# Configure sampling
config = SamplingConfig(
    strategy=SamplingMethod.ADAPTIVE,
    max_rows=50000,
    confidence_level=0.95,
    margin_of_error=0.01,
)

sampler = Sampler(config)
result = sampler.sample(lf)
sampled_lf = result.data
print(f"Sampled {result.metrics.sample_size} rows")
```

### 메모리 안전 샘플링

샘플러는 `.head(limit).collect()`을 사용하여 OOM을 자동으로 방지합니다.

```python
# Internal implementation ensures memory safety
def sample(self, lf: pl.LazyFrame) -> pl.LazyFrame:
    # Never calls .collect() on full dataset
    # Uses .head(limit) before collection
    return lf.head(self.config.max_rows)
```

---

## 대규모 샘플링(1억 행 이상)

1억 행을 초과하는 데이터셋에는 Truthound의 전용 표본 추출 전략을 사용할 수 있습니다. 메모리 사용량은 O(1)입니다.

> **전체 문서**: 병렬 처리, 확률적 데이터 구조 및 고급 구성에 대한 자세한 내용은 [엔터프라이즈 샘플링 가이드](enterprise-sampling.md)을 참조하십시오.

### 빠른 시작

```python
from truthound.profiler.enterprise_sampling import (
    EnterpriseScaleSampler,
    sample_large_dataset,
)

# Quick sampling with quality preset
result = sample_large_dataset(lf, target_rows=100_000, quality="high")
print(f"Sampled {result.metrics.sample_size:,} rows")

# Auto-select best strategy based on data size
sampler = EnterpriseScaleSampler()
result = sampler.sample(lf)
```

### 크기 분류

| 분류 | 행 수 | 전략 | 메모리 |
|----------|-----------|----------|--------|
| SMALL | < 1M | 샘플링 없음 | 가득 찬 |
| MEDIUM | 1M - 10M | 열 인식 | ~500MB까지 |
| LARGE | 10M - 100M | 블록 (평행) | 용량: 1GB |
| XLARGE | 100M - 1B | 다단계 | ~2GB 용량 |
| XXLARGE | > 1B | 스케치 | O(1) |

### 병렬 블록 처리

멀티 코어 병렬 처리로 최대 처리량:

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
    max_workers=8,
    enable_work_stealing=True,  # Dynamic load balancing
    backpressure_threshold=0.75,  # Memory-aware scheduling
)
sampler = ParallelBlockSampler(config)
result = sampler.sample(lf)

# Access parallel metrics
print(f"Workers: {result.metrics.workers_used}")
print(f"Speedup: {result.metrics.parallel_speedup:.2f}x")
```

### 확률적 데이터 구조

10B+ 행 데이터 세트의 경우 O(1) 메모리 스케치를 사용합니다.

```python
from truthound.profiler.sketches import (
    HyperLogLog,      # Cardinality estimation
    CountMinSketch,   # Frequency estimation
    BloomFilter,      # Membership testing
    create_sketch,
)

# Cardinality estimation (distinct count)
hll = create_sketch("hyperloglog", precision=14)  # ~16KB, ±0.41% error
for chunk in data_stream:
    hll.add_batch(chunk["user_id"])
print(f"Distinct users: ~{hll.estimate():,}")

# Frequency estimation (heavy hitters)
cms = create_sketch("countmin", epsilon=0.001, delta=0.01)
for item in stream:
    cms.add(item)
heavy_hitters = cms.get_heavy_hitters(threshold=0.01)

# Membership testing
bf = create_sketch("bloom", capacity=10_000_000, error_rate=0.001)
bf.add_batch(known_items)
if bf.contains(query_item):
    print("Possibly in set")
```

### 기업 샘플러 전략

| 전략 | 권장 용도 | 주요 기능 |
|----------|----------|----------|
| `block` | 1,000만~1억 행 | 병렬, 심지어 커버리지 |
| `multi_stage` | 1억~10억 행 | 계층적 감소 |
| `column_aware` | 혼합 유형 | 유형 가중 샘플링 |
| `progressive` | 탐험 | 일찍 멈추기 |
| `parallel_block` | 높은 처리량 | 일 도둑 |

```python
from truthound.profiler.enterprise_sampling import EnterpriseScaleSampler

sampler = EnterpriseScaleSampler(config)

# Auto-select best strategy
result = sampler.sample(lf)

# Or specify explicitly
result = sampler.sample(lf, strategy="block")
result = sampler.sample(lf, strategy="multi_stage")
```

### 대용량 데이터 지원 검증자

```python
from truthound.validators.base import Validator, EnterpriseScaleSamplingMixin

class MyLargeDataValidator(Validator, EnterpriseScaleSamplingMixin):
    sampling_threshold = 10_000_000
    sampling_target_rows = 100_000

    def validate(self, lf):
        sampled_lf, metrics = self._sample_for_validation(lf)
        issues = self._do_validation(sampled_lf)
        if metrics.is_sampled:
            issues = self._extrapolate_issues(issues, metrics)
        return issues
```

---

## 스트리밍 패턴 매칭 <span id="streaming-pattern-matching"></span>

메모리에 맞지 않는 대용량 파일의 경우 청크 인식 패턴 집계와 함께 스트리밍 모드를 사용하십시오.

### 집계 전략

| 전략 | 설명 |
|----------|-------------|
| `INCREMENTAL` | 청크에 총 실행 |
| `WEIGHTED` | 평균 체중 감량 |
| `SLIDING_WINDOW` | 최근 청크만 |
| `EXPONENTIAL` | 지수 이동 평균 |
| `CONSENSUS` | 청크에 대한 합의 |
| `ADAPTIVE` | 분산에 따라 자동 선택 |

### 사용법

```python
from truthound.profiler import StreamingPatternMatcher, IncrementalAggregation

matcher = StreamingPatternMatcher(
    aggregation_strategy=IncrementalAggregation(),
    chunk_size=100000,
)

# Process file in chunks
for chunk in pl.scan_csv("large.csv").iter_slices(100000):
    matcher.process_chunk(chunk, "email")

# Get aggregated results
results = matcher.finalize()
print(f"Email pattern match: {results['email'].match_ratio:.2%}")
```

### CLI 스트리밍 모드

```bash
truthound auto-profile large_file.csv --streaming --chunk-size 100000
```

---

## 규칙 생성 <span id="rule-generation"></span>

### 규칙 카테고리

| 분류 | 설명 | 규칙 예제 |
|----------|-------------|---------------|
| `schema` | 열 구조 | 열이 존재합니다. type check |
| `stats` | 통계적 제약 | 범위, 평균 범위 |
| `pattern` | 형식 유효성 검사 | 이메일, 전화, UUID |
| `completeness` | 결측값 처리 | 최대 결측값 비율 |
| `uniqueness` | 중복 감지 | 키, 고유 |
| `distribution` | 값의 분포 | 허용된 값, 카디널리티 |

### 엄격함 수준

| 수준 | 설명 |
|-------|-------------|
| `loose` | 허용 임계값, 규칙 줄이기 |
| `medium` | 균형 잡힌 기본값 |
| `strict` | 엄격한 임계값, 포괄적인 규칙 |

### 미리 설정

| 프리셋 | 사용 사례 |
|--------|----------|
| `default` | 일반 목적 |
| `strict` | 운영 데이터 |
| `loose` | 개발/테스트 |
| `minimal` | 필수 규칙만 |
| `comprehensive` | 사용 가능한 모든 규칙 |
| `ci_cd` | CI/CD 파이프라인에 최적화 |
| `schema_only` | 구조 검증만 |
| `format_only` | 형식/패턴 규칙만 |

### 포맷 내보내기

```python
from truthound.profiler import generate_suite
from truthound.profiler.generators import save_suite

suite = generate_suite(profile)

# YAML (human-readable)
save_suite(suite, "rules.yaml", format="yaml")

# JSON (machine-readable)
save_suite(suite, "rules.json", format="json")

# Python (executable)
save_suite(suite, "rules.py", format="python")

# Or use built-in methods
with open("rules.yaml", "w") as f:
    f.write(suite.to_yaml())

import json
with open("rules.json", "w") as f:
    json.dump(suite.to_dict(), f, indent=2)
```

---

## 캐싱과 증분 프로파일링 <span id="caching-incremental-profiling"></span>

네이티브 캐시 키와 구성한 backend를 사용합니다. 파일 읽기 오류는 손상 항목을
보존하고 `ProfileCacheReadError`를 발생시키며, 교체 실패는 기존 항목을 유지하고
`ProfileCacheWriteError`를 발생시킵니다. 명시한 TTL 0은 기본값으로 바뀌지 않고
즉시 만료합니다. 메모리·파일·Redis backend는 논리 키 glob 무효화를 지원하며
지원하지 않는 사용자 backend는 `NotImplementedError`를 발생시킵니다. 파일 항목에는
논리 키가 필요하며 패턴 삭제 전에 모든 항목을 검사합니다. 트랜잭션 캐시는 아닙니다.

```python
from datetime import timedelta
import polars as pl
from truthound.profiler import profile_file
from truthound.profiler.caching import FileCacheBackend, FileHashCacheKey, ProfileCache
from truthound.profiler.incremental import IncrementalProfiler

cache = ProfileCache(
    backend=FileCacheBackend(".truthound/cache"),
    default_ttl=timedelta(hours=1),
)
key = FileHashCacheKey.from_file("data.csv")
profile = cache.get_or_compute(key, lambda: profile_file("data.csv"))
cache.invalidate(key)

incremental = IncrementalProfiler()
first = incremental.profile(pl.scan_csv("data_v1.csv"))
second = incremental.profile(pl.scan_csv("data_v2.csv"), previous=first)
print(incremental.last_profiled_columns)
print(incremental.last_skipped_columns)
```

증분 컬럼의 `content_fingerprint`에는 네이티브 modulo 표본과 설정이 담기며
개수와 함께 재사용을 결정합니다. 기존 지문 없는 컬럼과 불완전 컬럼은 다시 분석합니다.
선택 표본 밖의 변경은 놓칠 수 있습니다. Redis는 `RedisCacheBackend`를 명시적으로
선택하고 `finally`에서 `close()`를 소유합니다. 생성자 인수로 fallback 캐시를 지정하지
않습니다. 실제 원격 Redis 서비스 검증은 로컬·파일·합성 클라이언트 증거와 별개입니다.

---

## 복원력 & 타임아웃 <span id="resilience-timeout"></span>

### 프로세스 격리

Polars 작업은 파이썬 신호로 중단할 수 없습니다. 프로파일러는 프로세스 격리를 사용합니다:

```python
from truthound.profiler import ProcessTimeoutExecutor

executor = ProcessTimeoutExecutor(
    timeout_seconds=60,
    backend="process",  # Use multiprocessing
)

# Safely profile with timeout
try:
    result = executor.execute(profiler.profile, lf)
except TimeoutError:
    print("Profiling timed out")
```

### 서킷 브레이커

회로 차단기 패턴으로 캐스케이드 고장 방지:

```python
from truthound.profiler import CircuitBreaker, CircuitBreakerConfig

breaker = CircuitBreaker(CircuitBreakerConfig(
    failure_threshold=5,      # Open after 5 failures
    recovery_timeout=30,      # Try again after 30s
    success_threshold=2,      # Close after 2 successes
))

with breaker:
    result = risky_operation()
```

### 복원력 캐시

캐시 백엔드 간의 자동 폴백:

```python
from truthound.profiler import ResilientCacheBackend, FallbackChain

cache = ResilientCacheBackend(
    primary=RedisCacheBackend(host="redis"),
    fallback=FileCacheBackend(".cache"),
    circuit_breaker=CircuitBreakerConfig(failure_threshold=3),
)
```

---

## 관측성 <span id="observability"></span>

### OpenTelemetry 연동

```python
from truthound.profiler import ProfilerTelemetry, traced

# Initialize telemetry
telemetry = ProfilerTelemetry(service_name="truthound-profiler")

# Automatic tracing with decorator
@traced("profile_column")
def profile_column(lf: pl.LazyFrame, column: str):
    # Profiling logic
    pass

# Manual span creation
with telemetry.span("custom_operation") as span:
    span.set_attribute("column_count", 10)
    # Operation
```

### 메트릭 컬렉션

```python
from truthound.profiler import MetricsCollector

collector = MetricsCollector()

# Record profile duration
with collector.profile_duration.time(operation="column"):
    profile_column(lf, "email")

# Increment counters
collector.profiles_total.inc(status="success")
collector.columns_profiled.inc(data_type="string")
```

### 진행 콜백

네이티브 스트리밍 콜백을 사용합니다. `DataProfiler` 생성자에는 `progress_callback` 인수가 없습니다.

```python
from truthound.profiler.streaming import StreamingProfiler

def show_progress(progress):
    print(progress.chunks_processed, progress.rows_processed)

profile = StreamingProfiler(chunk_size=100_000).profile_file(
    "data.csv", progress_callback=show_progress,
)
```

---

## 분산 처리 <span id="distributed-processing"></span>

분산 처리 모듈은 여러 코어 또는 노드에 걸쳐 병렬 프로파일링을 가능하게 하여 대규모 데이터 세트에 대한 선형 확장성을 달성합니다.

### 사용 가능한 백엔드

| 백엔드 | 설명 | 실행 전략 | 상태 |
|---------|-------------|-------------------|--------|
| `local` | 다중 스레드 로컬 | ThreadPoolExecutor 적응형 사이징 | ✅ 준비 완료 |
| `process` | 다중 프로세스 로컬 | ProcessPoolExecutor 고립 | ✅ 준비 완료 |
| `spark` | 아파치 Spark | SparkContext 기반 분포 | ⚠️ 프레임워크 |
| `dask` | Dask 배포 | 지연된 계산 그래프 | ⚠️ 프레임워크 |
| `ray` | 레이 프레임 워크 | 배우 기반 병렬 처리 | ⚠️ 프레임워크 |

### 사용법

```python
from truthound.profiler import DistributedProfiler, BackendType

# Auto-detect available backend
profiler = DistributedProfiler.create(backend="auto")

# Explicit Spark backend
profiler = DistributedProfiler.create(
    backend="spark",
    config={"spark.executor.memory": "4g"}
)

# Profile large dataset
profile = profiler.profile("hdfs://data/large.parquet")
```

### 파티션 전략

| 전략 | 설명 | 최적의 사용 사례 |
|----------|-------------|------------------|
| `row_based` | 행 범위로 나누기 | 큰 행 수, 균일한 열 |
| `column_based` | 프로필 열 병렬화 | 많은 열, 제한된 행 |
| `hybrid` | 두 전략을 결합 | 균형 잡힌 데이터 세트 |
| `hash` | 해시 기반 파티션 | 재현 가능한 결과 |

### 실행 백엔드 선택

`AdaptiveStrategy`은 작동 특성에 따라 최적의 실행 백엔드를 자동으로 선택합니다.

```python
from truthound.profiler import AdaptiveStrategy, ExecutionBackend

strategy = AdaptiveStrategy()

# Automatic selection based on data size and operation type
backend = strategy.select(
    estimated_rows=10_000_000,
    operation_type="profile_column",
    cpu_bound=True,
)
# Returns: ExecutionBackend.THREAD for I/O-bound
# Returns: ExecutionBackend.PROCESS for CPU-bound with large data
```

---

## 프로필 비교 및 드리프트 감지 <span id="profile-comparison-drift-detection"></span>

시간에 따른 프로파일을 비교하여 데이터 드리프트 및 스키마 변경을 감지합니다.

### 드리프트 유형

| 드리프트 유형 | 설명 |
|------------|-------------|
| `COMPLETENESS` | null 비율의 변화 |
| `UNIQUENESS` | 고유 값 비율의 변화 |
| `DISTRIBUTION` | 값의 분포 변화 |
| `RANGE` | 최소/최대 값의 변화 |
| `CARDINALITY` | 개별 값 개수의 변화 |

### 드리프트 심각도

| 심각도 | 설명 |
|----------|-------------|
| `LOW` | 사소한 변화, 정보 |
| `MEDIUM` | 주목할만한 변경 사항, 검토 권장 |
| `HIGH` | 중요한 변화, 조사가 필요함 |
| `CRITICAL` | 변화, 즉각적인 조치가 필요합니다. |

### 사용법

```python
from truthound.profiler import (
    ProfileComparator,
    compare_profiles,
    detect_drift,
    DriftThresholds,
)

# Compare two profiles
comparator = ProfileComparator()
comparison = comparator.compare(profile_old, profile_new)

print(f"Overall drift score: {comparison.drift_score:.2%}")
print(f"Schema changes: {len(comparison.schema_changes)}")

for col_comparison in comparison.column_comparisons:
    if col_comparison.has_drift:
        print(f"Column {col_comparison.column}: {col_comparison.drift_type}")
        for drift in col_comparison.drifts:
            print(f"  - {drift.drift_type}: {drift.severity}")

# Quick drift detection
drifts = detect_drift(profile_old, profile_new)
for drift in drifts:
    print(f"{drift.column}: {drift.drift_type} ({drift.severity})")
```

### 사용자 지정 임계값

```python
from truthound.profiler import DriftThresholds

thresholds = DriftThresholds(
    completeness_change=0.05,    # 5% change in null ratio
    uniqueness_change=0.1,       # 10% change in uniqueness
    distribution_divergence=0.2,  # Distribution KL-divergence
    range_change=0.15,           # 15% change in range
    cardinality_change=0.2,      # 20% change in cardinality
)

comparison = compare_profiles(profile_old, profile_new, thresholds=thresholds)
```

### 개인 드리프트 감지기

```python
from truthound.profiler import (
    CompletenessDriftDetector,
    UniquenessDriftDetector,
    DistributionDriftDetector,
    RangeDriftDetector,
    CardinalityDriftDetector,
)

# Detect specific drift types
completeness_detector = CompletenessDriftDetector(threshold=0.05)
drift = completeness_detector.detect(col_profile_old, col_profile_new)

if drift.detected:
    print(f"Null ratio changed: {drift.old_value:.2%} -> {drift.new_value:.2%}")
```

---

## 품질 점수 <span id="quality-scoring"></span>

품질에 대한 생성된 검증 규칙을 평가하고 점수를 매깁니다.

### 품질 수준

| 수준 | 점수 범위 | 설명 |
|-------|-------------|-------------|
| `EXCELLENT` | 0.9 - 1.0 | 높은 정밀도 및 리콜 |
| `GOOD` | 0.7 - 0.9 | 균형있는 퀄리티 |
| `FAIR` | 0.5 - 0.7 | Caveats에 수락가능한 |
| `POOR` | 0.0 - 0.5 | 개선이 필요함 |

### 사용법

```python
from truthound.profiler import (
    RuleQualityScorer,
    ScoringConfig,
    estimate_quality,
    score_rule,
    compare_rules,
)

# Score a validation rule
scorer = RuleQualityScorer()
score = scorer.score(rule, sample_data)

print(f"Quality level: {score.quality_level}")
print(f"Precision: {score.metrics.precision:.2%}")
print(f"Recall: {score.metrics.recall:.2%}")
print(f"F1 Score: {score.metrics.f1_score:.2%}")

# Quick quality estimation
quality = estimate_quality(rule, lf)
print(f"Estimated quality: {quality.level}")
```

### 품질 평가

```python
from truthound.profiler import (
    SamplingQualityEstimator,
    HeuristicQualityEstimator,
    CrossValidationEstimator,
)

# Sampling-based estimation (fast)
estimator = SamplingQualityEstimator(sample_size=1000)
result = estimator.estimate(rule, lf)

# Cross-validation (accurate)
estimator = CrossValidationEstimator(n_folds=5)
result = estimator.estimate(rule, lf)

# Heuristic-based (fastest)
estimator = HeuristicQualityEstimator()
result = estimator.estimate(rule, lf)
```

### 동향 분석

```python
from truthound.profiler import QualityTrendAnalyzer

analyzer = QualityTrendAnalyzer()

# Track quality over time
for score in historical_scores:
    analyzer.add_point(score)

trend = analyzer.analyze()
print(f"Trend direction: {trend.direction}")  # IMPROVING, STABLE, DECLINING
print(f"Forecast: {trend.forecast_quality}")
```

---

## ML 기반 타입 추론 <span id="ml-based-type-inference"></span>

향상된 의미 유형 추론을 위해 기계 학습 모델을 사용합니다.

### 추론 모델

| 모델 | 설명 | 사용 사례 |
|-------|-------------|----------|
| `RuleBasedModel` | 패턴 매칭 규칙 | 빠른, 결정적 |
| `NaiveBayesModel` | 확률적 분류기 | 혼합 된 유형에 적합 |
| `EnsembleModel` | 여러 모델을 결합 | 최고의 정확도 |

### 사용법

```python
from truthound.profiler import (
    MLTypeInferrer,
    infer_column_type_ml,
    infer_table_types_ml,
    MLInferenceConfig,
)

# Configure ML inferrer
config = MLInferenceConfig(
    model="ensemble",
    confidence_threshold=0.7,
    use_name_features=True,
    use_value_features=True,
    use_statistical_features=True,
)

inferrer = MLTypeInferrer(config)

# Infer single column type
result = inferrer.infer(lf, "email_address")
print(f"Type: {result.inferred_type}")
print(f"Confidence: {result.confidence:.2%}")
print(f"Alternatives: {result.alternatives}")

# Infer all column types
results = infer_table_types_ml(lf)
for col, result in results.items():
    print(f"{col}: {result.inferred_type} ({result.confidence:.0%})")
```

### 기능 추출기

```python
from truthound.profiler import (
    NameFeatureExtractor,
    ValueFeatureExtractor,
    StatisticalFeatureExtractor,
    ContextFeatureExtractor,
)

# Extract features for custom models
name_extractor = NameFeatureExtractor()
features = name_extractor.extract("customer_email")
# Features: ['has_email_keyword', 'has_address_keyword', ...]

value_extractor = ValueFeatureExtractor()
features = value_extractor.extract(column_values)
# Features: ['has_at_symbol', 'avg_length', 'digit_ratio', ...]
```

### 사용자 정의 모델

```python
from truthound.profiler import InferenceModel, InferenceResult

class MyCustomModel(InferenceModel):
    def infer(self, features: FeatureVector) -> InferenceResult:
        # Custom inference logic
        return InferenceResult(
            inferred_type=DataType.EMAIL,
            confidence=0.95,
        )

# Register custom model
from truthound.profiler import InferenceModelRegistry
InferenceModelRegistry.register("my_model", MyCustomModel)
```

---

## 자동 임계값 조정 <span id="automatic-threshold-tuning"></span>

데이터 특성에 따라 유효성 검사 임계값을 자동으로 조정합니다.

### 튜닝 전략

| 전략 | 설명 |
|----------|-------------|
| `CONSERVATIVE` | 엄격한 임계값으로 오탐 감소 |
| `BALANCED` | 정밀도와 리콜 사이의 균형 |
| `PERMISSIVE` | 완화된 임계값으로 미탐 감소 |
| `ADAPTIVE` | 데이터로부터 최적의 임계값을 학습합니다. |
| `STATISTICAL` | 통계적 신뢰 구간 사용 |
| `DOMAIN_AWARE` | 도메인 지식 통합 |

### 사용법

```python
from truthound.profiler import (
    ThresholdTuner,
    tune_thresholds,
    TuningStrategy,
    TuningConfig,
)

# Quick threshold tuning
thresholds = tune_thresholds(profile, strategy="adaptive")

print(f"Null threshold: {thresholds.null_threshold:.2%}")
print(f"Uniqueness threshold: {thresholds.uniqueness_threshold:.2%}")
print(f"Range tolerance: {thresholds.range_tolerance:.2%}")

# Advanced configuration
config = TuningConfig(
    strategy=TuningStrategy.STATISTICAL,
    confidence_level=0.95,
    sample_size=10000,
)

tuner = ThresholdTuner(config)
thresholds = tuner.tune(profile)

# Per-column thresholds
for col, col_thresholds in thresholds.column_thresholds.items():
    print(f"{col}:")
    print(f"  null_threshold: {col_thresholds.null_threshold}")
    print(f"  min_value: {col_thresholds.min_value}")
    print(f"  max_value: {col_thresholds.max_value}")
```

### A/B 테스트 임계값

```python
from truthound.profiler import ThresholdTester, ThresholdTestResult

tester = ThresholdTester()

# Test different threshold configurations
result = tester.test(
    profile=profile,
    test_data=lf,
    threshold_configs=[config_a, config_b, config_c],
)

print(f"Best config: {result.best_config}")
print(f"Precision: {result.best_precision:.2%}")
print(f"Recall: {result.best_recall:.2%}")
```

---

## 프로필 시각화 <span id="profile-visualization"></span>

프로필 결과에서 HTML 보고서를 생성합니다.

### 차트 종류

| 유형 | 설명 |
|------|-------------|
| `BAR` | 범주형 데이터의 막대 차트 |
| `HISTOGRAM` | 분포 히스토그램 |
| `PIE` | 비율에 대한 원형 차트 |
| `LINE` | 트렌드 라인 |
| `HEATMAP` | 관련 열지도 |

### 테마

| 테마 | 설명 |
|-------|-------------|
| `LIGHT` | 밝은 배경 테마 |
| `DARK` | 어두운 배경 테마 |
| `CORPORATE` | 전문 비즈니스 테마 |
| `MINIMAL` | 깨끗한 최소한의 디자인 |
| `COLORFUL` | 생생한 색상 구성표 |

### 사용법

```python
from truthound.profiler import (
    HTMLReportGenerator,
    ReportConfig,
    ReportTheme,
    generate_report,
)

# Quick report generation
html = generate_report(profile)
with open("report.html", "w") as f:
    f.write(html)

# Custom configuration
config = ReportConfig(
    theme=ReportTheme.DARK,
    include_charts=True,
    include_samples=True,
    include_recommendations=True,
    max_sample_rows=100,
)

generator = HTMLReportGenerator(config)
html = generator.generate(profile)

# Export to multiple formats
from truthound.profiler import ReportExporter

exporter = ReportExporter()
exporter.export(profile, "report.html", format="html")
exporter.export(profile, "report.pdf", format="pdf")
```

### 섹션 렌더러

```python
from truthound.profiler import (
    OverviewSectionRenderer,
    DataQualitySectionRenderer,
    ColumnDetailsSectionRenderer,
    PatternsSectionRenderer,
    RecommendationsSectionRenderer,
    CustomSectionRenderer,
)

# Add custom section
class MySectionRenderer(CustomSectionRenderer):
    section_type = "my_section"

    def render(self, data: ProfileData) -> str:
        return f"<div class='my-section'>Custom content</div>"

from truthound.profiler import section_registry
section_registry.register(MySectionRenderer())
```

### 프로필 보고서 비교

```python
from truthound.profiler import compare_profile_reports

# Generate comparison report
html = compare_profile_reports(profile_old, profile_new)
with open("comparison_report.html", "w") as f:
    f.write(html)
```

---

## 국제화 (i18n) <span id="internationalization-i18n"></span>

프로파일러 메시지 및 보고서에 대한 다국어 지원.

### 지원되는 언어

| 언어 | 언어 |
|--------|----------|
| `en` | 영어(기본값) |
| `ko` | 한국어 |
| `ja` | 일본어 |
| `zh` | 중국어 |
| `de` | 독일어 |
| `fr` | 프랑스어 |
| `es` | 스페인어 |

### 사용법

```python
from truthound.profiler import (
    set_locale,
    get_locale,
    get_message,
    translate as t,
    locale_context,
)

# Set global locale
set_locale("ko")

# Get translated message
msg = get_message("profiling_started")
print(msg)  # "프로파일링이 시작되었습니다"

# Short alias
msg = t("column_null_ratio", column="email", ratio=0.05)

# Context manager for temporary locale
with locale_context("ja"):
    msg = t("profiling_complete")
    print(msg)  # Japanese message
```

### 사용자 지정 메시지

```python
from truthound.profiler import register_messages, MessageCatalog

# Register custom messages
custom_messages = {
    "my_custom_key": "Custom message with {placeholder}",
}
register_messages("en", custom_messages)

# Load from file
from truthound.profiler import load_messages_from_file
load_messages_from_file("my_messages.yaml", locale="ko")
```

### I18n 예외

```python
from truthound.profiler import (
    I18nError,
    I18nAnalysisError,
    I18nPatternError,
    I18nTypeError,
    I18nIOError,
    I18nTimeoutError,
    I18nValidationError,
)

try:
    profile = profile_file("data.csv")
except I18nAnalysisError as e:
    # Error message is automatically localized
    print(e.localized_message)
```

---

## 증분 검증 <span id="incremental-validation"></span>

정확성을 위해 증분 프로파일링 결과 검증

### 검증기

| 검증기 | 목적 |
|-----------|---------|
| `ChangeDetectionAccuracyValidator` | 변경 감지 정확도 검증 |
| `SchemaChangeValidator` | 스키마 변경 감지 검사 |
| `StalenessValidator` | 프로필 신선도 검사 |
| `FingerprintConsistencyValidator` | 지문 일관성 검증 |
| `FingerprintSensitivityValidator` | 지문 민감도 검사 |
| `ProfileMergeValidator` | 프로파일 병합 검증 |
| `DataIntegrityValidator` | 데이터 무결성 검증 |
| `PerformanceValidator` | 성능 지표 검증 |

### 사용법

```python
from truthound.profiler import (
    IncrementalValidator,
    validate_incremental,
    validate_merge,
    validate_fingerprints,
    ValidationConfig,
)

# Validate incremental profiling
result = validate_incremental(
    old_profile=profile_v1,
    new_profile=profile_v2,
    new_data=lf_new,
)

if result.passed:
    print("Incremental profiling validated successfully")
else:
    for issue in result.issues:
        print(f"[{issue.severity}] {issue.message}")

# Validate merge operation
result = validate_merge(
    profile_a=part1_profile,
    profile_b=part2_profile,
    merged_profile=merged,
)

# Validate fingerprints
result = validate_fingerprints(
    fingerprints=[fp1, fp2, fp3],
    expected_columns=["email", "phone", "name"],
)
```

### 사용자 정의 검증기

```python
from truthound.profiler import BaseValidator, ValidatorProtocol

class MyCustomValidator(BaseValidator):
    name = "my_validator"
    category = ValidationCategory.DATA_INTEGRITY

    def validate(self, context: ValidationContext) -> list[ValidationIssue]:
        issues = []
        # Custom validation logic
        return issues

# Register validator
from truthound.profiler import validator_registry, register_validator
register_validator(MyCustomValidator())
```

### 검사 러너

```python
from truthound.profiler import ValidationRunner, ValidationConfig

config = ValidationConfig(
    validators=["change_detection", "schema_change", "staleness"],
    fail_fast=False,
    severity_threshold="medium",
)

runner = ValidationRunner(config)
result = runner.run(context)

print(f"Total issues: {result.total_issues}")
print(f"Critical: {result.critical_count}")
print(f"High: {result.high_count}")
print(f"Passed: {result.passed}")
```

---

## 설정 레퍼런스 <span id="configuration-reference"></span>

### ProfilerConfig

```python
@dataclass
class ProfilerConfig:
    """Configuration for profiling operations."""

    # Sampling
    sample_size: int | None = None    # None = use all data
    random_seed: int = 42

    # Analysis options
    include_patterns: bool = True     # Detect patterns in string columns
    include_correlations: bool = False  # Compute column correlations
    include_distributions: bool = True  # Include distribution stats

    # Performance tuning
    top_n_values: int = 10            # Top/bottom values to include
    pattern_sample_size: int = 1000   # Sample size for pattern matching
    correlation_threshold: float = 0.7

    # Pattern detection
    min_pattern_match_ratio: float = 0.8

    # Parallel processing
    n_jobs: int = 1
```

**참고**: 시간 초과 및 캐싱은 `ProcessTimeoutExecutor` 및 `ProfileCache` 클래스를 통해 별도로 처리됩니다.

### 환경 변수

| 변수 | 설명 | 기본값 |
|----------|-------------|---------|
| `TRUTHOUND_CACHE_DIR` | 캐시 디렉터리 | `.truthound/cache` |
| `TRUTHOUND_SAMPLE_SIZE` | 기본 샘플 크기 | `50000` |
| `TRUTHOUND_TIMEOUT` | 기본 시간 초과(초) | `120` |
| `TRUTHOUND_LOG_LEVEL` | 로깅 수준 | `INFO` |

---

## API 레퍼런스 <span id="api-reference"></span>

### 주요 기능

```python
import polars as pl
from truthound.profiler import DataProfiler, ProfilerConfig, profile_file, generate_suite
from truthound.profiler.generators import save_suite
from truthound.profiler.table_profiler import save_profile, load_profile

config = ProfilerConfig(sample_size=10_000)
profile = profile_file("data.csv", config=config)
profiler = DataProfiler(config=config)
profile = profiler.profile(pl.scan_csv("data.csv"))
save_profile(profile, "profile.json")
restored = load_profile("profile.json")
suite = generate_suite(
    restored, strictness="medium", include_categories=["schema", "completeness"],
    exclude_categories=None, min_confidence="medium", name="selected",
)
save_suite(suite, "rules.json", format="json")
```

`profile_dataframe`은 모듈 수준의 편의 함수입니다. 기존 `DataProfiler`에서 `profiler.profile(df.lazy())`을 사용하십시오. 사전 설정은 `SuiteGeneratorConfig`에 속하며 `preset` 인수는 `generate_suite`에 속하지 않습니다. Per-validator `suite.execute(..., timeout_seconds=...)`은 소유 된 네이티브 프로세스를 사용합니다. 호출 가능 및 검증기는 picklable이어야합니다. 스레드 타임 아웃은 종료를 주장하지 않으며 자동으로 계속 실행중인 작업을 다시 시도하지 않습니다.

### 데이터 형식

```python
class DataType(str, Enum):
    """Inferred logical data types for profiling."""

    # Basic types
    INTEGER = "integer"
    FLOAT = "float"
    STRING = "string"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    DATE = "date"
    TIME = "time"
    DURATION = "duration"

    # Semantic types (detected from patterns)
    EMAIL = "email"
    URL = "url"
    PHONE = "phone"
    UUID = "uuid"
    IP_ADDRESS = "ip_address"
    JSON = "json"

    # Identifiers
    CATEGORICAL = "categorical"
    IDENTIFIER = "identifier"

    # Numeric subtypes
    CURRENCY = "currency"
    PERCENTAGE = "percentage"

    # Korean specific
    KOREAN_RRN = "korean_rrn"
    KOREAN_PHONE = "korean_phone"
    KOREAN_BUSINESS_NUMBER = "korean_business_number"

    # Unknown
    UNKNOWN = "unknown"
```

### 엄격함 수준

```python
class Strictness(Enum):
    LOOSE = "loose"      # Permissive thresholds
    MEDIUM = "medium"    # Balanced defaults
    STRICT = "strict"    # Tight constraints
```

---

## 예제

### 기본 프로파일링 파이프 라인

```python
from truthound.profiler import (
    DataProfiler,
    ProfilerConfig,
    generate_suite,
)

# Configure profiler
config = ProfilerConfig(
    sample_size=100000,
    include_patterns=True,
)

# Profile data
profiler = DataProfiler(config=config)
profile = profile_file("sales_data.csv", config=config)

# Print summary
print(f"Dataset: {profile.name}")
print(f"Rows: {profile.row_count:,}")
print(f"Columns: {profile.column_count}")

for col in profile.columns:
    print(f"  {col.name}: {col.inferred_type.value}")
    print(f"    Null ratio: {col.null_ratio:.2%}")
    if col.detected_patterns:
        print(f"    Pattern: {col.detected_patterns[0].pattern}")

# Generate and save rules
from truthound.profiler.generators import save_suite
suite = generate_suite(profile)
save_suite(suite, "sales_rules.yaml", format="yaml")
```

### 대용량 파일 스트리밍

```python
from truthound.profiler import (
    StreamingPatternMatcher,
    AdaptiveAggregation,
)
import polars as pl

# Setup streaming matcher
matcher = StreamingPatternMatcher(
    aggregation_strategy=AdaptiveAggregation(),
)

# Process 10GB file in chunks
for chunk in pl.scan_csv("huge_file.csv").iter_slices(100000):
    for col in chunk.columns:
        matcher.process_chunk(chunk, col)

# Get final aggregated patterns
results = matcher.finalize()
```

### CI/CD 연동

```yaml
# .github/workflows/data-quality.yml
name: Data Quality Check

on: [push]

jobs:
  validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3

      - name: Generate validation rules
        run: |
          truthound quick-suite data/sample.csv \
            -o rules.yaml \
            --preset ci_cd \
            --strictness strict

      - name: Validate data
        run: |
          truthound check data/production.csv \
            --schema rules.yaml \
            --strict
```

---

## 스키마 버전 관리

프로파일러는 프로파일 직렬화를 위한 의미 버전 관리를 구현하여 버전 간에 이전 및 이전 호환성을 보장합니다.

### 버전 형식

```
major.minor.patch
```

- **major**: 마이그레이션을 요구하는 변경 내용
- **minor**: 새로운 기능, 이전 버전과 호환
- **patch**: 버그 수정, 완벽하게 호환

### 자동 마이그레이션

```python
from truthound.profiler import ProfileSerializer, SchemaVersion

serializer = ProfileSerializer()

# Load profile from any compatible version
profile = serializer.deserialize(old_profile_data)
# Automatically migrates from source version to current

# Save with current schema version
data = serializer.serialize(profile)
# Includes schema_version field for future compatibility
```

### 검사

```python
from truthound.profiler import SchemaValidator, ValidationResult

validator = SchemaValidator()
result = validator.validate(profile_data, fix_issues=True)

if result.result == ValidationResult.VALID:
    print("Profile data is valid")
elif result.result == ValidationResult.RECOVERABLE:
    print(f"Fixed issues: {result.warnings}")
    data = result.fixed_data
else:
    print(f"Invalid: {result.errors}")
```

---

## 관련 문서

- [스키마 진화](schema-evolution.md) - 스키마 버전 관리, 기록 및 모니터링
- [드리프트 감지](drift-detection.md) - 데이터 분포 변화 탐지
- [품질 점수](quality-scoring.md) - 데이터 품질 평가
- [검증기 가이드](../validators.md)
- [통계 기법](../statistical-methods.md)
- [체크포인트 & CI/CD](../checkpoints.md)
- [저장소 백엔드](../stores.md)
- [예제](../../tutorials/examples.md)
