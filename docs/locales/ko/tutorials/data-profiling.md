# 데이터 프로파일링 실습

데이터의 분포와 자료형을 파악하고 관측한 특성에서 검증 규칙을 생성합니다.

## 개요

프로파일러는 통계 요약을 계산하고 적합한 검증 규칙을 제안합니다. 다음과 같은 작업에 사용할 수 있습니다.

- 검증 규칙을 정하기 전에 데이터의 품질 파악
- 드리프트 탐지에 필요한 기준 스키마 생성
- 데이터 특성에 맞는 검증 규칙 자동 생성

## 준비 사항

- Truthound 설치(`pip install truthound`)
- CSV, Parquet 또는 JSON 형식의 실습 파일

## 기본 프로파일링

### Python API 사용

`th.profile()`은 기본 통계를 담은 `ProfileReport`를 반환합니다.

```python
import truthound as th

# Profile a file - returns ProfileReport
profile = th.profile("data.csv")

# View summary
print(f"Rows: {profile.row_count}")
print(f"Columns: {profile.column_count}")
print(f"Size: {profile.size_bytes / 1024:.2f} KB")

# Column details (columns is a list of dicts)
# Note: Both 'null_pct'/'unique_pct' and 'null_count'/'unique_count' are available
for col in profile.columns:
    print(f"\n{col['name']} ({col['dtype']}):")
    print(f"  Null %: {col['null_pct']}")       # or col['null_count'] for count
    print(f"  Unique %: {col['unique_pct']}")   # or col['unique_count'] for count
    if col.get('min'):
        print(f"  Range: [{col['min']}, {col['max']}]")

# Print formatted report
profile.print()
```

### 명령줄 사용

```bash
# Basic profile
truthound profile data.csv

# Output as JSON
truthound profile data.csv --format json > profile.json

# Auto-profile with rule generation
truthound auto-profile data.csv -o profile.json
```

## DataProfiler로 상세 분석

열의 패턴과 열 간 상관관계를 살펴보려면 `DataProfiler`를 사용하세요.

```python
from truthound.profiler.table_profiler import DataProfiler
from truthound.profiler.base import ProfilerConfig
import polars as pl

# Configure profiler
config = ProfilerConfig(
    sample_size=10000,         # Sample for large datasets
    include_patterns=True,     # Detect patterns (email, phone, etc.)
    include_correlations=True, # Calculate correlations
    n_jobs=4,                  # Parallel processing threads
)

# Create profiler
profiler = DataProfiler(config=config)

# Profile data - returns TableProfile
df = pl.read_parquet("data.parquet")
table_profile = profiler.profile(df.lazy(), name="my_data")

# Access results
print(f"Row count: {table_profile.row_count}")
print(f"Duplicate rows: {table_profile.duplicate_row_count}")
print(f"Duration: {table_profile.profile_duration_ms:.2f}ms")

# Column profiles (TableProfile.columns is a tuple of ColumnProfile)
for col_profile in table_profile.columns:
    print(f"\n{col_profile.name}:")
    print(f"  Physical type: {col_profile.physical_type}")
    print(f"  Inferred type: {col_profile.inferred_type.value}")
    print(f"  Nulls: {col_profile.null_count} ({col_profile.null_ratio:.2%})")
    print(f"  Unique: {col_profile.distinct_count} ({col_profile.unique_ratio:.2%})")

    # Distribution stats for numeric columns
    if col_profile.distribution:
        dist = col_profile.distribution
        print(f"  Mean: {dist.mean:.2f}, Std: {dist.std:.2f}")
        print(f"  Range: [{dist.min}, {dist.max}]")

    # Detected patterns (email, phone, URL, etc.)
    if col_profile.detected_patterns:
        patterns = [p.pattern for p in col_profile.detected_patterns]
        print(f"  Detected patterns: {patterns}")
```

### 간편 함수

```python
from truthound.profiler.table_profiler import profile_file, profile_dataframe

# Profile from file - returns TableProfile
profile = profile_file("data.parquet")

# Profile DataFrame
import polars as pl
df = pl.read_csv("data.csv")
profile = profile_dataframe(df, name="my_data")

# Convert to dict for serialization
profile_dict = profile.to_dict()
```

### 테이블 분석기

분석기는 목적에 맞게 독립적으로 실행하거나 `DataProfiler`와 조합할 수 있습니다.

#### DuplicateRowAnalyzer

데이터셋에서 중복 행을 찾습니다.

```python
from truthound.profiler import DuplicateRowAnalyzer, ProfilerConfig

analyzer = DuplicateRowAnalyzer()
result = analyzer.analyze(df.lazy(), ProfilerConfig())

print(f"Duplicate rows: {result['duplicate_row_count']}")
print(f"Duplicate ratio: {result['duplicate_row_ratio']:.2%}")
```

#### MemoryEstimator

데이터셋이 사용하는 메모리를 추정합니다.

```python
from truthound.profiler import MemoryEstimator, ProfilerConfig

estimator = MemoryEstimator()
result = estimator.analyze(df.lazy(), ProfilerConfig())

size_mb = result["estimated_memory_bytes"] / (1024 * 1024)
print(f"Estimated memory: {size_mb:.2f} MB")
```

#### CorrelationAnalyzer

수치형 열의 쌍마다 상관관계를 계산합니다.

```python
from truthound.profiler import CorrelationAnalyzer, ProfilerConfig

# Configure correlation threshold
analyzer = CorrelationAnalyzer(threshold=0.5)
config = ProfilerConfig(correlation_threshold=0.5)
result = analyzer.analyze(df.lazy(), config)

for col1, col2, corr in result["correlations"]:
    direction = "positive" if corr > 0 else "negative"
    print(f"{col1} <-> {col2}: {corr:.3f} ({direction} correlation)")
```

#### 사용자 정의 TableAnalyzer 구현

`TableAnalyzer` 프로토콜을 구현하면 테이블 단위 분석을 추가할 수 있습니다.

```python
from truthound.profiler import TableAnalyzer, ProfilerConfig
import polars as pl

class RowCountAnalyzer(TableAnalyzer):
    """Custom analyzer for row count categorization."""
    name = "row_count_custom"

    def analyze(self, lf: pl.LazyFrame, config: ProfilerConfig) -> dict:
        row_count = lf.select(pl.len()).collect().item()
        return {
            "custom_row_count": row_count,
            "row_category": (
                "small" if row_count < 100
                else "medium" if row_count < 1000
                else "large"
            ),
        }

# Register custom analyzer with DataProfiler
profiler = DataProfiler()
profiler.add_table_analyzer(RowCountAnalyzer())
profile = profiler.profile(df.lazy(), name="custom_analysis")
```

## 검증 규칙 생성

### 프로파일에서 규칙 만들기

```bash
# Generate validation suite from profile
truthound generate-suite profile.json -o rules.yaml

# One-step: profile + generate suite
truthound quick-suite data.csv -o rules.yaml

# With specific categories
truthound quick-suite data.csv -o rules.yaml --categories completeness,uniqueness,range
```

### Python API 사용

```python
from truthound.profiler.suite_export import SuiteExporter
from truthound.profiler.table_profiler import profile_file

# Profile data
profile = profile_file("data.csv")

# Export as validation suite
exporter = SuiteExporter()
suite = exporter.export(profile)

# Save suite
suite.save("validation_suite.yaml")

# Use for validation
import truthound as th
report = th.check("new_data.csv", schema="validation_suite.yaml")
```

## 스키마 학습

### 제약 조건을 포함한 스키마 자동 학습

```python
import truthound as th

# Learn schema with constraint inference
schema = th.learn(
    "baseline.csv",
    infer_constraints=True,
    categorical_threshold=20  # Max unique values for categorical
)

# View inferred constraints
for col in schema.columns.values():
    print(f"{col.name}:")
    print(f"  Type: {col.dtype}")
    print(f"  Nullable: {col.nullable}")
    if col.min_value is not None:
        print(f"  Range: [{col.min_value}, {col.max_value}]")
    if col.allowed_values:
        print(f"  Allowed: {col.allowed_values}")

# Save schema
schema.save("schema.yaml")

# Validate new data against schema
report = th.check("new_data.csv", schema=schema)
```

### 기본 설정과 자동 캐시

```python
import truthound as th

# First run: learns and caches schema
report = th.check("data.csv", auto_schema=True)

# Subsequent runs: uses cached schema
report = th.check("data.csv", auto_schema=True)

# Cache is invalidated when file changes (based on fingerprint)
```

## 데이터 드리프트 탐지

두 데이터셋 사이의 분포 변화를 검사할 수 있습니다.
`truthound.drift`의 `compare()`는 데이터를 바로 비교하는 간편 함수입니다.
`ProfileComparator`를 사용하면 이미 계산한 프로파일을 비교하면서
검사 범위와 임계값을 세밀하게 조정할 수 있습니다.

### 간편 API인 `truthound.drift.compare()`

`compare()`로 기준 데이터와 현재 데이터를 비교합니다.

```python
from truthound.drift import compare

# Compare baseline and current data
drift = compare("train.csv", "production.csv")
print(drift)

if drift.has_drift:
    print("Data drift detected!")
    for col_drift in drift.columns:
        if col_drift.result.drifted:
            print(f"  - {col_drift.column}: {col_drift.result.method} = {col_drift.result.statistic:.4f}")

# Check for high drift
if drift.has_high_drift:
    print("WARNING: High drift detected!")

# Get list of drifted column names
drifted_cols = drift.get_drifted_columns()
print(f"Drifted columns: {drifted_cols}")
```

### 세부 설정을 지원하는 ProfileComparator

`ProfileComparator`에는 미리 계산해 둔 `TableProfile`을 전달합니다.

```python
from truthound.profiler import (
    DataProfiler,
    ProfileComparator,
    compare_profiles,
    DriftType,
    DriftSeverity,
    DriftThresholds,
)

# Generate profiles
profiler = DataProfiler()
baseline_profile = profiler.profile(baseline_df.lazy(), name="baseline")
current_profile = profiler.profile(current_df.lazy(), name="current")

# Compare using ProfileComparator
comparator = ProfileComparator()
comparison = comparator.compare(baseline_profile, current_profile)

print(f"Has Drift: {comparison.has_drift}")
print(f"Total Drifts: {comparison.drift_count}")

# Alternatively, use the convenience function
comparison = compare_profiles(baseline_profile, current_profile)
```

#### 드리프트 유형과 심각도로 필터링

```python
# Filter by drift type
completeness_drifts = comparison.get_by_type(DriftType.COMPLETENESS)
distribution_drifts = comparison.get_by_type(DriftType.DISTRIBUTION)
range_drifts = comparison.get_by_type(DriftType.RANGE)
cardinality_drifts = comparison.get_by_type(DriftType.CARDINALITY)

# Filter by severity
critical_drifts = comparison.get_by_severity(DriftSeverity.CRITICAL)
warning_drifts = comparison.get_by_severity(DriftSeverity.WARNING)
info_drifts = comparison.get_by_severity(DriftSeverity.INFO)

# Get specific column comparison
age_comparison = comparison.get_column("age")
if age_comparison and age_comparison.has_drift:
    for drift in age_comparison.drifts:
        print(f"  {drift.drift_type}: {drift.severity}")
```

#### 드리프트 임계값 설정

```python
# Configure sensitive thresholds
sensitive_thresholds = DriftThresholds(
    null_ratio_warning=0.01,   # 1% change triggers warning
    null_ratio_critical=0.05,
    mean_warning=0.05,
    mean_critical=0.1,
)

# Configure lenient thresholds
lenient_thresholds = DriftThresholds(
    null_ratio_warning=0.2,    # 20% change required for warning
    null_ratio_critical=0.5,
    mean_warning=0.3,
    mean_critical=0.5,
)

# Apply thresholds to comparator
comparator_sensitive = ProfileComparator(thresholds=sensitive_thresholds)
comparison = comparator_sensitive.compare(baseline_profile, current_profile)
```

#### 드리프트 보고서 생성

```python
# Generate text report
report = comparison.to_report()
print(report)

# Output includes:
# - Summary with drift counts by severity
# - Detailed breakdown of critical and warning drifts
# - Per-column change descriptions
```

### 탐지 방법 지정

```python
from truthound.drift import compare

# Auto-select based on data type (default, recommended)
drift = compare(baseline, current, method="auto")

# Kolmogorov-Smirnov test (numeric columns only)
drift = compare(baseline, current, method="ks")

# Population Stability Index (numeric columns only)
drift = compare(baseline, current, method="psi")

# Chi-square test (categorical columns)
drift = compare(baseline, current, method="chi2")

# Jensen-Shannon divergence (works with any column type)
drift = compare(baseline, current, method="js")

# Custom threshold
drift = compare(baseline, current, threshold=0.2)

# With sampling for large datasets
drift = compare(baseline, current, sample_size=10000)
```

> **참고**. `ks`와 `psi`는 수치형 열에서만 사용할 수 있습니다.
> 문자열과 같은 비수치형 열이 있다면 `--columns`로 수치형 열만 지정하거나
> `method="auto"`로 열별 탐지 방법을 자동 선택하세요.
>
> ```python
> # Compare only numeric columns with PSI
> drift = compare(baseline, current, method="psi", columns=["age", "salary", "score"])
> ```

`method="auto"`는 중첩된 `Struct`·`List` 열을
일관된 JSON 범주값으로 변환해 비교합니다. 객체 키의 순서만 바뀌면
드리프트로 판정하지 않지만, 중첩값이 달라진 경우에는 이를 감지할 수 있습니다.
원래 Polars 자료형은 `ColumnDrift.dtype`에 보존합니다.
`ks`나 `psi`를 명시할 때는 수치형 열이 필요합니다.

## 실무 활용

### 1. 검증 전에 프로파일링

새 데이터 소스에 검증 규칙을 정하기 전에 주요 특성을 확인하세요.

```python
import truthound as th
from truthound.profiler.table_profiler import profile_file

# Profile first to understand the data
profile = profile_file("new_dataset.csv")
print(f"Rows: {profile.row_count}, Columns: {profile.column_count}")

# Then set up appropriate validation
schema = th.learn("new_dataset.csv", infer_constraints=True)
schema.save("new_dataset_schema.yaml")
```

### 2. 대용량 데이터에서 표본 사용

```python
from truthound.profiler.table_profiler import DataProfiler
from truthound.profiler.base import ProfilerConfig

config = ProfilerConfig(
    sample_size=50_000,  # Profile 50K rows
    random_seed=42,       # Reproducible sampling
)
profiler = DataProfiler(config=config)
```

### 3. 프로파일을 저장해 이력 비교

```python
import json
from datetime import datetime
from truthound.profiler.table_profiler import profile_file

# Profile and save with timestamp
profile = profile_file("data.csv")
profile_dict = profile.to_dict()

filename = f"profiles/data_{datetime.now():%Y%m%d_%H%M%S}.json"
with open(filename, "w") as f:
    json.dump(profile_dict, f, indent=2, default=str)
```

### 4. 병렬 처리

열을 병렬로 분석하도록 설정할 수 있습니다.

```python
from truthound.profiler.table_profiler import DataProfiler
from truthound.profiler.base import ProfilerConfig

config = ProfilerConfig(
    n_jobs=4,  # Use 4 threads for parallel column profiling
)
profiler = DataProfiler(config=config)
```

## 결과 자료형과 설정

### ProfileReport (`th.profile`의 결과)

`th.profile()`이 반환하는 기본 보고서의 속성입니다.

| 속성 | 자료형 | 설명 |
|-----------|------|-------------|
| `source` | `str` | 자료의 파일 이름이나 데이터 이름 |
| `row_count` | `int` | 행 수 |
| `column_count` | `int` | 열 수 |
| `size_bytes` | `int` | 추정 크기(바이트) |
| `columns` | `list[dict]` | 열별 요약 딕셔너리. `name`, `dtype`, `null_pct`, `unique_pct`, `min`, `max`를 포함합니다. |

주요 메서드
- `print()`: 콘솔에 보고서를 출력합니다.
- `to_dict()`: 딕셔너리로 변환합니다.
- `to_json()`: JSON 문자열로 변환합니다.

### TableProfile (`DataProfiler`의 결과)

`DataProfiler.profile()`이 반환하는 상세 프로파일입니다.

| 속성 | 자료형 | 설명 |
|-----------|------|-------------|
| `name` | `str` | 테이블 또는 데이터셋 이름 |
| `row_count` | `int` | 행 수 |
| `column_count` | `int` | 열 수 |
| `estimated_memory_bytes` | `int` | 추정 메모리 |
| `columns` | `tuple[ColumnProfile]` | 상세 열 프로파일 |
| `duplicate_row_count` | `int` | 중복 행 수 |
| `duplicate_row_ratio` | `float` | 중복 행 비율 |
| `correlations` | `tuple` | 열 간 상관관계 쌍 |
| `profile_duration_ms` | `float` | 분석 소요 시간(밀리초) |

### ColumnProfile

열 하나에 대한 상세 프로파일입니다.

| 속성 | 자료형 | 설명 |
|-----------|------|-------------|
| `name` | `str` | 열 이름 |
| `physical_type` | `str` | 문자열로 표시한 Polars 자료형 |
| `inferred_type` | `DataType` | 이메일, URL, 전화번호 등 추론한 의미 유형 |
| `null_count` | `int` | 결측값 수 |
| `null_ratio` | `float` | 결측값 비율(0~1) |
| `distinct_count` | `int` | 서로 다른 값의 수 |
| `unique_ratio` | `float` | 고유값 비율 |
| `is_unique` | `bool` | 모든 값이 고유하면 참 |
| `is_constant` | `bool` | 모든 값이 같으면 참 |
| `distribution` | `DistributionStats` | 평균, 표준편차, 최솟값, 최댓값 등 수치 통계 |
| `top_values` | `tuple[ValueFrequency]` | 빈도가 높은 값 |
| `min_length` / `max_length` | `int` | 문자열의 최소·최대 길이 |
| `detected_patterns` | `tuple[PatternMatch]` | 탐지한 데이터 패턴 |
| `suggested_validators` | `tuple[str]` | 추천 검증기 |

### ProfilerConfig

프로파일러의 분석 범위와 동작을 설정합니다.

| 속성 | 자료형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `sample_size` | `int \| None` | `None` | 표본으로 추출할 행 수 |
| `random_seed` | `int` | `42` | 표본 추출 난수 시드 |
| `include_patterns` | `bool` | `True` | 패턴 탐지 여부 |
| `include_correlations` | `bool` | `False` | 상관관계 계산 여부 |
| `include_distributions` | `bool` | `True` | 분포 통계 계산 여부 |
| `top_n_values` | `int` | `10` | 빈도순 상위 N개 값 |
| `n_jobs` | `int` | `1` | 병렬 실행 스레드 수 |
| `correlation_threshold` | `float` | `0.7` | 보고할 상관관계의 최소 임계값 |

### TableAnalyzer 프로토콜

테이블 단위 분석기를 구현할 때 따르는 인터페이스입니다.

| 메서드 | 매개변수 | 반환형 | 설명 |
|--------|------------|--------|-------------|
| `analyze` | `lf: LazyFrame, config: ProfilerConfig` | `dict` | 분석을 실행하고 결과 반환 |

| 속성 | 자료형 | 설명 |
|-----------|------|-------------|
| `name` | `str` | 분석기 고유 이름 |

### DriftReport (`truthound.drift.compare`의 결과)

`compare()`가 반환하는 결과입니다.

| 속성 | 자료형 | 설명 |
|-----------|------|-------------|
| `baseline_source` | `str` | 기준 데이터 소스 이름 |
| `current_source` | `str` | 현재 데이터 소스 이름 |
| `baseline_rows` | `int` | 기준 데이터의 행 수 |
| `current_rows` | `int` | 현재 데이터의 행 수 |
| `columns` | `list[ColumnDrift]` | 열별 드리프트 결과 |

속성
- `has_drift`: 드리프트가 발견된 열이 하나 이상이면 참입니다.
- `has_high_drift`: 심각도가 높은 드리프트를 보이는 열이 있으면 참입니다.

주요 메서드
- `print()`: 콘솔에 보고서를 출력합니다.
- `to_dict()`: 딕셔너리로 변환합니다.
- `to_json()`: JSON 문자열로 변환합니다.
- `get_drifted_columns()`: 드리프트가 감지된 열의 이름을 반환합니다.

### ProfileComparison (`ProfileComparator`의 결과)

`ProfileComparator.compare()`는 비교 결과를 다음 속성으로 제공합니다.

| 속성 | 자료형 | 설명 |
|-----------|------|-------------|
| `has_drift` | `bool` | 드리프트 탐지 여부 |
| `drift_count` | `int` | 탐지한 드리프트의 총수 |
| `columns` | `list[ColumnComparison]` | 열별 비교 결과 |
| `all_drifts` | `list[Drift]` | 모든 드리프트를 하나로 모은 목록 |

주요 메서드
- `get_by_type(drift_type)`: `DriftType`에 따라 결과를 거릅니다.
- `get_by_severity(severity)`: `DriftSeverity`에 따라 결과를 거릅니다.
- `get_column(name)`: 해당 열의 비교 결과를 반환합니다.
- `to_report()`: 텍스트 보고서를 만듭니다.

### DriftType 열거형

| 값 | 설명 |
|-------|-------------|
| `COMPLETENESS` | 결측값 비율 변화 |
| `DISTRIBUTION` | 통계적 분포 변화 |
| `RANGE` | 최솟값·최댓값 변화 |
| `CARDINALITY` | 서로 다른 값의 개수 변화 |
| `UNIQUENESS` | 고유값 비율 변화 |

### DriftSeverity 열거형

| 값 | 설명 |
|-------|-------------|
| `INFO` | 작은 변화. 참고용 정보입니다. |
| `WARNING` | 검토가 필요할 수 있는 중간 수준의 변화 |
| `CRITICAL` | 대응이 필요할 가능성이 큰 변화 |

### DriftThresholds

드리프트 민감도를 결정하는 임계값입니다.

| 속성 | 자료형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `null_ratio_warning` | `float` | `0.05` | 결측값 비율 변화에 대한 경고 임계값 |
| `null_ratio_critical` | `float` | `0.1` | 결측값 비율 변화에 대한 치명적 변화 임계값 |
| `mean_warning` | `float` | `0.1` | 평균 변화율의 경고 임계값 |
| `mean_critical` | `float` | `0.2` | 평균 변화율의 치명적 변화 임계값 |

## CLI 명령

| 명령 | 설명 |
|---------|-------------|
| `truthound profile <file>` | 기본 프로파일 생성 |
| `truthound auto-profile <file>` | 패턴 탐지를 포함한 프로파일 생성 |
| `truthound generate-suite <profile>` | 프로파일에서 검증 규칙 생성 |
| `truthound quick-suite <file>` | 프로파일링과 규칙 생성을 한 번에 실행 |
| `truthound compare <baseline> <current>` | 기준 데이터와 현재 데이터의 드리프트 비교 |

## API 요약

데이터 프로파일링과 드리프트 비교에 사용할 수 있는 API는 다음과 같습니다.

| 용도 | 간편 API | 상세 API |
|----------|----------------|--------------|
| 기본 프로파일링 | `th.profile()` → `ProfileReport` | `DataProfiler.profile()` → `TableProfile` |
| 드리프트 탐지 | `truthound.drift.compare()` → `DriftReport` | `ProfileComparator.compare()` → `ProfileComparison` |
| 간편 함수 | - | `compare_profiles()` |

기본적인 분석은 간편 API로 시작하세요. 분석 파이프라인을 직접 구성하거나 임계값을 조정하고 스케줄러와 연동할 때는 세부 설정을 지원하는 API를 사용하세요.

## 다음 단계

- [사용자 정의 검증기](custom-validator.md)에서 학습한 패턴을 규칙으로 구현하세요.
- [운영 환경 설정](enterprise-setup.md)에서 프로파일링을 CI/CD에 연결하세요.
- [프로파일러 설정](../guides/configuration/profiler-config.md)에서 세부 옵션을 확인하세요.
- [활용 예제](examples.md)에서 추가 API 사용법을 살펴보세요.
