# 핵심 함수

Truthound에서 데이터를 읽고 품질을 검사하거나 스키마·프로파일을 만드는 함수입니다.

## th.read()

다양한 소스에서 데이터를 읽어 Polars DataFrame으로 반환합니다. 내부적으로 `datasources.get_datasource()`를 사용합니다.

### 호출 형식

```python
def read(
    data: Any,
    sample_size: int | None = None,
    **kwargs: Any,
) -> pl.DataFrame:
```

### 매개변수

| 매개변수 | 타입 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `data` | `Any` | 필수 | 파일 경로, DataFrame, 딕셔너리 또는 DataSource |
| `sample_size` | `int` | `None` | 대용량 데이터에서 읽을 표본 크기(선택) |
| `**kwargs` | `Any` | - | `get_datasource()`에 전달할 추가 인수 |

### 지원하는 입력 타입

| 타입 | 설명 | 예시 |
|------|-------------|---------|
| `str` | 파일 경로 | `th.read("data.csv")` |
| `pl.DataFrame` | Polars DataFrame | `th.read(df)` |
| `pl.LazyFrame` | Polars LazyFrame | `th.read(lf)` |
| `dict` (데이터) | 열별로 구성한 데이터 | `th.read({"a": [1,2,3], "b": ["x","y","z"]})` |
| `dict` (설정) | "path" 키가 있는 설정 | `th.read({"path": "data.csv", "delimiter": ";"})` |
| `BaseDataSource` | DataSource 인스턴스 | `th.read(source)` |

### 반환값

`pl.DataFrame` 형식으로 읽은 데이터를 반환합니다.

### 예제

```python
import truthound as th

# Read from file path
df = th.read("data.csv")
df = th.read("data.parquet")
df = th.read("data.json")

# Read from raw data dict
df = th.read({"a": [1, 2, 3], "b": ["x", "y", "z"]})

# Read with config dict
df = th.read({"path": "data.csv", "delimiter": ";"})

# With sampling for large datasets
df = th.read("large_data.csv", sample_size=10000)

# Read from Polars DataFrame/LazyFrame (passthrough)
df = th.read(pl.DataFrame({"x": [1, 2, 3]}))

# With additional options
df = th.read("data.csv", has_header=False)
```

---

## th.check()

Truthound 3.0 커널에서 데이터를 검증하고 `ValidationRunResult`를 반환합니다.

### 호출 형식

```python
def check(
    data: Any = None,
    source: BaseDataSource | None = None,
    context: TruthoundContext | None = None,
    validators: list[str | Validator] | None = None,
    validator_config: dict[str, dict[str, Any]] | None = None,
    min_severity: str | Severity | None = None,
    schema: str | Path | Schema | None = None,
    auto_schema: bool = False,
    parallel: bool = False,
    max_workers: int | None = None,
    pushdown: bool | None = None,
    result_format: str | ResultFormat | ResultFormatConfig = ResultFormat.SUMMARY,
    catch_exceptions: bool = True,
    max_retries: int = 0,
    exclude_columns: list[str] | None = None,
) -> ValidationRunResult:
```

### 매개변수

| 매개변수 | 타입 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `data` | `Any` | `None` | 입력 데이터(DataFrame, 파일 경로, 딕셔너리) |
| `source` | `BaseDataSource` | `None` | 데이터베이스 연결에 사용할 DataSource. 지정하면 `data`보다 우선합니다. |
| `context` | `TruthoundContext` | `None` | 실행 산출물과 기준 데이터를 저장할 작업 공간·컨텍스트 지정 |
| `validators` | `list[str \| Validator]` | `None` | 실행할 검증기 목록. `None`이면 규칙에 따라 검증 모음을 자동으로 선택합니다. |
| `validator_config` | `dict` | `None` | 검증기별 설정 딕셔너리 |
| `min_severity` | `str \| Severity` | `None` | 결과에 포함할 최소 심각도 |
| `schema` | `Schema \| str \| Path` | `None` | 검증에 사용할 기준 스키마 |
| `auto_schema` | `bool` | `False` | 스키마 자동 학습 및 캐싱 |
| `parallel` | `bool` | `False` | DAG 기반 병렬 실행 사용 |
| `max_workers` | `int` | `None` | 병렬 실행의 최대 스레드 수 |
| `pushdown` | `bool` | `None` | SQL 소스에서 쿼리 푸시다운 사용 |
| `result_format` | `str \| ResultFormat \| ResultFormatConfig` | `SUMMARY` | 검증 결과의 상세 수준(VE-1) |
| `catch_exceptions` | `bool` | `True` | 예외가 발생한 검사를 격리하고 실행 계속(VE-5) |
| `max_retries` | `int` | `0` | 일시적인 실패에 대한 재시도 횟수(VE-5) |
| `exclude_columns` | `list[str]` | `None` | 모든 검증기에서 제외할 열 |

### 반환값

`ValidationRunResult`는 다음 정보를 담은 불변 객체입니다.

- `checks`: 개별 검사 실행 결과
- `issues`: 실행 중 발견한 검증 문제를 모은 목록
- `execution_issues`: 예외 격리로 기록된 검증기 실행 실패
- `execution_mode`: 검사에 실제 사용한 실행 방식
- `planned_execution_mode`: 실행 전 플래너가 선택한 전략
- `metadata`: 컨텍스트, 실행 계획, 산출물 메타데이터

### 예제

```python
import truthound as th
from truthound.types import ResultFormat, ResultFormatConfig, Severity

# Basic validation through the auto-suite
run = th.check("data.csv")
print(f"Checks: {len(run.checks)}")
print(f"Issues: {len(run.issues)}")
print(f"Planned mode: {run.planned_execution_mode}")
print(f"Actual mode: {run.execution_mode}")

# With specific validators
run = th.check("data.csv", validators=["null", "duplicate", "range"])

# With validator configuration
run = th.check(
    "data.csv",
    validators=["regex"],
    validator_config={"regex": {"patterns": {"email": r"^[\w.+-]+@[\w-]+\.[\w.-]+$"}}}
)

# Exclude columns from all validators
run = th.check("users.csv", exclude_columns=["first_name", "last_name"])

# Per-validator column exclusion via validator_config
run = th.check(
    "users.csv",
    validator_config={"unique": {"exclude_columns": ["first_name"]}}
)

# With schema validation
schema = th.learn("baseline.csv")
run = th.check("data.csv", schema=schema)

# With DataSource
from truthound.datasources.sql import PostgreSQLDataSource
source = PostgreSQLDataSource(table="users", host="localhost", database="mydb")
run = th.check(source=source)

# Filter by severity
run = th.check("data.csv", min_severity="medium")
critical_only = run.filter_by_severity(Severity.CRITICAL)

# Parallel execution for large datasets
run = th.check("data.csv", parallel=True, max_workers=4)

# Query pushdown for SQL sources
run = th.check(source=source, pushdown=True)

# Result format control (VE-1)
run = th.check("data.csv", result_format="boolean_only")  # Fastest, pass/fail only
run = th.check("data.csv", result_format=ResultFormat.COMPLETE)

# Fine-grained result format configuration
config = ResultFormatConfig(
    format=ResultFormat.COMPLETE,
    include_unexpected_rows=True,
    max_unexpected_rows=500,
    return_debug_query=True,
)
run = th.check("data.csv", result_format=config)

# Exception isolation with auto-retry (VE-5)
run = th.check("data.csv", catch_exceptions=True, max_retries=3)

# Work with structured issue and check results
for issue in run.issues:
    if issue.result:
        print(f"Elements: {issue.result.element_count}")
        print(f"Unexpected: {issue.result.unexpected_count} ({issue.result.unexpected_percent:.1%})")
    if issue.exception_info:
        print(f"Exception: {issue.exception_info.failure_category}")

# Reporter and docs helpers are available on the run result
# They are convenience facades that lazy-import outer reporter/datadocs services.
print(run.render(format="json"))
run.write("validation-run.json")
html = run.build_docs(title="Validation Overview")
```

---

## th.learn()

데이터에서 스키마를 학습합니다.

### 호출 형식

```python
def learn(
    data: Any = None,
    source: BaseDataSource | None = None,
    infer_constraints: bool = True,
    categorical_threshold: int = 20,
) -> Schema:
```

### 매개변수

| 매개변수 | 타입 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `data` | `Any` | `None` | 입력 데이터(파일 경로, DataFrame, 딕셔너리) |
| `source` | `BaseDataSource` | `None` | 데이터베이스 연결에 사용할 DataSource. 지정하면 `data`보다 우선합니다. |
| `infer_constraints` | `bool` | `True` | 최솟값·최댓값, 허용값 등 제약 조건 추론 |
| `categorical_threshold` | `int` | `20` | 범주형으로 취급할 고유값 개수의 상한 |

### 반환값

열별 정의를 담은 `Schema` 객체입니다.

### 예제

```python
import truthound as th

# Basic schema learning
schema = th.learn("baseline.csv")

# Without constraint inference (types only)
schema = th.learn("data.csv", infer_constraints=False)

# Custom categorical threshold
schema = th.learn("data.csv", categorical_threshold=50)

# Save schema to file
schema.save("schema.yaml")

# Use for validation
report = th.check("new_data.csv", schema=schema)

# From database using DataSource
from truthound.datasources.sql import SQLiteDataSource
source = SQLiteDataSource(database="mydb.db", table="users")
schema = th.learn(source=source)

# PostgreSQL example
from truthound.datasources.sql import PostgreSQLDataSource
source = PostgreSQLDataSource(table="users", host="localhost", database="mydb")
schema = th.learn(source=source)
```

---

## th.scan()

데이터에서 개인식별정보(PII)를 탐지합니다.

문자열 열마다 처음 1,000개의 비결측값을 검사합니다. 탐지 건수는 각 열 전체의 비결측값 수를 바탕으로 추정하므로 모든 행을 검사한 건수와 다를 수 있습니다. 스칼라 집계와 크기를 제한한 지연 표본 추출로 전체 프레임을 메모리에 올리지 않습니다. PyArrow를 설치한 경우 로컬 Parquet 파일은 단일 스레드에서 1,024행 단위로 읽고 동일한 점수 계산 방식을 사용합니다. 관련된 모든 행 그룹의 Parquet 푸터에 비결측값 수가 있으면 정확한 합계를 재사용하고, 각 열의 표본을 확보하는 즉시 해당 열의 읽기를 멈춥니다. 통계가 없으면 배치 단위로 끝까지 읽어 개수를 계산합니다. PyArrow가 없어도 지연 읽기를 사용할 수 있습니다. 읽기 버퍼나 개별 값이 큰 경우 메모리 사용량이 늘어나므로 프로세스 전체에 고정된 메모리 상한을 보장하지 않습니다.

### 호출 형식

```python
def scan(
    data: Any = None,
    source: BaseDataSource | None = None,
) -> PIIReport:
```

### 매개변수

| 매개변수 | 타입 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `data` | `Any` | `None` | 입력 데이터(파일 경로, DataFrame, 딕셔너리) |
| `source` | `BaseDataSource` | `None` | 데이터베이스 연결에 사용할 DataSource |

### 반환값

`PIIReport`에 개인식별정보 탐지 결과를 담아 반환합니다.

### 예제

```python
import truthound as th

# Basic PII scan
pii_report = th.scan("customers.csv")

# findings is a list of dicts
for finding in pii_report.findings:
    print(f"{finding['column']}: {finding['pii_type']} ({finding['confidence']}%)")

# Check if PII was detected
if pii_report.has_pii:
    print(f"Found {len(pii_report.findings)} columns with potential PII")

# Print formatted report
pii_report.print()

# From database
from truthound.datasources.sql import PostgreSQLDataSource
source = PostgreSQLDataSource(table="users", host="localhost", database="mydb")
pii_report = th.scan(source=source)
```

---

## th.mask()

DataFrame의 민감한 값을 마스킹합니다.

### 호출 형식

```python
def mask(
    data: Any = None,
    source: BaseDataSource | None = None,
    columns: list[str] | None = None,
    strategy: str = "redact",
    *,
    strict: bool = False,
) -> pl.DataFrame:
```

### 매개변수

| 매개변수 | 타입 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `data` | `Any` | `None` | 입력 데이터(파일 경로, DataFrame, 딕셔너리) |
| `source` | `BaseDataSource` | `None` | 데이터베이스 연결에 사용할 DataSource |
| `columns` | `list[str]` | `None` | 마스킹할 열. None이면 자동 탐지합니다. |
| `strategy` | `str` | `"redact"` | 마스킹 방식 |
| `strict` | `bool` | `False` | 지정한 열이 없을 때 오류 발생 |

### 마스킹 방식

| 방식 | 설명 | 예시 |
|----------|-------------|---------|
| `redact` | 별표로 치환 | `john@example.com` → `****` |
| `hash` | xxhash3 해시(16자) | `john@example.com` → `a8b9c0d1e2f3g4h5` |
| `fake` | 해시를 사용해 같은 입력을 항상 같은 가상 값으로 치환 | `john@example.com` → `user_a8b9c0d1@fake.com` |

### 반환값

마스킹한 값을 담은 `pl.DataFrame`입니다.

### 예제

```python
import truthound as th
import polars as pl

df = pl.read_csv("customers.csv")

# Auto-detect and mask PII
masked = th.mask(df)

# Specific columns
masked = th.mask(df, columns=["email", "phone", "ssn"])

# Hash strategy (deterministic)
masked = th.mask(df, strategy="hash")

# Fake data (for testing)
masked = th.mask(df, strategy="fake")

# Strict mode - fails if column doesn't exist
masked = th.mask(df, columns=["email"], strict=True)

# From file path
masked = th.mask("customers.csv", columns=["email"])
```

---

## th.profile()

데이터의 통계 프로파일을 생성합니다.

### 호출 형식

```python
def profile(
    data: Any = None,
    source: BaseDataSource | None = None,
) -> ProfileReport:
```

### 매개변수

| 매개변수 | 타입 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `data` | `Any` | `None` | 입력 데이터(파일 경로, DataFrame, 딕셔너리) |
| `source` | `BaseDataSource` | `None` | 데이터베이스 연결에 사용할 DataSource |

### 반환값

`ProfileReport`에 열별 통계를 담아 반환합니다.

### 예제

```python
import truthound as th

profile = th.profile("data.csv")

print(f"Rows: {profile.row_count}")
print(f"Columns: {profile.column_count}")
print(f"Size: {profile.size_bytes} bytes")

# columns is a list of dicts with column statistics
for col in profile.columns:
    print(f"{col['name']}:")
    print(f"  Type: {col['dtype']}")
    print(f"  Nulls: {col['null_pct']}")
    print(f"  Unique: {col['unique_pct']}")
    if 'min' in col:
        print(f"  Min: {col['min']}")
        print(f"  Max: {col['max']}")

# Print formatted report
profile.print()

# Export to JSON
json_output = profile.to_json(indent=2)
```

---

## truthound.drift의 compare() <span id="compare-in-truthounddrift"></span>

드리프트 비교 함수는 최상위 `truthound` 패키지 대신 `truthound.drift`에서 가져옵니다.

### 호출 형식

```python
from truthound.drift import compare

def compare(
    baseline: Any,
    current: Any,
    columns: list[str] | None = None,
    method: str = "auto",
    threshold: float | None = None,
    sample_size: int | None = None,
) -> DriftReport:
```

### 매개변수

| 매개변수 | 타입 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `baseline` | `Any` | 필수 | 비교 기준 데이터 |
| `current` | `Any` | 필수 | 비교할 현재 데이터 |
| `columns` | `list[str]` | `None` | 비교할 열. None이면 공통 열 전체를 비교합니다. |
| `method` | `str` | `"auto"` | 탐지 방법 |
| `threshold` | `float` | `None` | 사용자 지정 드리프트 임계값 |
| `sample_size` | `int` | `None` | 대용량 데이터에서 추출할 표본 크기 |

### 메서드

**통계 검정(p값 기준)**

| 방법 | 설명 | 열 타입 | 적합한 용도 |
|--------|-------------|-------------|----------|
| `auto` | 자료형에 따라 자동 선택 | 모든 타입 | 일반적인 사용(권장) |
| `ks` | 콜모고로프–스미르노프 검정 | 수치형만 지원 | 연속형 수치 데이터 |
| `psi` | 모집단 안정성 지수(PSI) | 수치형만 지원 | 머신러닝 모니터링 |
| `chi2` | 카이제곱 검정 | 범주형 | 범주형 |
| `cvm` | 크라메르–폰 미제스 검정 | 수치형만 지원 | 분포 꼬리의 변화 |
| `anderson` | 앤더슨–달링 검정 | 수치형만 지원 | 극단값 |

**발산 지표**

| 방법 | 설명 | 열 타입 | 적합한 용도 |
|--------|-------------|-------------|----------|
| `js` | 옌센–섀넌 발산 | 모든 타입 | 모든 분포 |
| `kl` | 쿨백–라이블러 발산 | 수치형만 지원 | 정보 이론 |

**거리 지표**

| 방법 | 설명 | 열 타입 | 적합한 용도 |
|--------|-------------|-------------|----------|
| `wasserstein` | 바서슈타인 거리(Earth Mover’s Distance) | 수치형만 지원 | 직관적인 거리 해석 |
| `hellinger` | 헬링거 거리 | 모든 타입 | 0에서 1 사이의 거리 |
| `bhattacharyya` | 바타차리야 거리 | 모든 타입 | 분류 오차의 경계 |
| `tv` | 총변동 거리 | 모든 타입 | 최대 확률 차이 |
| `energy` | 에너지 거리 | 수치형만 지원 | 위치·척도 변화 |
| `mmd` | 최대 평균 차이(MMD) | 수치형만 지원 | 고차원 데이터 |

> **주의:** `ks`, `psi`, `kl`, `wasserstein`, `cvm`, `anderson`, `energy`, `mmd`는 수치형 열에서만 사용할 수 있습니다.
> 비수치형 열에는 `method="auto"`, `method="chi2"`, `method="js"`, `method="hellinger"`, `method="bhattacharyya"`, `method="tv"` 중 하나를 사용하세요.

### 반환값

열별 드리프트 분석 결과를 담은 `DriftReport`입니다.

### 예제

```python
from truthound.drift import compare

# Basic comparison
drift = compare("baseline.csv", "current.csv")

if drift.has_high_drift:
    print("Significant drift detected!")
    for col_drift in drift.columns:
        if col_drift.result.drifted:
            print(f"  {col_drift.column}: {col_drift.result.method} = {col_drift.result.statistic:.4f}")

# Specific method (psi requires numeric columns)
drift = compare("train.csv", "prod.csv", method="psi", columns=["age", "income", "score"])

# KL divergence
drift = compare("baseline.csv", "current.csv", method="kl", columns=["age", "income"])

# Wasserstein distance (normalized)
drift = compare("baseline.csv", "current.csv", method="wasserstein", columns=["age", "income"])

# Cramér-von Mises (sensitive to tails)
drift = compare("baseline.csv", "current.csv", method="cvm", columns=["age", "income"])

# Anderson-Darling (most sensitive to tail differences)
drift = compare("baseline.csv", "current.csv", method="anderson", columns=["age", "income"])

# With custom threshold
drift = compare("old.csv", "new.csv", threshold=0.1)

# For large datasets, use sampling
drift = compare("big_train.csv", "big_prod.csv", sample_size=10000)

# Compare specific columns
drift = compare("baseline.csv", "current.csv", columns=["age", "income", "score"])

# Get drifted column names
drifted_cols = drift.get_drifted_columns()
print(f"Drifted columns: {drifted_cols}")
```

---

## DriftReport

`truthound.drift`의 `compare()`가 반환하는 보고서입니다.

### 정의

```python
from truthound.drift.report import DriftReport, ColumnDrift
from truthound.drift.detectors import DriftResult, DriftLevel

@dataclass
class DriftReport:
    """Complete drift detection report."""

    baseline_source: str
    current_source: str
    baseline_rows: int
    current_rows: int
    columns: list[ColumnDrift]
```

### 속성

| 속성 | 타입 | 설명 |
|----------|------|-------------|
| `has_drift` | `bool` | 드리프트가 발견된 열이 하나라도 있으면 True |
| `has_high_drift` | `bool` | 드리프트 수준이 HIGH인 열이 하나라도 있으면 True |

### 메서드

| 방법 | 반환값 | 설명 |
|--------|---------|-------------|
| `get_drifted_columns()` | `list[str]` | 드리프트가 감지된 열 이름 |
| `to_dict()` | `dict` | 딕셔너리로 변환 |
| `to_json(indent)` | `str` | JSON 문자열로 변환 |
| `print()` | `None` | 서식을 적용한 보고서를 표준 출력에 표시 |

### ColumnDrift

```python
@dataclass
class ColumnDrift:
    """Drift information for a single column."""

    column: str              # Column name
    dtype: str               # Data type
    result: DriftResult      # Drift detection result
    baseline_stats: dict     # Baseline statistics
    current_stats: dict      # Current statistics
```

### DriftResult

```python
@dataclass
class DriftResult:
    """Result of a drift detection test."""

    statistic: float         # Test statistic value
    p_value: float | None    # P-value (if applicable)
    threshold: float         # Threshold used for detection
    drifted: bool            # True if drift detected
    level: DriftLevel        # Drift severity level
    method: str              # Detection method used
    details: str | None      # Additional details
```

### DriftLevel 열거형

```python
from truthound.drift.detectors import DriftLevel

class DriftLevel(str, Enum):
    NONE = "none"      # No drift
    LOW = "low"        # Minor drift
    MEDIUM = "medium"  # Moderate drift
    HIGH = "high"      # Significant drift
```

### 사용 예제

```python
from truthound.drift import compare

drift = compare("baseline.csv", "current.csv")

# Check overall drift
print(f"Has drift: {drift.has_drift}")
print(f"Has high drift: {drift.has_high_drift}")

# Iterate columns
for col in drift.columns:
    r = col.result
    print(f"{col.column} ({col.dtype}):")
    print(f"  Method: {r.method}")
    print(f"  Statistic: {r.statistic:.4f}")
    print(f"  Level: {r.level.value}")
    print(f"  Drifted: {r.drifted}")

# Export
json_output = drift.to_json(indent=2)
dict_output = drift.to_dict()
```

---

## ResultFormat (VE-1)

Great Expectations의 `result_format` 매개변수와 마찬가지로, 검증 결과에 포함할 세부 정보의 수준을 정합니다.

### ResultFormat 열거형

```python
from truthound.types import ResultFormat

class ResultFormat(str, Enum):
    BOOLEAN_ONLY = "boolean_only"  # Only pass/fail flag
    BASIC = "basic"                # + observed_value, unexpected_count, samples
    SUMMARY = "summary"            # + value_counts, index_list (DEFAULT)
    COMPLETE = "complete"          # + full unexpected_list, unexpected_rows, debug_query
```

**수준별 추가 정보**

| 단계 | 결과 수준 | 수집 항목 |
|-------|-------|----------------|
| 1단계 | 항상 | `element_count`, `missing_count` |
| 2단계 | BASIC 이상 | `partial_unexpected_list` (표본) |
| 3단계 | SUMMARY 이상 | `partial_unexpected_counts` (값별 빈도) |
| 4단계 | COMPLETE | `unexpected_rows` DataFrame, `debug_query` |

### ResultFormatConfig

```python
from truthound.types import ResultFormatConfig

config = ResultFormatConfig(
    format=ResultFormat.SUMMARY,          # Detail level
    partial_unexpected_count=20,          # Max samples to collect
    include_unexpected_rows=False,        # Include full DataFrame of failing rows
    max_unexpected_rows=1000,             # Max rows in unexpected_rows
    include_unexpected_index=False,       # Include row indices
    return_debug_query=False,             # Include Polars query string
)

# Factory from any input type
config = ResultFormatConfig.from_any("complete")
config = ResultFormatConfig.from_any(ResultFormat.BASIC)
config = ResultFormatConfig.from_any(None)  # Returns default SUMMARY
```

---

## 타입 정의

### DataInput

```python
from truthound.types import DataInput

DataInput = Union[
    str,           # File path
    pl.DataFrame,  # Polars DataFrame
    pl.LazyFrame,  # Polars LazyFrame
    pd.DataFrame,  # pandas DataFrame (via Any)
    dict,          # Dictionary
]
```

### Severity

```python
from truthound.types import Severity

class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

# Severity supports comparison operators (custom __ge__, __gt__, __le__, __lt__)
Severity.HIGH > Severity.LOW      # True
Severity.MEDIUM >= Severity.LOW   # True
Severity.CRITICAL > Severity.HIGH # True
Severity.LOW < Severity.MEDIUM    # True
```

!!! info "INFO 심각도는 지원하지 않음"
    Truthound에서 가장 낮은 심각도는 `LOW`입니다. `INFO`는 정의되어 있지 않습니다.

## 관련 문서

- [스키마](schema.md) 클래스
- [검증기](validators.md) 인터페이스
- [데이터소스](datasources.md)와 데이터베이스 연결
- [CLI 레퍼런스](../cli/index.md)에서 같은 작업의 명령줄 사용법 확인
