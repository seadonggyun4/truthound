# 검증기 가이드

이 가이드는 Truthound의 Python API로 데이터를 검증하는 방법, 오류 처리, 전체 검증기 레퍼런스를 제공합니다.

검증기 목록을 지정하지 않고 `th.check(...)`를 호출하면 현재 컨텍스트, 스키마 정보, 입력 데이터에 맞춰 검증 모음을 구성합니다. Truthound 3.0이 등록된 검증기를 모두 실행하는 것은 아닙니다.

설치한 선택 의존성과 실행 환경에 따라 사용할 수 있는 검증기가 달라집니다. 현재 등록된 검증기와 카테고리는 레지스트리 조회 함수로 확인하세요.

`streaming` 카테고리는 스트리밍 모듈을 먼저 가져오지 않아도 레지스트리에서 조회할 수 있습니다. 결측값, 완전성, NaN, 범위, 양수 여부, IQR 기반 이상치를 검사합니다. 검증기는 `chunk_size`를 받아 청크 단위로 집계합니다. 이 카테고리를 선택해도 원격 브로커는 활성화되지 않습니다.

---

## 빠른 시작

```python
import truthound as th
from truthound.validators import list_categories, list_validators

# Basic validation with the auto-suite chosen for this input
run = th.check("data.csv")

# Inspect the registry-backed catalog for this environment
len(list_validators())   # Runtime validator count for this installation
len(list_categories())   # Registry-backed categories for this installation

# Specific validators only
run = th.check(df, validators=["null", "duplicate", "range"])

# With validator configuration
run = th.check(
    df,
    validators=["regex"],
    validator_config={"regex": {"pattern": r"^[A-Z]{3}-\d{4}$"}}
)
```

---

## 일반적인 사용 패턴

### 패턴 1: 여러 검증기 결합

```python
import truthound as th
from truthound.validators import (
    NullValidator,
    RegexValidator,
    CompletenessRatioValidator,
    BetweenValidator,
)

# Create validator instances
validators = [
    NullValidator(columns=["email", "phone"]),
    RegexValidator(pattern=r"^[\w.+-]+@[\w-]+\.[\w.-]+$", columns=["email"]),
    CompletenessRatioValidator(column="phone", min_ratio=0.95),
    BetweenValidator(min_value=0, max_value=150, columns=["age"]),
]

# Run validation
run = th.check(df, validators=validators)
```

### 패턴 2: 조건부 검증

```python
import polars as pl
from truthound.validators import ConditionalNullValidator, ExpressionValidator

# If status is "active", email must not be null
conditional_null = ConditionalNullValidator(
    column="email",
    condition=pl.col("status") == "active"
)

# Custom condition with expression
custom_check = ExpressionValidator(
    expression=(pl.col("end_date") > pl.col("start_date")),
    description="End date must be after start date"
)

run = th.check(df, validators=[conditional_null, custom_check])
```

### 패턴 3: 스키마 기반 검증

```python
import truthound as th

# Learn schema from baseline data
schema = th.learn("baseline.csv")

# Validate new data against schema
run = th.check("new_data.csv", schema=schema)

# Filter schema-specific issues
schema_issues = [i for i in run.issues if i.validator_name == "schema"]
```

### 패턴 4: 검증 결과 처리

```python
import truthound as th
from truthound.types import Severity

run = th.check("data.csv")

# Filter by severity
critical_issues = [i for i in run.issues if i.severity == Severity.CRITICAL]
high_issues = run.filter_by_severity(Severity.HIGH).issues

# Group by column
from collections import defaultdict
by_column = defaultdict(list)
for issue in run.issues:
    by_column[issue.column].append(issue)

# Group by validator
by_validator = defaultdict(list)
for issue in run.issues:
    by_validator[issue.validator_name or issue.issue_type].append(issue)

# Export to different formats
from truthound.reporters import JSONReporter, MarkdownReporter

json_output = JSONReporter().render(run)
markdown_output = MarkdownReporter().render(run)
```

### 패턴 5: 교차 테이블 검증

```python
import polars as pl
from truthound.validators import (
    ReferentialIntegrityValidator,
    CrossTableRowCountValidator,
)

# Load reference data
departments = pl.read_csv("departments.csv")

# Validate foreign key relationship
fk_validator = ReferentialIntegrityValidator(
    column="department_id",
    reference_data=departments,
    reference_column="id"
)

# Compare row counts
row_count_validator = CrossTableRowCountValidator(
    reference_data=departments,
    operator=">=",
    tolerance=0.0
)

run = th.check(employees_df, validators=[fk_validator, row_count_validator])
```

---

## 오류 처리

### ValidationIssue 구조

```python
from truthound.validators.base import ValidationIssue

# Each issue contains:
issue.column         # str: Affected column name
issue.issue_type     # str: Issue type (e.g., "null_value", "pattern_mismatch")
issue.count          # int: Number of affected rows
issue.severity       # Severity: LOW, MEDIUM, HIGH, CRITICAL
issue.details        # str | None: Human-readable description
issue.expected       # Any | None: Expected value
issue.actual         # Any | None: Actual value found
issue.sample_values  # list | None: Sample of problematic values
```

### 검사 오류 처리

```python
import truthound as th
from truthound.validators.base import (
    ValidationTimeoutError,
    ColumnNotFoundError,
)
from truthound.datasources.base import DataSourceError

try:
    run = th.check("data.csv", validators=["null", "regex"], catch_exceptions=False)
except ColumnNotFoundError as e:
    print(f"Column not found: {e.column}")
except ValidationTimeoutError as e:
    print(f"Validation timed out after {e.timeout}s")
except DataSourceError as e:
    print(f"Could not read data source: {e}")
```

### 검증기 개발 중 빠른 실패

```python
import truthound as th
from truthound.validators import NullValidator

# Default: isolate validator exceptions into execution_issues
run = th.check(
    df,
    validators=[NullValidator(column="missing_column")],
    catch_exceptions=True,
)
print(run.execution_issues)

# Fail fast: surface configuration/data errors directly
th.check(
    df,
    validators=[NullValidator(column="missing_column")],
    catch_exceptions=False,
)
```

---

## 문서 구조

이 디렉토리에 있는 문서들은 Truthound 검증기 시스템의 모든 측면을 다룬다:

| 문서 | 설명 |
|----------|-------------|
| **[index.md](index.md)** (이 문서) | 레지스트리에 등록된 검증기 카탈로그 개요 및 빠른 참조 |
| **[categories.md](categories.md)** | 런타임 레지스트리에 의해 노출된 현재 검증기 카테고리 |
| **[내장-in.md](built-in.md)** | 카테고리별 내장 검증기의 파라미터 참조 |
| **[사용자 정의-validators.md](custom-validators.md)** | SDK로 사용자 정의 검증기 개발 |
| **[기업-sdk.md](enterprise-sdk.md)** | 엔터프라이즈 SDK (샌드박스, 서명, 라이센싱) |
| **[security.md](security.md)** | ReDoS 보호, SQL 주입 예방 |
| **[i18n.md](i18n.md)** | 15개 언어에 대한 국제화 지원 |
| **[optimization.md](optimization.md)** | DAG 실행, 성능 최적화, 프로파일링 |

---

## 목차

1. [스키마 검증기](#1-schema-validators)
2. [완전성 검증기](#2-completeness-validators)
3. [고유성 검증기](#3-uniqueness-validators)
4. [분포 검증기](#4-distribution-validators)
5. [문자열 검증기](#5-string-validators)
6. [날짜·시간 검증기](#6-datetime-validators)
7. [집계 검증기](#7-aggregate-validators)
8. [교차표 검증기](#8-cross-table-validators)
9. [쿼리 검증기](#9-query-validators)
10. [멀티 컬럼 검증기](#10-multi-column-validators)
11. [표 검증기](#11-table-validators)
12. [공간 데이터 검증기](#12-geospatial-validators)
13. [드리프트 검증기](#13-drift-validators)
14. [이상 검증기](#14-anomaly-validators)
15. [DAG 기반 실행](#15-dag-based-execution)
16. [검증기 성능 프로파일링](#16-validator-performance-profiling)
17. [사용자 정의 검증 SDK](#17-custom-validator-sdk)
18. [ReDoS 보호](#18-redos-protection)
19. [국제화 (i18n)](#19-internationalization-i18n)
20. [분산 시간 초과](#20-distributed-timeout)

---

## 1. 스키마 검증기 <span id="1-schema-validators"></span>

스키마 검증기는 데이터 집합의 구조적 무결성을 검증하여 열 정의, 데이터 유형 및 관계가 지정된 제약 조건을 준수하도록 합니다.

### 1.1 ColumnExistsValidator

데이터 세트 내에서 지정된 열의 존재 여부를 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str]` | 존재하는 열 이름 |

```python
validator = ColumnExistsValidator(columns=["id", "name", "email"])
```

### 1.2 ColumnNotExistsValidator

지정된 열이 데이터 세트에 없는지 확인하여 더 이상 사용되지 않거나 민감한 필드의 포함을 방지할 수 있습니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str]` | 존재하지 않을 열 이름 |

### 1.3 ColumnCountValidator

데이터셋의 열 수가 기대한 개수와 일치하는지 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `exact_count` | `int \| None` | 정확한 예상 열 수 |
| `min_count` | `int \| None` | 최소 열 수 |
| `max_count` | `int \| None` | 최대 열 수 |

```python
# Exact count
validator = ColumnCountValidator(exact_count=10)

# Range
validator = ColumnCountValidator(min_count=5, max_count=20)
```

### 1.4 RowCountValidator

데이터 세트에 지정된 행 수가 포함되어 있는지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `exact_count` | `int \| None` | 정확한 예상 행 수 |
| `min_count` | `int \| None` | 최소 행 수 |
| `max_count` | `int \| None` | 최대 행 수 |

```python
# Exact count
validator = RowCountValidator(exact_count=1000)

# Range
validator = RowCountValidator(min_count=100, max_count=10000)
```

### 1.5 ColumnTypeValidator

열이 예상 데이터 형식에 부합하는지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 이름 |
| `expected_type` | `type[pl.DataType]` | 예상 Polars 데이터 유형 |

```python
validator = ColumnTypeValidator(column="age", expected_type=pl.Int64)
```

### 1.6 ColumnOrderValidator

열이 데이터 세트 내에서 지정된 순서로 표시되도록 합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `expected_order` | `list[str]` | 열 순서 예상됨 |
| `strict` | `bool` | True일 경우, 추가 열이 허용되지 않습니다. |

### 1.7 TableSchemaValidator

참조 사양에 대해 데이터 세트의 전체 스키마를 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `schema` | `dict[str, type]` | 매핑을 입력할 열 이름 |
| `strict` | `bool` | True이면 추가 열 거부 |

### 1.8 ColumnPairValidator

두 열 사이의 관계를 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column_a` | `str` | 첫 번째 열 |
| `column_b` | `str` | 두 번째 열 |
| `relationship` | `str` | 관계 유형 |

### 1.9 MultiColumnUniqueValidator

컬럼의 조합에 대한 고유성 보장(복합 키 검증)

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str]` | 복합 키를 형성하는 열 |

### 1.10 ReferentialIntegrityValidator

테이블 간의 외래 키 관계를 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 외래 키 열 |
| `reference_data` | `pl.DataFrame` | 참조 표 |
| `reference_column` | `str` | 참조의 기본 키 열 |

```python
validator = ReferentialIntegrityValidator(
    column="department_id",
    reference_data=departments_df,
    reference_column="id"
)
```

### 1.11 MultiColumnSumValidator

지정된 열의 합이 예상 값과 같음을 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str]` | 열 합계 |
| `expected_sum` | `float` | 예상 금액 |
| `tolerance` | `float` | 수락가능한 포용력 |

### 1.12 MultiColumnCalculationValidator

컬럼들 사이의 임의의 산술 관계를 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `expression` | `str` | 수학 표현 |
| `tolerance` | `float` | 수락가능한 포용력 |

### 1.13 ColumnPairInSetValidator

사전 정의된 집합 내에 열 값 쌍이 존재하는지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column_a` | `str` | 첫 번째 열 |
| `column_b` | `str` | 두 번째 열 |
| `valid_pairs` | `set[tuple]` | 유효한 쌍의 집합 (a, b) |

### 1.14 ColumnPairNotInSetValidator

금지된 집합 내에 열 값 쌍이 존재하지 않도록 합니다.

---

## 2. 완전성 검증기 <span id="2-completeness-validators"></span>

완전성 검증기는 데이터 값의 존재 및 유효성을 평가하고, null 값, 빈 문자열 및 누락된 정보의 기타 지표를 감지합니다.

### 2.1 NullValidator

지정된 열 내에서 null 값을 감지하고 보고합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str] \| None` | 대상 열 (없음 = 모두) |

### 2.2 NotNullValidator

지정된 열에 null 값이 포함되지 않도록 합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |

### 2.3 CompletenessRatioValidator

완성도 비율이 최소 임계값을 충족하는지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `min_ratio` | `float` | 최소 완전성 비율 (0.0-1.0) |

```python
validator = CompletenessRatioValidator(column="phone", min_ratio=0.95)
```

### 2.4 EmptyStringValidator

문자열 열에서 빈 문자열을 검색합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str] \| None` | 대상 문자열 열 |

### 2.5 WhitespaceOnlyValidator

공백 문자만 포함하는 값을 식별합니다.

### 2.6 ConditionalNullValidator

조건 논리에 따라 null 값을 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `condition` | `pl.Expr` | 조건을 정의하는 Polars 표현 |

```python
# If status is "active", email must not be null
validator = ConditionalNullValidator(
    column="email",
    condition=pl.col("status") == "active"
)
```

### 2.7 DefaultValueValidator

기본값 또는 자리 표시자 패턴과 일치하는 값을 검색합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `default_values` | `list` | 기본값으로 간주되는 값 |

### 2.8 NaNValidator

부동 소수점 열에서 NaN(숫자가 아님) 값을 검색합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str] \| None` | 대상 플로트 열 (없음 = 모든 플로트 열) |
| `mostly` | `float \| None` | 수락가능한 non-NaN 비율 |

```python
validator = NaNValidator(columns=["temperature", "humidity"])
```

### 2.9 NotNaNValidator

지정된 열에 NaN 값이 포함되지 않도록 합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |

### 2.10 NaNRatioValidator

NaN 비율이 허용 가능한 범위 내에 있는지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `max_ratio` | `float` | 최대 허용 NaN 비율 (0.0-1.0) |

```python
validator = NaNRatioValidator(column="sensor_reading", max_ratio=0.01)
```

### 2.11 InfinityValidator

숫자 열에서 무한대 값(양의 무한대 또는 음의 무한대)을 검색합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str] \| None` | 대상 숫자 열 |

```python
validator = InfinityValidator(columns=["calculation_result"])
```

### 2.12 FiniteValidator

모든 값이 유한한지 확인(NaN이 아니고 무한하지 않음)

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |

```python
validator = FiniteValidator(column="price")
```

---

## 3. 고유성 검증기 <span id="3-uniqueness-validators"></span>

고유성 검증기는 값의 구별을 확인하고 중복을 감지하고 기본 키 제약 조건을 검증합니다.

### 3.1 UniqueValidator

열의 모든 값이 고유한지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str] \| None` | 대상 열 (없음 = 모두) |

### 3.2 UniqueRatioValidator

고유 값 비율이 임계값을 충족하는지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `min_ratio` | `float` | 최소 고유 비율 |
| `max_ratio` | `float` | 최대 고유 비율 |

### 3.3 DistinctCountValidator

구분되는 값의 수를 검사합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `min_count` | `int \| None` | 최소 구별된 개수 |
| `max_count` | `int \| None` | 최대로 구별되는 개수 |

### 3.4 DuplicateValidator

지정된 열 내에서 중복된 값을 검색합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str] \| None` | 체크할 열 |

### 3.5 DuplicateWithinGroupValidator

지정된 그룹 내에서 중복된 것을 검색합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 중복 검사할 열 |
| `group_by` | `list[str]` | 열 그룹화 |

### 3.6 PrimaryKeyValidator

중복과 결측값이 없어야 한다는 기본 키 제약을 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 기본 키 열 |

### 3.7 CompoundKeyValidator

복합적인 기본 키 제약 조건을 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str]` | 복합 키를 형성하는 열 |

### 3.8 DistinctValuesInSetValidator

모든 고유한 값이 지정된 세트에 속하는지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `value_set` | `set` | 허용된 값 |

### 3.9 DistinctValuesEqualSetValidator

지정된 집합과 정확히 일치하는 고유한 값을 확인합니다.Validates that distinct values match a specified set.

### 3.10 DistinctValuesContainSetValidator

지정된 집합의 모든 원소가 데이터의 고유값에 포함되는지 검증합니다.

### 3.11 DistinctCountBetweenValidator

고유한 카운트가 범위 내에 있는지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `min_count` | `int` | 최소 구별된 개수 |
| `max_count` | `int` | 최대로 구별되는 개수 |

### 3.12 UniqueWithinRecordValidator

지정된 열이 각 레코드 내에서 고유한 값을 갖도록 합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str]` | 비교할 열 |

### 3.13 AllColumnsUniqueWithinRecordValidator

각 레코드 내의 모든 값이 고유한지 확인합니다.

---

## 4. 분포 검증기 <span id="4-distribution-validators"></span>

분포 검증기는 데이터의 통계적 속성을 분석하여 값이 예상 범위 내에 있는지 확인하고 예상 분포를 준수합니다.

### 4.1 BetweenValidator

값이 지정된 범위 내에 있는지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `min_value` | `float \| None` | 최소값 |
| `max_value` | `float \| None` | 최대값 |
| `inclusive` | `bool` | 경계 포함 (기본값: True) |

### 4.2 RangeValidator

열 이름(e.g., "age", "percentage", "rating")을 기반으로 예상 범위를 자동으로 감지합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| (매개 변수 없음) | - | 내장 KNOWN_RANGES 매핑 사용 |

**자동 감지 범위:**
- `age`: [0, 150]
- `percentage/percent/pct/rate/score`: [0, 100]
- `rating`: [0, 5]
- `year`: [1900, 2100]
- `month`: [1, 12]
- `day`: [1, 31]
- `hour`: [0, 23]
- `minute/second`: [0, 59]
- `price/quantity/count/amount`: [0, 없음]

### 4.3 PositiveValidator

모든 값이 엄격하게 양수(> 0)인지 확인합니다.

### 4.4 NonNegativeValidator

모든 값이 음수가 아님을 보장합니다(>= 0).

### 4.5 InSetValidator

값이 미리 정의된 집합에 속하는지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `value_set` | `set` | 허용된 값 |
| `mostly` | `float \| None` | 허용 패스 비율 |

### 4.6 NotInSetValidator

값이 금지된 세트에 속하지 않도록 합니다.

### 4.7 IncreasingValidator

값이 단조 증가하고 있음을 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `strict` | `bool` | #확실히 상승하면 true |

### 4.8 DecreasingValidator

값이 단조 감소하고 있는지 확인합니다.

### 4.9 OutlierValidator

IQR 방법을 사용하여 통계적 이상값을 감지합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `iqr_multiplier` | `float` | IQR 승수 (과태: 1.5) |

**수학 정의**:
```
IQR = Q3 - Q1
Lower Bound = Q1 - k × IQR
Upper Bound = Q3 + k × IQR
```

### 4.10 ZScoreOutlierValidator

Z-score 방법론을 사용하여 이상값을 감지합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `threshold` | `float` | Z점수 임계값 (기본값: 3.0) |

### 4.11 QuantileValidator

값이 지정된 분위수 경계 안에 있는지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `quantile` | `float` | 분위수 값(0.0~1.0) |
| `max_value` | `float` | 분위수에서 허용되는 최대 값 |

### 4.12 DistributionValidator

데이터가 예상 분포 패턴을 따르는지 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `distribution` | `str` | 기대하는 확률분포 유형 |

### 4.13 KLDivergenceValidator

Kullback-Leibler 발산을 사용하여 분포 유사도를 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `reference_distribution` | `dict` | 참조 확률 분포 |
| `threshold` | `float` | 최대 허용 KL 발산 |

**수학 정의**:
```
D_KL(P||Q) = Σ P(x) × log(P(x) / Q(x))
```

### 4.14 ChiSquareValidator

카이제곱 적합도 검정을 수행합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `expected_frequencies` | `dict` | 기대하는 빈도 분포 |
| `alpha` | `float` | 유의수준(기본값 0.05) |

### 4.15 MostCommonValueValidator

최빈값과 출현 빈도를 검사합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `expected_value` | `Any` | 가장 일반적인 값 |
| `min_frequency` | `float` | 최소 주파수 비율 |

---

## 5. 문자열 검증기 <span id="5-string-validators"></span>

문자열 검증기는 패턴 일치 및 형식 유효성 검사를 사용하여 텍스트 데이터의 형식, 구조 및 내용을 확인합니다.

### 5.1 RegexValidator

정규식 패턴에 대해 문자열을 검증합니다.

> **참고 :** `RegexValidator`은 필수인 `pattern` 파라미터를 필요로 하며 `BUILTIN_VALIDATORS`에서 **포함되지 않음**입니다. 지정된 패턴과 함께 명시적으로 사용되어야 합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `pattern` | `str` | 정규 표현식 패턴 (**required**) |
| `columns` | `list[str] \| None` | 대상 열 (없음 = 모든 문자열 열) |
| `match_full` | `bool` | 전체 문자열 일치 (기본값: True) |
| `case_insensitive` | `bool` | 대소문자 무시 (기본값: False) |
| `mostly` | `float \| None` | 허용 가능한 일치 비율 |

**사용법:**

```python
import truthound as th
from truthound.validators import RegexValidator

# Option 1: Pass validator instance directly
validator = RegexValidator(pattern=r"^[A-Z]{3}-\d{4}$")
report = th.check("data.csv", validators=[validator])

# Option 2: Apply to specific columns
validator = RegexValidator(
    pattern=r"^[A-Z]{3}-\d{4}$",
    columns=["product_code", "item_id"]
)
report = th.check("data.csv", validators=[validator])

# Option 3: Use by name with validator_config
report = th.check(
    "data.csv",
    validators=["regex"],
    validator_config={"regex": {"pattern": r"^[A-Z]{3}-\d{4}$"}}
)
```

### 5.2 RegexListValidator

여러 정규식 중 하나 이상과 일치하면 검증을 통과합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `patterns` | `list[str]` | 패턴 목록 |

### 5.3 NotMatchRegexValidator

값이 지정된 패턴과 일치하지 않는지 확인합니다.

### 5.4 NotMatchRegexListValidator

값이 목록의 패턴과 일치하지 않도록 합니다.

### 5.5 LengthValidator

문자열 길이 제약 조건 검증

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `min_length` | `int \| None` | 최소 길이 |
| `max_length` | `int \| None` | 최대 길이 |

### 5.6 EmailValidator

RFC 5322 패턴을 사용하여 이메일 주소 형식 검증

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |

### 5.7 UrlValidator

URL 형식 검사.

### 5.8 PhoneValidator

국제 지원으로 전화 번호 형식 검증.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `country_code` | `str \| None` | 국가 코드 예상 |

### 5.9 UuidValidator

UUID 형식 (버전 1-5)을 검사합니다.

### 5.10 IpAddressValidator

IPv4 및 IPv6 주소 형식을 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `version` | `int \| None` | IP 버전 (4 또는 6) |

### 5.11 FormatValidator

열 이름에 따라 일반적인 형식 형식을 자동으로 감지하고 검증합니다. 이 검증기는 기본 `th.check()` 유효성 검사에 포함되어 있으며 인식할 수 있는 이름의 열에 대한 패턴을 자동으로 감지합니다.

**열 이름 패턴을 기반으로 한 자동 감지 형식:**

| 형식 | 열 이름 패턴 |
|--------|---------------------|
| `email` | 이메일, 이메일, 메일 |
| `phone` | 전화, tel, 자동차, 세포, 팩시밀리 |
| `url` | URL, 링크, 웹사이트, href |
| `uuid` | guid, guid, guid, 뱃살, 남자 |
| `ip` | IP 주소, ip_address |
| `date` | 날짜, dob, 출생 |
| `code` | product_code, item_code, sku, part_number, model_number, serial_number, barcode, upc, ean |

**사용법:**

```python
import truthound as th

# Auto-detection: columns named "email", "product_code", etc. are validated
report = th.check("data.csv")  # Uses FormatValidator by default

# Explicit format validation
from truthound.validators import FormatValidator
validator = FormatValidator()
issues = validator.validate(lf)
```

**참고 :** 비표준 이름이 있는 열에서 사용자 지정 패턴 유효성 검사를 하려면, `RegexValidator`을 명시적으로 사용하거나 스키마에서 패턴을 정의하십시오.

```python
# Option 1: Use RegexValidator explicitly
from truthound.validators import RegexValidator
validator = RegexValidator(pattern=r"^[A-Z]{3}-\d{4}$")
report = th.check("data.csv", validators=[validator])

# Option 2: Use schema with pattern constraints
schema = th.learn("data.csv")
schema["my_column"].pattern = r"^[A-Z]{3}-\d{4}$"
report = th.check("data.csv", schema=schema)
```

### 5.12 JsonParseableValidator

문자열 값이 유효한 JSON인지 확인합니다.

### 5.13 JsonSchemaValidator

JSON 스키마에 대해 JSON 문자열을 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `schema` | `dict` | JSON 스키마 사양 |

### 5.14 AlphanumericValidator

값이 영숫자만 포함되도록 합니다.

### 5.15 ConsistentCasingValidator

일관된 케이싱 패턴(snake_case, camelCase 등)을 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `casing` | `str` | 예상된 케이싱 스타일 |

### 5.16 LikePatternValidator

`%` 및 `_` 와일드 카드와 일치하는 SQL LIKE 패턴.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `pattern` | `str` | 패턴 |

```python
validator = LikePatternValidator(column="code", pattern="PRD-%")
```

### 5.17 NotLikePatternValidator

값이 LIKE 패턴과 일치하지 않도록 합니다.

---

## 6. 날짜·시간 검증기 <span id="6-datetime-validators"></span>

날짜 시간 검증기는 시간 데이터 무결성을 확인하여 날짜와 시간이 예상 형식과 범위를 준수하도록 합니다.

### 6.1 DateFormatValidator

날짜 또는 날짜·시간 형식을 검사합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `format` | `str` | strptime 형식이 필요합니다 |

### 6.2 DateBetweenValidator

지정된 범위 내에서 날짜를 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `min_date` | `date \| datetime` | 최소 날짜 |
| `max_date` | `date \| datetime` | 최대 날짜 |

### 6.3 FutureDateValidator

날짜가 현재보다 이후인지 검사합니다.

### 6.4 PastDateValidator

날짜가 현재보다 이전인지 검사합니다.

### 6.5 DateOrderValidator

날짜 열 사이의 시간순서 검증

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `start_column` | `str` | 시작일 열 |
| `end_column` | `str` | 종료 날짜 열 |

```python
validator = DateOrderValidator(
    start_column="start_date",
    end_column="end_date"
)
```

### 6.6 TimezoneValidator

시간대 인식 날짜 시간 값을 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `expected_timezone` | `str \| None` | 예상 시간대 |

### 6.7 RecentDataValidator

데이터가 최근 항목을 포함하도록 합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 날짜 시간 열 |
| `max_age_days` | `int` | 일 수로 최대 나이 |

### 6.8 DatePartCoverageValidator

날짜 부품(일, 월, 시간)에 대한 적용 범위를 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 날짜 시간 열 |
| `date_part` | `str` | 체크할 날짜 부분 |
| `min_coverage` | `float` | 최소 커버리지 비율 |

### 6.9 GroupedRecentDataValidator

그룹별 데이터의 최신성을 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `datetime_column` | `str` | 날짜 시간 열 |
| `group_column` | `str` | 열 그룹화 |
| `max_age_days` | `int` | 그룹당 최대 나이 |

### 6.10 DateutilParseableValidator

dateutil을 사용하여 문자열을 날짜로 구문 분석할 수 있습니다.

---

## 7. 집계 검증기 <span id="7-aggregate-validators"></span>

집계 검증기는 전체 열에 대해 계산된 통계적 속성을 확인합니다.

### 7.1 MeanBetweenValidator

열의 평균이 지정 범위 안에 있는지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `min_value` | `float` | 최소 평균 |
| `max_value` | `float` | 최대 평균 |

### 7.2 MedianBetweenValidator

열의 중앙값이 지정 범위 안에 있는지 확인합니다.

### 7.3 StdBetweenValidator

범위 내에서 열 표준 편차를 검증합니다.

### 7.4 VarianceBetweenValidator

열의 분산이 지정 범위 안에 있는지 확인합니다.

### 7.5 MinBetweenValidator

열의 최솟값이 지정 범위 안에 있는지 확인합니다.

### 7.6 MaxBetweenValidator

열의 최댓값이 지정 범위 안에 있는지 확인합니다.

### 7.7 SumBetweenValidator

열의 합이 지정 범위 안에 있는지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `min_value` | `float` | 최소 합계 |
| `max_value` | `float` | 최대 합계 |

### 7.8 TypeValidator

열 데이터 형식을 집계 수준에서 검증합니다.

---

## 8. 테이블 간 검증기 <span id="8-cross-table-validators"></span>

교차 테이블 검증기는 여러 데이터 세트 간의 관계와 일관성을 확인합니다.

### 8.1 CrossTableRowCountValidator

테이블 사이의 행 카운트를 비교합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `reference_data` | `pl.DataFrame` | 참조 표 |
| `operator` | `str` | 비교 연산자 |
| `tolerance` | `float` | 수락가능한 포용력 |

### 8.2 CrossTableRowCountFactorValidator

표 사이의 행 개수 비율을 검사합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `reference_data` | `pl.DataFrame` | 참조 표 |
| `expected_factor` | `float` | 예상 비율 |
| `tolerance` | `float` | 수락가능한 포용력 |

### 8.3 CrossTableAggregateValidator

테이블 간에 집계된 통계를 비교합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `reference_data` | `pl.DataFrame` | 참조 표 |
| `aggregate` | `str` | 집계 함수 |
| `operator` | `str` | 비교 연산자 |

### 8.4 CrossTableDistinctCountValidator

테이블 간에 서로 다른 값의 개수를 비교합니다.

---

## 9. 쿼리 검증기 <span id="9-query-validators"></span>

쿼리 검증기는 SQL과 같은 식과 사용자 지정 쿼리를 통해 유연한 유효성 검사를 가능하게 합니다.

### 9.1 QueryValidator

쿼리 기반 유효성 검사의 기본 클래스입니다.

### 9.2 ExpressionValidator

Polars 표현식을 사용하여 검사합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `expression` | `pl.Expr` | Polars 표현 |
| `description` | `str` | 검사 설명 |

```python
validator = ExpressionValidator(
    expression=pl.col("price") > 0,
    description="Price must be positive"
)
```

### 9.3 QueryReturnsSingleValueValidator

쿼리가 정확히 하나의 값을 반환하도록 보장합니다.

### 9.4 QueryReturnsNoRowsValidator

쿼리가 행을 반환하지 않도록 합니다(위반을 찾는 데 유용함).

### 9.5 QueryReturnsRowsValidator

쿼리가 적어도 하나의 행을 반환하도록 합니다.

### 9.6 QueryResultMatchesValidator

쿼리 결과가 예상 값과 일치하는지 검사합니다.

### 9.7 QueryRowCountValidator

쿼리 결과 행 수를 검사합니다.

### 9.8 QueryRowCountRatioValidator

조건과 일치하는 행의 비율을 검사합니다.

### 9.9 QueryRowCountCompareValidator

쿼리 간에 행 카운트를 비교합니다.

### 9.10 QueryColumnValuesValidator

쿼리 결과에서 열 값을 검증합니다.

### 9.11 QueryColumnUniqueValidator

쿼리 결과 열 값이 고유한지 확인합니다.

### 9.12 QueryColumnNotNullValidator

쿼리 결과 열에 null이 없는지 확인합니다.

### 9.13 QueryAggregateValidator

쿼리에서 집계된 값을 검사합니다.

### 9.14 QueryGroupAggregateValidator

그룹 내에서 집계를 검증합니다.

### 9.15 QueryAggregateCompareValidator

쿼리들 사이의 집계를 비교합니다.

### 9.16 CustomExpressionValidator

사용자 지정 Polars 표현식 문자열을 사용하여 유효성 검사합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `expression_str` | `str` | 표현식을 문자열로 |

### 9.17 ConditionalExpressionValidator

조건적 논리로 표현식을 검증합니다.

### 9.18 MultiConditionValidator

여러 조건을 동시에 검사합니다.

### 9.19 RowLevelValidator

개별 행 수준에서 유효성 검사합니다.

---

## 10. 다중 열 검증기 <span id="10-multi-column-validators"></span>

다중 열 검증기는 동일한 데이터 세트 내에서 여러 열에 대한 관계와 제약 조건을 확인합니다.

### 10.1 MultiColumnValidator

다중 열 유효성 검사를위한 기본 클래스.

### 10.2 ColumnArithmeticValidator

컬럼 간의 산술 관계를 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str]` | 입력 열 |
| `operation` | `str` | 산술 연산 |
| `result_column` | `str` | 결과 열 |

### 10.3 ColumnSumValidator

여러 열의 합이 대상 열의 값과 일치하는지 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str]` | 열 합계 |
| `target_column` | `str` | 예상한 합계 열 |
| `tolerance` | `float` | 수락가능한 포용력 |

```python
validator = ColumnSumValidator(
    columns=["subtotal", "tax", "shipping"],
    target_column="total",
    tolerance=0.01
)
```

### 10.4 ColumnProductValidator

열 곱셈 관계를 검증합니다.

### 10.5 ColumnDifferenceValidator

열 간의 차이를 검사합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column_a` | `str` | 첫 번째 열 |
| `column_b` | `str` | 두 번째 열 |
| `expected_difference` | `float` | 예상된 차이 |

### 10.6 ColumnRatioValidator

열 간의 비율을 검사합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `numerator_column` | `str` | 숫자 열 |
| `denominator_column` | `str` | 지명자 열 |
| `expected_ratio` | `float` | 예상 비율 |
| `tolerance` | `float` | 수락가능한 포용력 |

### 10.7 ColumnPercentageValidator

%의 관계를 정의한다.

### 10.8 ColumnComparisonValidator

비교 관계(>, <, >=, <=, ==, !=)를 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column_a` | `str` | 첫 번째 열 |
| `column_b` | `str` | 두 번째 열 |
| `operator` | `str` | 비교 연산자 |

```python
validator = ColumnComparisonValidator(
    column_a="end_date",
    column_b="start_date",
    operator=">"
)
```

### 10.9 ColumnChainComparisonValidator

여러 열에 걸쳐 정렬된 관계를 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str]` | 순서대로 열 |
| `operator` | `str` | 비교 연산자 |

### 10.10 ColumnMaxValidator

열에 대한 최대 값을 식별합니다.

### 10.11 ColumnMinValidator

열 간에 최소 값을 식별합니다.

### 10.12 ColumnMeanValidator

여러 열의 평균을 검증합니다.

### 10.13 ColumnConsistencyValidator

열 간의 일관성 패턴을 검증합니다.

### 10.14 ColumnMutualExclusivityValidator

각 행에서 지정된 열 중 결측값이 아닌 열이 최대 한 개인지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str]` | 상호 배타적인 열 |

### 10.15 ColumnCoexistenceValidator

지정된 열이 함께 채워지거나 모두 결측값인지 확인합니다.

### 10.16 ColumnDependencyValidator

컬럼들 사이의 함수 종속성을 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `determinant_column` | `str` | 결정자 열 |
| `dependent_column` | `str` | 종속 열 |

### 10.17 ColumnImplicationValidator

조건부 영향을 검증합니다(A 다음 B인 경우).

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `antecedent` | `pl.Expr` | 조건식 |
| `consequent` | `pl.Expr` | 결과 표현식 |

### 10.18 ColumnCorrelationValidator

숫자 열 간의 상관 관계를 검사합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column_a` | `str` | 첫 번째 열 |
| `column_b` | `str` | 두 번째 열 |
| `min_correlation` | `float` | 최소 상관관계 |
| `max_correlation` | `float` | 최대 상관관계 |

### 10.19 ColumnCovarianceValidator

열 간의 공분산을 검사합니다.

### 10.20 MultiColumnVarianceValidator

여러 열에 분산을 검사합니다.

---

## 11. 테이블 검증기 <span id="11-table-validators"></span>

테이블 검증기는 전체 데이터 세트의 메타데이터 및 구조적 속성을 확인합니다.

### 11.1 TableValidator

테이블 수준 유효성 검사의 기본 클래스입니다.

### 11.2 TableRowCountRangeValidator

범위 내에서 행 수를 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `min_rows` | `int \| None` | 최소 행 수 |
| `max_rows` | `int \| None` | 최대 행 수 |

### 11.3 TableRowCountExactValidator

행 수를 정확히 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `expected_rows` | `int` | 예상된 행 수 |
| `tolerance` | `int` | 수락가능한 포용력 |

### 11.4 TableRowCountCompareValidator

참조 테이블과 행 수를 비교합니다.

### 11.5 TableNotEmptyValidator

테이블이 비어 있지 않은지 확인합니다.

### 11.6 TableColumnCountValidator

열 수를 검사합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `expected_count` | `int \| None` | 열 수 예상됨 |
| `min_count` | `int \| None` | 최소 열 수 |
| `max_count` | `int \| None` | 최대 열 수 |

### 11.7 TableRequiredColumnsValidator

필요한 컬럼이 있는지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `required_columns` | `list[str]` | 필수 열 이름 |

### 11.8 TableForbiddenColumnsValidator

금지된 열이 없는지 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `forbidden_columns` | `list[str]` | 금지된 열 이름 |

### 11.9 TableFreshnessValidator

데이터 신선도를 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `datetime_column` | `str` | 타임스탬프 열 |
| `max_age_hours` | `int` | 최대 시간 |

### 11.10 TableDataRecencyValidator

최근 데이터 존재 여부를 검사합니다.

### 11.11 TableUpdateFrequencyValidator

예상된 업데이트 빈도를 검사합니다.

### 11.12 TableSchemaMatchValidator

스키마와 명세를 일치시킵니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `expected_schema` | `dict` | 스키마 예상됨 |
| `strict` | `bool` | 추가 열 거부 |

### 11.13 TableSchemaCompareValidator

참조 테이블과 스키마를 비교합니다.

### 11.14 TableColumnTypesValidator

열 형식이 기대치와 일치하는지 검사합니다.

### 11.15 TableMemorySizeValidator

메모리 사용량을 검사합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `min_size_mb` | `float \| None` | MB의 최소 크기 |
| `max_size_mb` | `float \| None` | 최대 크기(MB) |

### 11.16 TableRowToColumnRatioValidator

행간 열 비율을 검증합니다.

### 11.17 TableDimensionsValidator

표 치수를 검사합니다(행 및 열).

---

## 12. 공간 데이터 검증기 <span id="12-geospatial-validators"></span>

지리 공간 검증기는 지리적 좌표와 공간 데이터 무결성을 확인합니다.

### 12.1 GeoValidator

Haversine 거리 계산을 통한 지리 공간 검증을 위한 기본 클래스

**해저신 포뮬러**:
```
a = sin²(Δlat/2) + cos(lat₁) × cos(lat₂) × sin²(Δlon/2)
c = 2 × atan2(√a, √(1-a))
d = R × c
```

### 12.2 LatitudeValidator

위도 값이 -90~90 범위인지 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 위도 열 |
| `min_lat` | `float` | 최소 위도 |
| `max_lat` | `float` | 최대 위도 |

### 12.3 LongitudeValidator

경도 값의 유효성 검사(-180 ~ 180).

### 12.4 CoordinateValidator

위도/경도 좌표 쌍을 검증합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `lat_column` | `str` | 위도 열 |
| `lon_column` | `str` | 경도 열 |

### 12.5 CoordinateNotNullIslandValidator

"null island" 좌표 (0, 0)를 검색합니다.

### 12.6 GeoDistanceValidator

좌표 쌍 사이의 거리를 확인합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `lat_column_a` | `str` | 첫 번째 위도 열 |
| `lon_column_a` | `str` | 첫 번째 경도 열 |
| `lat_column_b` | `str` | 두 번째 위도 열 |
| `lon_column_b` | `str` | 두 번째 경도 열 |
| `max_distance_km` | `float` | 최대 거리 |

### 12.7 GeoDistanceFromPointValidator

참조점으로부터의 거리 검증

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `lat_column` | `str` | 위도 열 |
| `lon_column` | `str` | 경도 열 |
| `reference_lat` | `float` | 기준 위도 |
| `reference_lon` | `float` | 참고 경도 |
| `max_distance_km` | `float` | 최대 거리 |

### 12.8 GeoBoundingBoxValidator

경계 상자 내에서 좌표를 검사합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `lat_column` | `str` | 위도 열 |
| `lon_column` | `str` | 경도 열 |
| `min_lat` | `float` | 최소 위도 |
| `max_lat` | `float` | 최대 위도 |
| `min_lon` | `float` | 최소 경도 |
| `max_lon` | `float` | 최대 경도 |

### 12.9 GeoCountryValidator

좌표의 유효성 검사는 한 국가의 경계 내에 있습니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `lat_column` | `str` | 위도 열 |
| `lon_column` | `str` | 경도 열 |
| `country_code` | `str` | ISO 국가 코드 |

---

## 13. 드리프트 검증기 <span id="13-drift-validators"></span>

드리프트 검증기는 참조 데이터와 현재 데이터 세트 간의 분포 변화를 감지하여 기계 학습 모델 입력과 데이터 파이프라인 무결성을 모니터링하는 데 필수적입니다.

**설치**: `pip install truthound[drift]`

### 13.1 DriftValidator

드리프트 감지를 위한 기본 클래스입니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `reference_data` | `pl.DataFrame` | 기본 데이터 세트 |

### 13.2 ColumnDriftValidator

단일 열 드리프트 감지를 위한 기본 클래스입니다.

### 13.3 KSTestValidator

콜모고로프–스미르노프 검정으로 수치 데이터의 분포 드리프트를 탐지합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `reference_data` | `pl.DataFrame` | 참조 데이터 |
| `p_value_threshold` | `float` | 유의수준(기본값 0.05) |
| `statistic_threshold` | `float \| None` | 선택적인 KS 통계 역치 |

**수학 정의**:
```
D = max|F_ref(x) - F_curr(x)|
```

D가 임계값을 초과하면 드리프트가 없다는 귀무가설을 기각합니다.

```python
validator = KSTestValidator(
    column="feature_value",
    reference_data=training_df,
    p_value_threshold=0.05
)
```

### 13.4 ChiSquareDriftValidator

범주형 분포 드리프트에 대한 치 제곱 테스트.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `reference_data` | `pl.DataFrame` | 참조 데이터 |
| `p_value_threshold` | `float` | 유의수준 |
| `min_expected_frequency` | `float` | 카테고리당 최소 예상 빈도 |

**수학 정의**:
```
χ² = Σ (O_i - E_i)² / E_i
```

### 13.5 WassersteinDriftValidator

바서슈타인 거리(Earth Mover’s Distance)로 수치 데이터의 드리프트를 탐지합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `reference_data` | `pl.DataFrame` | 참조 데이터 |
| `threshold` | `float` | 최대 허용 거리 |
| `normalize` | `bool` | 표준 편차로 정규화 |

Wasserstein 거리는 한 분포를 다른 분포로 변환하는데 필요한 최소 "작업"을 측정하여 데이터와 동일한 단위의 해석 가능한 메트릭을 제공합니다.

### 13.6 PSIValidator

모집단 안정성 지수(PSI)를 이용해 분포 드리프트를 관찰합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `reference_data` | `pl.DataFrame` | 참조 데이터 |
| `threshold` | `float` | PSI 임계값 (기본값: 0.25) |
| `n_bins` | `int` | 빈의 수 (기본값: 10) |
| `is_categorical` | `bool` | 범주형 열 플래그 |

**수학 정의**:
```
PSI = Σ (P_curr,i - P_ref,i) × ln(P_curr,i / P_ref,i)
```

**산업 표준 임계값**:
- PSI < 0.10: 뚜렷한 변화 없음
- 0.10 ≤ PSI < 0.25: 중간 수준의 변화(조사 권장)
- PSI ≥ 0.25: 큰 변화(조치 필요)

```python
validator = PSIValidator(
    column="credit_score",
    reference_data=baseline_df,
    threshold=0.25,
    n_bins=10
)
```

### 13.7 CSIValidator

PSI 분석 단위별 특성 안정성 지수.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `reference_data` | `pl.DataFrame` | 참조 데이터 |
| `threshold_per_bin` | `float` | PSI 한계점 당 |
| `n_bins` | `int` | 빈의 수 |

### 13.8 MeanDriftValidator

컬럼 평균에서의 드리프트를 감지합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `reference_data` | `pl.DataFrame` | 참조 데이터 |
| `threshold_pct` | `float \| None` | 백분율 임계값 |
| `threshold_abs` | `float \| None` | 절대 임계값 |

### 13.9 VarianceDriftValidator

열 분산 또는 표준 편차에서 드리프트를 검색합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `reference_data` | `pl.DataFrame` | 참조 데이터 |
| `threshold_pct` | `float` | 백분율 임계값 |
| `use_std` | `bool` | 분산 대신 표준 편차 사용 |

### 13.10 QuantileDriftValidator

지정한 분위수에서 드리프트를 감지합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `reference_data` | `pl.DataFrame` | 참조 데이터 |
| `quantiles` | `list[float]` | 관찰할 분위수 |
| `threshold_pct` | `float` | 백분율 임계값 |

### 13.11 RangeDriftValidator

값의 범위(최솟값과 최댓값)에서 드리프트를 감지합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `reference_data` | `pl.DataFrame` | 참조 데이터 |
| `threshold_pct` | `float` | 백분율 임계값 |
| `allow_expansion` | `bool` | 범위 확장 허용 |

### 13.12 FeatureDriftValidator

구성 가능한 방법으로 여러 특성의 드리프트 탐지.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str]` | 모니터링할 열 |
| `reference_data` | `pl.DataFrame` | 참조 데이터 |
| `method` | `str` | 검출 방법 (psi, ks, wasserstein, chi_square) |
| `threshold` | `float` | 드리프트 임계값 |
| `alert_on_any` | `bool` | 열 하나에서라도 드리프트가 감지되면 알림 |
| `min_drift_count` | `int` | 드리프트가 발생해야 하는 최소 열 수 |
| `categorical_columns` | `list[str]` | 범주형 열 목록 |

```python
validator = FeatureDriftValidator(
    columns=["age", "income", "credit_score"],
    reference_data=training_df,
    method="psi",
    threshold=0.15,
    alert_on_any=True
)
```

### 13.13 JSDivergenceValidator

Jensen-Shannon은 분포 유사성을 위해 분기합니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `reference_data` | `pl.DataFrame` | 참조 데이터 |
| `threshold` | `float` | 최대 JS 발산 |
| `is_categorical` | `bool` | 범주형 열 플래그 |

**수학 정의**:
```
JS(P||Q) = ½ D_KL(P||M) + ½ D_KL(Q||M)
where M = ½(P + Q)
```

옌센–섀넌 발산는 대칭적이고 [0, 1]로 제한되어 있어 서로 다른 크기의 분포를 비교하기에 적합하다.

---

## 14. 이상 탐지 검증기 <span id="14-anomaly-validators"></span>

Anomaly validator는 예상 동작에서 크게 벗어난 비정상적인 패턴, 이상값 및 데이터 포인트를 감지합니다. 이러한 검증기는 통계적 접근과 기계 학습 접근 방식을 모두 사용합니다.

**설치**: `pip install truthound[anomaly]`

### 14.1 AnomalyValidator

테이블의 전체 변칙성을 감지하는 기본 클래스입니다.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str] \| None` | 분석할 열 |
| `max_anomaly_ratio` | `float` | 최대 허용 변칙 비율 |

### 14.2 ColumnAnomalyValidator

단일 열 이상 감지를 위한 기본 클래스입니다.

### 14.3 IQRAnomalyValidator

구성 가능한 감도를 가진 사분위 범위 이상 감지.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `iqr_multiplier` | `float` | IQR 승수 (1.5=표준, 3.0=극단) |
| `max_anomaly_ratio` | `float` | 최대 변칙 비율 |
| `detect_lower` | `bool` | 하한 변칙을 감지 |
| `detect_upper` | `bool` | 상계 이상 감지 |

**수학 정의**:
```
IQR = Q3 - Q1
Lower Bound = Q1 - k × IQR
Upper Bound = Q3 + k × IQR
```

- k = 1.5: 표준 이상값(Tukey의 울타리)
- k = 3.0: 극단적인 이상값

```python
validator = IQRAnomalyValidator(
    column="transaction_amount",
    iqr_multiplier=1.5,
    max_anomaly_ratio=0.05
)
```

### 14.4 MADAnomalyValidator

이상치에 대한 중간 절대 편차 이상 감지.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `threshold` | `float` | 수정된 Z-점수 임계값 (기본값: 3.5) |
| `max_anomaly_ratio` | `float` | 최대 변칙 비율 |

**수학 정의**:
```
MAD = median(|X_i - median(X)|)
Modified Z-score = 0.6745 × (X - median(X)) / MAD
```

상수 0.6745는 MAD를 정규 분포의 표준 편차와 일치하게 합니다. MAD는 데이터가 이상값을 포함할 때 표준 편차보다 선호됩니다.

### 14.5 GrubbsTestValidator

반복적 단일 이상 검출을 위한 Grubbs의 테스트.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `alpha` | `float` | 유의수준(기본값 0.05) |
| `max_iterations` | `int` | 최대 반복 |
| `max_anomaly_ratio` | `float` | 최대 변칙 비율 |

**수학 정의**:
```
G = max|X_i - mean(X)| / std(X)
```

Grubbs 검정은 데이터가 대략 정규분포를 따른다고 가정하고 한 번에 이상치 한 개를 찾습니다. 검증기는 발견한 이상치를 제거한 뒤 다시 검정합니다. 더 이상 이상치가 없거나 최대 반복 횟수에 도달하면 중단합니다.

### 14.6 TukeyFencesValidator

이상값을 분류하기 위한 내부 및 외부 울타리가 있는 Tukey의 방법.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `detect_mild` | `bool` | 가벼운 이상값 보고 (k=1.5) |
| `detect_extreme` | `bool` | 극단적 이상값 보고 (k=3.0) |
| `max_anomaly_ratio` | `float` | 최대 변칙 비율 |

**울타리 정의**:
- 안 담: [Q1 - 1.5×IQR, Q3 + 1.5×IQR] — 밖에 온화한 이상치
- 외부 담: [Q1 - 3.0×IQR, Q3 + 3.0×IQR] — 밖에 극단적인 이상치

### 14.7 PercentileAnomalyValidator

설정 가능한 범위로 백분위수 기반 이상 감지.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `column` | `str` | 대상 열 |
| `lower_percentile` | `float` | 백분위수 감소 (기본값: 1.0) |
| `upper_percentile` | `float` | 상위 백분위수 (기본값: 99.0) |
| `max_anomaly_ratio` | `float` | 최대 변칙 비율 |

```python
validator = PercentileAnomalyValidator(
    column="response_time",
    lower_percentile=1,
    upper_percentile=99,
    max_anomaly_ratio=0.05
)
```

### 14.8 MahalanobisValidator

마할라노비스 거리를 이용한 다변량 이상 탐지.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str] \| None` | 분석할 열 |
| `threshold_percentile` | `float` | 카이제곱분포의 백분위수 임계값 |
| `use_robust_covariance` | `bool` | 강건한 공분산 추정 사용 |
| `max_anomaly_ratio` | `float` | 최대 변칙 비율 |

**수학 정의**:
```
D²_M(x) = (x - μ)ᵀ Σ⁻¹ (x - μ)
```

마할라노비스 거리는 변수 간의 상관 관계를 설명하며, 스케일 불변이다. 다변량 정상 데이터의 경우, 제곱 마할라노비스 거리는 치제곱 분포를 따르며, 자유도는 차원 수와 같다.

```python
validator = MahalanobisValidator(
    columns=["feature1", "feature2", "feature3"],
    threshold_percentile=97.5,
    use_robust_covariance=True
)
```

### 14.9 EllipticEnvelopeValidator

다변량 이상 검출을 위한 견고한 가우스 피팅.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str] \| None` | 분석할 열 |
| `contamination` | `float` | 예상 이상치 비율 |
| `max_anomaly_ratio` | `float` | 최대 변칙 비율 |

타원 봉투는 데이터에 대한 강력한 공분산 추정치에 적합하며 타원 결정 경계를 정의합니다. 이 경계 밖의 점은 변칙으로 분류됩니다. 대략 가우스 데이터에 가장 적합합니다.

### 14.10 PCAAnomalyValidator

주성분 분석 이상 검출을 위한 재구성 오류.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str] \| None` | 분석할 열 |
| `n_components` | `int \| float \| None` | 부품 수 |
| `error_percentile` | `float` | 오류 임계값 백분위수 |
| `max_anomaly_ratio` | `float` | 최대 변칙 비율 |

데이터를 주성분에 투영한 뒤 재구성 오차를 이용해 이상치를 찾습니다. 주요 분산 방향에서 크게 벗어나 재구성 오차가 큰 지점을 이상치로 분류합니다.

### 14.11 ZScoreMultivariateValidator

다변량 Z 점수 이상 탐지.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str] \| None` | 분석할 열 |
| `threshold` | `float` | Z점수 임계값 (기본값: 3.0) |
| `method` | `str` | 조합 방법 (모든, 모든, 평균) |
| `max_anomaly_ratio` | `float` | 최대 변칙 비율 |

**조합 방법**:
- `any`: 임계값을 초과하는 열의 예외
- `all`: 모든 열이 임계값을 초과하는 경우의 이상
- `mean`: 평균 Z점수가 임계값을 초과할 경우의 이례

### 14.12 IsolationForestValidator

효율적인 고차원 이상 검출을 위한 Isolation Forest.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str] \| None` | 분석할 열 |
| `contamination` | `float \| str` | 예상된 이상 비율 또는 "자동" |
| `n_estimators` | `int` | 나무의 수 (기본값: 100) |
| `max_samples` | `int \| float \| str` | 나무 당 샘플 |
| `random_state` | `int \| None` | 랜덤 시드 |
| `max_anomaly_ratio` | `float` | 최대 변칙 비율 |

Isolation Forest는 무작위로 피처를 선택하고 값을 분할하여 이상을 분리합니다. 이상점은 분리하기가 더 쉽고 경로 길이가 짧습니다. 이 방법은 계산적으로 효율적이며 특정 분포를 가정하지 않고 고차원 데이터에 적합합니다.

```python
validator = IsolationForestValidator(
    columns=["feature1", "feature2", "feature3"],
    contamination=0.05,
    n_estimators=100,
    random_state=42
)
```

### 14.13 LOFValidator

밀도 기반 이상 감지를 위한 로컬 이상 요소.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str] \| None` | 분석할 열 |
| `n_neighbors` | `int` | 이웃 수 (기본값: 20) |
| `contamination` | `float \| str` | 예상된 변칙적 비율 |
| `metric` | `str` | 거리 측정 지표 |
| `max_anomaly_ratio` | `float` | 최대 변칙 비율 |

LOF는 이웃점에 비해 점의 국소 밀도 편차를 측정합니다. 이웃점보다 밀도가 상당히 낮은 점은 이상치로 간주됩니다. 이 방법은 클러스터링된 데이터에서 로컬 이상치를 감지하는 데 탁월합니다.

### 14.14 OneClassSVMValidator

경계 기반 이상 감지를 위한 단일 클래스 지원 벡터 머신.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str] \| None` | 분석할 열 |
| `kernel` | `str` | 커널 유형 (rbf, 선형, 폴리, 시그모이드) |
| `nu` | `float` | 이상치 비율의 상한 |
| `gamma` | `str \| float` | 커널 계수 |
| `max_anomaly_ratio` | `float` | 최대 변칙 비율 |

SVM은 일반적인 데이터 주위에 있는 결정 경계를 학습합니다. 이 경계 밖의 점은 예외로 분류됩니다. 고차원 데이터에는 잘 작동하지만 트리 기반 방법보다 느릴 수 있습니다.

### 14.15 DBSCANAnomalyValidator

밀도 기반 이상 감지를 위한 DBSCAN 클러스터링.

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `columns` | `list[str] \| None` | 분석할 열 |
| `eps` | `float` | 이웃에게 최대 거리 |
| `min_samples` | `int` | 최소 클러스터 크기 |
| `metric` | `str` | 거리 측정 지표 |
| `max_anomaly_ratio` | `float` | 최대 변칙 비율 |

DBSCAN은 이상값을 클러스터에 속하지 않는 노이즈 포인트로 식별합니다. 이 방법은 임의의 모양의 클러스터를 발견하고 자동으로 클러스터 수를 결정할 수 있습니다.

```python
validator = DBSCANAnomalyValidator(
    columns=["x", "y"],
    eps=0.5,
    min_samples=5,
    max_anomaly_ratio=0.1
)
```

---

## 15. DAG 기반 실행 <span id="15-dag-based-execution"></span>

Truthound는 DAG(Directed Acyclic Graph) 기반 검증기 실행을 지원하여 여러 검증기를 통해 성능 향상을 위한 종속성 인식 병렬 처리를 가능하게 합니다.

### 15.1 개요

여러 개의 검증기를 실행할 때, Truthound는 자동으로 다음과 같은 작업을 수행할 수 있습니다.
- 검증기 간의 종속성 감지
- 독립적인 검증기를 묶어 병렬 실행
- 올바른 순서로 종속 검증기 실행
- 검증기 단계에 따라 실행 최적화

### 15.2 실행 단계

검증기는 최적의 실행 순서를 위해 자동으로 단계별로 분류됩니다.

| 단계 | 순서 | 설명 |
|-------|-------|-------------|
| SCHEMA | 1 | 열 구조 및 자료형 |
| COMPLETENESS | 2 | Null 감지, 필수 필드 |
| UNIQUENESS | 3 | 중복, 기본 키 |
| FORMAT | 4 | 문자열 패턴, 정규 표현식 |
| RANGE | 5 | 값의 범위와 분포 |
| STATISTICAL | 6 | 집계, 드리프트 및 이상 탐지 |
| CROSS_TABLE | 7 | 다중 테이블 관계 |
| CUSTOM | 8 | 사용자 정의 검증기 |

### 15.3 사용

```python
import truthound as th

# Enable parallel execution with th.check()
report = th.check("data.csv", parallel=True)

# With custom worker count
report = th.check("data.csv", parallel=True, max_workers=8)
```

### 15.4 고급 사용

```python
from truthound.validators.optimization import (
    ValidatorDAG,
    ParallelExecutionStrategy,
    AdaptiveExecutionStrategy,
)

# Create DAG manually
dag = ValidatorDAG()

# Add validators with explicit dependencies
dag.add_validator(schema_validator)
dag.add_validator(null_validator, dependencies={"schema"})
dag.add_validator(range_validator, dependencies={"null"})

# Build execution plan
plan = dag.build_execution_plan()

# Execute with parallel strategy
strategy = ParallelExecutionStrategy(max_workers=4)
result = plan.execute(lf, strategy)

print(f"Total issues: {len(result.all_issues)}")
print(f"Execution time: {result.total_duration_ms:.2f}ms")
```

### 15.5 실행 전략

| 전략 | 설명 | 권장 용도 |
|----------|-------------|----------|
| `SequentialExecutionStrategy` | 단일 스레드 실행 | 디버깅, 작은 데이터 세트 |
| `ParallelExecutionStrategy` | ThreadPoolExecutor 기반 | 대규모 데이터 세트, 많은 검증기 |
| `AdaptiveExecutionStrategy` | 검증기 개수를 기준으로 자동 선택 | 일반 사용 (기본값) |

### 15.6 사용자 지정 검증기 종속성

사용자 정의 검증기에서 종속성을 정의합니다.

```python
class MyValidator(Validator):
    name = "my_validator"
    category = "custom"
    dependencies = {"null", "schema"}  # Runs after null and schema
    provides = {"my_check"}            # Other validators can depend on this
    priority = 50                       # Lower = runs earlier within phase

    def validate(self, lf):
        ...
```

---

## 16. 검증기 성능 프로파일링 <span id="16-validator-performance-profiling"></span>

Truthound는 검증기의 성능을 측정하고 분석하는 포괄적인 프로파일링 기능을 제공합니다.

### 16.1 개요

프로파일링 프레임워크 트랙:
- **타이밍**: 평균, 중앙값, p50, p90, p95, p99 실행 시간
- **메모리**: 피크 사용량, 델타, GC 컬렉션
- **처리량**: 초당 처리되는 행 수
- **문제**: 실행당 발견된 유효성 검사 문제

### 16.2 기본 사용법

```python
from truthound.validators.optimization import (
    ValidatorProfiler,
    profile_validator,
)

# Simple profiling with context manager
with profile_validator(my_validator, rows_processed=10000) as ctx:
    issues = my_validator.validate(lf)
    ctx.set_issue_count(len(issues))

print(ctx.metrics.to_dict())
```

### 16.3 세션 기반 프로파일링

```python
from truthound.validators.optimization import ValidatorProfiler

profiler = ValidatorProfiler()
profiler.start_session("validation_run_1")

for validator in validators:
    with profiler.profile(validator, rows_processed=row_count) as ctx:
        issues = validator.validate(lf)
        ctx.set_issue_count(len(issues))

session = profiler.end_session()

# Get performance insights
slowest = profiler.get_slowest_validators(10)
memory_heavy = profiler.get_memory_intensive_validators(10)

# Export results
print(session.to_json())
print(profiler.to_prometheus())
```

### 16.4 프로파일러 모드

| 모드 | 설명 | 지표 |
|------|-------------|---------|
| `DISABLED` | 프로파일링 없음 (Zero 오버헤드) | None |
| `BASIC` | 시간만 측정 | 실행 시간 |
| `STANDARD` | 기본 모드 | 타이밍 + 메모리 |
| `DETAILED` | 전체 메트릭 + 스냅샷 | 모든 메트릭 + 실행당 스냅샷 |
| `DIAGNOSTIC` | 최대 세부사항 | 모든 메트릭 + 확장된 스냅샷 |

```python
from truthound.validators.optimization import ProfilerConfig, ValidatorProfiler

# Use detailed mode for debugging
profiler = ValidatorProfiler(ProfilerConfig.detailed())
```

### 16.5 데코레이터 기반 프로파일링

```python
from truthound.validators.optimization import profiled

class MyValidator(Validator):
    name = "my_validator"
    category = "custom"

    @profiled()
    def validate(self, lf):
        # Automatically profiled
        return issues
```

### 16.6 보고서 생성

```python
from truthound.validators.optimization import ProfilingReport

report = ProfilingReport(profiler)

# Text summary
print(report.text_summary())

# HTML report
html = report.html_report()
with open("profiling_report.html", "w") as f:
    f.write(html)

# Prometheus format (for monitoring integration)
prometheus_metrics = profiler.to_prometheus()
```

---

## 17. 사용자 정의 검증 SDK <span id="17-custom-validator-sdk"></span>

Truthound는 데코레이터, 유창한 빌더, 테스트 유틸리티 및 사전 구축된 템플릿을 갖춘 사용자 지정 검증기를 개발하기 위한 포괄적인 SDK를 제공합니다.

### 17.1 데코레이터 기반 개발

```python
from truthound.validators.sdk import custom_validator
from truthound.validators.base import Validator, StringValidatorMixin

@custom_validator(
    name="email_format",
    category="string",
    description="Validates email address format",
    tags=["format", "string", "email"],
)
class EmailFormatValidator(Validator, StringValidatorMixin):
    def validate(self, lf: pl.LazyFrame) -> list[ValidationIssue]:
        # Implementation
        ...
```

### 17.2 유창한 빌더 API

```python
from truthound.validators.sdk import ValidatorBuilder

validator = (
    ValidatorBuilder("null_check")
    .category("completeness")
    .for_numeric_columns()
    .check(lambda col, lf: lf.filter(pl.col(col).is_null()).collect().height)
    .with_issue_type("null_value")
    .with_severity("high")
    .build()
)
```

### 17.3 미리 만들어진 템플릿

| 템플릿 | 설명 |
|----------|-------------|
| `SimplePatternValidator` | Regex 패턴 매칭 |
| `SimpleRangeValidator` | 숫자 범위 유효성 검사 |
| `SimpleColumnValidator` | 단일 열 유효성 검사 |
| `SimpleAggregateValidator` | 통합 특성 검증 |

```python
from truthound.validators.sdk import SimplePatternValidator

validator = SimplePatternValidator(
    name="phone_format",
    pattern=r"\d{3}-\d{4}-\d{4}",
    description="Validates Korean phone format",
)
```

### 17.4 테스트 유틸리티

```python
from truthound.validators.sdk import ValidatorTestCase

class TestMyValidator(ValidatorTestCase):
    validator_class = MyValidator

    def test_valid_data(self):
        result = self.validate_with({"column": [1, 2, 3]})
        self.assert_no_issues(result)

    def test_invalid_data(self):
        result = self.validate_with({"column": [None, 2, None]})
        self.assert_has_issues(result, count=2)
```

---

## 18. ReDoS 보호 <span id="18-redos-protection"></span>

Truthound에는 정규 표현식 서비스 거부(ReDoS) 공격에 대한 포괄적인 보호 기능이 포함되어 있습니다.

### 18.1 Regex 안전 검사기

```python
from truthound.validators.security import RegexSafetyChecker, ReDoSRisk

checker = RegexSafetyChecker()
result = checker.analyze("(a+)+$")

print(result.risk)  # ReDoSRisk.CRITICAL
print(result.patterns)  # ["nested_quantifiers"]
```

### 18.2 위험 수준

| 수준 | 설명 | 작업 |
|-------|-------------|--------|
| `NONE` | 안전 패턴 | 허용 |
| `LOW` | 작은 복잡성 | 모니터링 허용 |
| `MEDIUM` | 중간 정도의 복잡성 | 검토 추천됨 |
| `HIGH` | 중대한 위험 | 대안을 고려 |
| `CRITICAL` | 위험 한 무늬 | 블록 또는 리팩터 |

### 18.3 안전 레귤러

```python
from truthound.validators.security import SafeRegexExecutor

executor = SafeRegexExecutor(timeout_seconds=1.0)
result = executor.execute(pattern, text)

if result.matched:
    print(result.groups)
else:
    print(result.error)  # Timeout or pattern error
```

### 18.4 복잡성 분석

```python
from truthound.validators.security import RegexComplexityAnalyzer

analyzer = RegexComplexityAnalyzer()
analysis = analyzer.analyze("(a|b)*c+d?")

print(analysis.complexity_score)  # 0-100
print(analysis.nesting_depth)
print(analysis.quantifier_count)
```

---

## 19. 국제화 (i18n) <span id="19-internationalization-i18n"></span>

Truthound 검증기 오류 메시지는 7 개 언어 (en, ko, ja, zh, de, fr, es)를 지원합니다.

### 19.1 지원되는 언어

| 코드 | 언어 |
|------|----------|
| `en` | 영어(기본값) |
| `ko` | 한국어 (Korean) |
| `ja` | 日本語 (일본어) |
| `zh` | 중국어(中文) |
| `de` | 독일어(Deutsch) |
| `fr` | 프랑스어(Français) |
| `es` | Español (스페인어) |

### 19.2 사용

```python
from truthound.validators.i18n import (
    set_validator_locale,
    get_validator_message,
    ValidatorMessageCode,
)

# Set locale
set_validator_locale("ko")

# Get localized message
msg = get_validator_message(
    ValidatorMessageCode.NULL_VALUES_FOUND,
    column="email",
    count=10,
)
# -> "'email' 컬럼에서 10개의 null 값이 발견되었습니다"
```

### 19.3 사용자 정의 카탈로그

```python
from truthound.validators.i18n import ValidatorMessageCatalog

catalog = (
    ValidatorMessageCatalog.builder("ko_formal")
    .add_null(values_found="'{column}' 항목에서 {count}건의 누락이 확인되었습니다")
    .add_unique(duplicates_found="'{column}' 항목에서 {count}건의 중복이 확인되었습니다")
    .build()
)
```

### 19.4 메시지 코드

| 분류 | 코드 |
|----------|-------|
| 결측값 | `NULL_VALUES_FOUND`, `NULL_COLUMN_EMPTY`, `NULL_ABOVE_THRESHOLD` |
| 고유 | `UNIQUE_DUPLICATES_FOUND`, `UNIQUE_COMPOSITE_DUPLICATES`, `UNIQUE_KEY_VIOLATION` |
| 유형 | `TYPE_MISMATCH`, `TYPE_COERCION_FAILED`, `TYPE_INFERENCE_FAILED` |
| 형식 | `FORMAT_INVALID_EMAIL`, `FORMAT_INVALID_PHONE`, `FORMAT_PATTERN_MISMATCH` |
| 범위 | `RANGE_OUT_OF_BOUNDS`, `RANGE_BELOW_MINIMUM`, `RANGE_ABOVE_MAXIMUM` |
| 시간 초과 | `TIMEOUT_EXCEEDED`, `TIMEOUT_PARTIAL_RESULT` |

---

## 20. 분산 시간 초과 <span id="20-distributed-timeout"></span>

Truthound는 분산된 검증 환경을 위한 시간 초과 관리를 제공합니다.

### 20.1 마감일 컨텍스트

```python
from truthound.validators.timeout import DeadlineContext

with DeadlineContext.from_seconds(60) as ctx:
    # Allocate budget for sub-operations
    budget = ctx.allocate(validators=40, reporting=15, cleanup=5)

    # Execute with deadline awareness
    result = validate_with_deadline(data, budget.validators)

    # Check remaining time
    if ctx.remaining_seconds < 10:
        # Use fast path
        ...
```

### 20.2 시간 초과 예산

```python
from truthound.validators.timeout import TimeoutBudget

budget = TimeoutBudget(total_seconds=120)

# Allocate time for operations
validation_budget = budget.allocate("validation", 60)
report_budget = budget.allocate("reporting", 30)

# Use allocated time
with budget.use("validation") as ctx:
    validate(data)

print(budget.get_summary())
```

### 20.3 오류 발생 시 기능을 일부 유지하는 방법

```python
from truthound.validators.timeout import (
    GracefulDegradation,
    DegradationPolicy,
)

degradation = GracefulDegradation(
    policy=DegradationPolicy.SAMPLE,
    sample_fraction=0.1,
)

# Execute with fallback
result = degradation.execute(operation, timeout=10)

if result.degraded:
    print(f"Used fallback: {result.policy}")
```

### 20.4 캐스케이드 시간 초과

```python
from truthound.validators.timeout import (
    CascadeTimeoutHandler,
    CascadePolicy,
)

handler = CascadeTimeoutHandler(
    total_timeout=60,
    policy=CascadePolicy.PROPORTIONAL,
)

# Execute with cascading timeouts
with handler.cascade() as cascade:
    result1 = cascade.execute("phase1", operation1, 20)
    result2 = cascade.execute("phase2", operation2, 30)
```

---

## 부록 A: 검증기 카테고리 요약

### `list_categories()`에서 조회할 수 있는 등록 카테고리

현재 설치 환경의 정확한 개수가 필요하면 실행 시점에 `list_validators(category=...)`을 사용하세요.

| 분류 | 의존성 | 설명 |
|----------|--------------|-------------|
| 스키마 | Core | 구조적 검증 |
| 완전성 | Core | 누락된 값 감지 |
| 고유성 | Core | 중복 및 키 유효성 검사 |
| 분포 | Core | 범위 및 통계 검사 |
| 문자열 | Core | 패턴 및 형식 유효성 검사 |
| 날짜 | Core | 일시적인 데이터 검증 |
| 집합 | Core | 통계 집계 검사 |
| 크로스 테이블 | Core | 다중 테이블 관계 |
| 쿼리 | Core | 식 기반 유효성 검사 |
| 다중 열 | Core | 열 관계 |
| 표 | Core | 테이블 메타데이터 검증 |
| 지리 공간 | Core | 지리 좌표 |
| 드리프트 | scipy | 분포 변경 감지 |
| 이례적인 | scipy, scikit-learn | 이상치 감지 |
| 사업규칙 | Core | 도메인별 유효성 검사(Luhn, IBAN, VAT) |
| 지역화 | Core | 국가·지역별 식별자(한국어, 일본어, 중국어) |
| ML 특징 | Core | 누설 탐지, 상관 분석 |
| 프로파일링 | Core | Cardinality, 엔트로피, 주파수 분석 |
| 참조 | Core | 외래 키와 부모 레코드가 없는 참조 검증 |
| 시계열 | Core | 갭 감지, 계절성, 추세 분석 |
| 개인정보 | Core | GDPR, CCPA, LGPD 준수 패턴 |

### Validator 레지스트리 외부 지원 모듈

| 분류 | 모듈 | 의존성 | 설명 |
|----------|---------|--------------|-------------|
| 보안 | 2 | Core | SQL 주입, ReDoS 보호 |
| 메모리 | 4 | Core | 메모리 인식 처리 알고리즘 |
| 최적화 | 6 | Core | DAG 오케스트레이션, 프로파일링 |
| i18n | 10 | Core | 다국어 오류 메시지 (7 개 언어) |
| 시간 초과 | 4 | Core | 분산된 시간 제한 관리 |
| SDK / 스캐폴딩 | 다양한 | Core | 사용자 정의 검증기와 플러그인 작성 도우미 |
| 스트리밍 | 다양한 | Core | 스트리밍 지향 검증기 도우미 |

---

## 부록 B: 설치 옵션

```bash
# Core validators only
pip install truthound

# With drift detection (adds scipy)
pip install truthound[drift]

# With anomaly detection (adds scipy and scikit-learn)
pip install truthound[anomaly]

# All optional dependencies
pip install truthound[all]
```

---

## 부록 C: 빠른 참조

### 일반적인 매개 변수

| 매개변수 | 유형 | 설명 | 기본값 |
|-----------|------|-------------|---------|
| `column` | `str` | 대상 열 이름 | 필수 |
| `columns` | `list[str]` | 여러 대상 열 | `None` (전체) |
| `mostly` | `float` | 최소 통과 비율 | `None` (100%) |
| `max_anomaly_ratio` | `float` | 최대 변칙 비율 | `0.1` |
| `reference_data` | `pl.DataFrame` | 기본 데이터 세트 | 필요한 (drift) |

### 심각도

| 심각도 | 설명 | 일반적인 비율 |
|----------|-------------|---------------|
| `LOW` | 사소한 문제 | < 1% |
| `MEDIUM` | 온건 한 염려 | 1-5% |
| `HIGH` | 중요 한 쟁점 | 5-10% |
| `CRITICAL` | 심각한 문제 | > 10% |

---

*문서 버전: 1.0.0* *마지막 업데이트: 2025년 12월*
