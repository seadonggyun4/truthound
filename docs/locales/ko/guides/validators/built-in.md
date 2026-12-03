# 내장 검증기 참조

Truthound 내장 검증기의 입력과 매개변수를 카테고리별로 정리했습니다.

---

## 목차

1. [스키마 검증기](#1-schema-validators) (15)
2. [완전성 검증기](#2-completeness-validators) (12)
3. [고유성 검증기](#3-uniqueness-validators) (17)
4. [분포 검증기](#4-distribution-validators) (15)
5. [문자열 검증기](#5-string-validators) (18)
6. [날짜·시간 검증기](#6-datetime-validators) (10)
7. [집계 검증기](#7-aggregate-validators) (8)
8. [교차표 검증기](#8-cross-table-validators) (5)
9. [쿼리 검증기](#9-query-validators) (19)
10. [멀티 컬럼 검증기](#10-multi-column-validators) (20)
11. [표 검증기](categories.md#table) (17)
12. [지리 공간 검증기](categories.md#geospatial) (13)
13. [드리프트 검증기](categories.md#drift) (14)
14. [이상 검증기](categories.md#anomaly) (17)
15. [참조 검증기](categories.md#referential) (13)
16. [시계열 검증기](categories.md#timeseries) (13)
17. [비즈니스 규칙 검증기](categories.md#business_rule) (7)
18. [프로파일링 검증기](categories.md#profiling) (7)
19. [지역화 검증기](categories.md#localization) (9)
20. [ML 특성 검증기](categories.md#ml_feature) (5)
21. [개인정보 검증기](categories.md#privacy) (15)

---

## 1. 스키마 검증기 <span id="1-schema-validators"></span>

수입: `from truthound.validators.schema import *`

### ColumnExistsValidator

지정된 열의 존재 여부를 검사합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str]` | 예 | - | 존재하는 열 이름 |

```python
validator = ColumnExistsValidator(columns=["id", "name", "email"])
```

### ColumnNotExistsValidator

지정된 열이 없는지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str]` | 예 | - | 존재하지 않을 열 이름 |

### ColumnCountValidator

열 수를 검사합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `exact_count` | `int \| None` | 아니요 | `None` | 예상 개수(정확히 일치) |
| `min_count` | `int \| None` | 아니요 | `None` | 최소 개수 |
| `max_count` | `int \| None` | 아니요 | `None` | 최대 카운트 |

```python
validator = ColumnCountValidator(min_count=5, max_count=20)
```

### RowCountValidator

행 수를 검사합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `exact_count` | `int \| None` | 아니요 | `None` | 예상 개수(정확히 일치) |
| `min_count` | `int \| None` | 아니요 | `None` | 최소 개수 |
| `max_count` | `int \| None` | 아니요 | `None` | 최대 카운트 |

### ColumnTypeValidator

열 데이터 형식 검증

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `expected_types` | `dict[str, str \| type[pl.DataType]]` | 예 | - | 매핑을 입력할 열 |

지원되는 유형 별칭: `"int"`, `"uint"`, `"float"`, `"numeric"`, `"string"`, `"bool"`, `"date"`, `"datetime"`, `"time"`.

```python
# Using Polars types directly
validator = ColumnTypeValidator(expected_types={
    "id": pl.Int64,
    "name": pl.String,
    "price": pl.Float64,
})

# Using type aliases
validator = ColumnTypeValidator(expected_types={
    "id": "int",           # Matches Int8, Int16, Int32, Int64
    "amount": "numeric",   # Matches any int, uint, or float
    "email": "string",     # Matches String, Utf8
})
```

### ColumnOrderValidator

열 순서를 검사합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `expected_order` | `list[str]` | 예 | - | 열 순서 예상됨 |
| `strict` | `bool` | 아니요 | `False` | 추가 칸 없음 |

### TableSchemaValidator

전체 스키마를 검사합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `schema` | `dict[str, type]` | 예 | - | 매핑을 입력할 열 |
| `strict` | `bool` | 아니요 | `False` | 추가 열 거부 |

### ColumnPairValidator

열 쌍 관계를 검증합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column_a` | `str` | 예 | - | 첫 번째 열 |
| `column_b` | `str` | 예 | - | 두 번째 열 |
| `relationship` | `str` | 예 | - | 관계 유형 |

### MultiColumnUniqueValidator

복합 키 고유성을 검증합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str]` | 예 | - | 복합 키를 형성하는 열 |

### ReferentialIntegrityValidator

외래 키 참조를 검사합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 외래 키 열 |
| `reference_data` | `pl.DataFrame` | 예 | - | 참조 표 |
| `reference_column` | `str` | 예 | - | 참조의 기본 키 |

```python
validator = ReferentialIntegrityValidator(
    column="department_id",
    reference_data=departments_df,
    reference_column="id"
)
```

### MultiColumnSumValidator

열의 합이 목표값과 일치하는지 검사합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str]` | 예 | - | 열 합계 |
| `expected_sum` | `float` | 예 | - | 예상된 금액 |
| `tolerance` | `float` | 아니요 | `0.0` | 수락가능한 포용력 |

### MultiColumnCalculationValidator

산술 관계를 검증합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `expression` | `str` | 예 | - | 수학 표현식 |
| `tolerance` | `float` | 아니요 | `0.0` | 수락가능한 포용력 |

### ColumnPairInSetValidator

열 값의 쌍이 허용 집합에 포함되는지 검증합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column_a` | `str` | 예 | - | 첫 번째 열 |
| `column_b` | `str` | 예 | - | 두 번째 열 |
| `valid_pairs` | `set[tuple]` | 예 | - | 유효한 (a, b) 쌍 |

### ColumnPairNotInSetValidator

열 값의 쌍이 금지 집합에 속하지 않는지 검사합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column_a` | `str` | 예 | - | 첫 번째 열 |
| `column_b` | `str` | 예 | - | 두 번째 열 |
| `invalid_pairs` | `set[tuple]` | 예 | - | 금지 (a, b) 쌍 |

---

## 2. 완전성 검증기 <span id="2-completeness-validators"></span>

수입: `from truthound.validators.completeness import *`

### NullValidator

null 값을 검색합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str] \| None` | 아니요 | `None` | 대상 열 (모두 없음) |

### NotNullValidator

결측값이 하나도 없는지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str] \| None` | 아니요 | `None` | 대상 열 (모두 없음) |

```python
# Single column
validator = NotNullValidator(columns=["email"])

# Multiple columns
validator = NotNullValidator(columns=["user_id", "username", "email"])

# All columns (default)
validator = NotNullValidator()
```

### CompletenessRatioValidator

최소 완성도를 검사합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `min_ratio` | `float` | 아니요 | `0.95` | 최소한도 완전성 (0.0-1.0) |
| `columns` | `list[str] \| None` | 아니요 | `None` | 대상 열 (모두 없음) |

```python
# Single column with custom ratio
validator = CompletenessRatioValidator(min_ratio=0.95, columns=["phone"])

# Multiple columns
validator = CompletenessRatioValidator(min_ratio=0.90, columns=["email", "phone"])
```

### EmptyStringValidator

빈 문자열을 검색합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str] \| None` | 아니요 | `None` | 대상 열 |

### WhitespaceOnlyValidator

공백만 포함하는 값을 검색합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str] \| None` | 아니요 | `None` | 대상 열 |

### ConditionalNullValidator

조건에 따라 null을 검사합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `condition` | `pl.Expr` | 예 | - | Polars 조건식 |

```python
# If status is "active", email must not be null
validator = ConditionalNullValidator(
    column="email",
    condition=pl.col("status") == "active"
)
```

### DefaultValueValidator

기본값/자리 지정자 값을 검색합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `default_values` | `list` | 예 | - | 기본값으로 간주 |

### NaNValidator

float 열에서 NaN 값을 검색합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str] \| None` | 아니요 | `None` | 목표 플로트 열 |
| `mostly` | `float \| None` | 아니요 | `None` | 최소 비 NaN 비율 |

### NotNaNValidator

NaN 값이 하나도 없는지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |

### NaNRatioValidator

최대 NaN 비율을 검사합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `max_ratio` | `float` | 예 | - | 최대 NaN 비율 (0.0-1.0) |

### InfinityValidator

무한대 값을 검색합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str] \| None` | 아니요 | `None` | 대상 숫자 열 |

### FiniteValidator

모든 값이 완료되었는지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |

---

## 3. 고유성 검증기 <span id="3-uniqueness-validators"></span>

수입: `from truthound.validators.uniqueness import *`

### UniqueValidator

열 값이 고유한지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str] \| None` | 아니요 | `None` | 대상 열 (없음 = 모두) |

### UniqueRatioValidator

고유한 값 비율을 검증합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `min_ratio` | `float` | 아니요 | `0.0` | 최소 고유 비율 |
| `max_ratio` | `float` | 아니요 | `1.0` | 최대 고유 비율 |

### DistinctCountValidator

다른 값 수를 검사합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `min_count` | `int \| None` | 아니요 | `None` | 최소 고유값 개수 |
| `max_count` | `int \| None` | 아니요 | `None` | 최대 고유값 개수 |

### DuplicateValidator

중복을 감지합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str] \| None` | 아니요 | `None` | 체크할 열 |

### DuplicateWithinGroupValidator

그룹 내에서 중복을 검색합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 열 검사 |
| `group_by` | `list[str]` | 예 | - | 열 그룹화 |

### PrimaryKeyValidator

기본 키의 고유성과 결측값 부재를 검증합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 기본 키 열 |

### CompoundKeyValidator

컴포지트 기본 키를 검사합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str]` | 예 | - | 복합 키를 형성하는 열 |

### DistinctValuesInSetValidator

모든 고유값이 지정한 집합에 포함되어야 합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `value_set` | `set` | 예 | - | 허용된 값 |

### DistinctValuesEqualSetValidator

고유값 집합이 지정된 집합과 정확히 일치해야 합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `value_set` | `set` | 예 | - | 예상 값 |

### DistinctValuesContainSetValidator

고유값 집합이 지정한 집합의 모든 원소를 포함해야 합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `value_set` | `set` | 예 | - | 필수 값 |

### DistinctCountBetweenValidator

고유값 개수가 지정 범위 안에 있는지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `min_count` | `int` | 예 | - | 최소 카운트 |
| `max_count` | `int` | 예 | - | 최대 조사 |

### UniqueWithinRecordValidator

각 행에 고유한 값입니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str]` | 예 | - | 비교할 열 |

### AllColumnsUniqueWithinRecordValidator

각 행 내에서 고유한 값입니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str] \| None` | 아니요 | `None` | 열 검사 (모두 없는 경우) |

### ColumnPairUniqueValidator

컬럼 쌍의 고유성.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column_a` | `str` | 예 | - | 첫 번째 열 |
| `column_b` | `str` | 예 | - | 두 번째 열 |

### ApproximateDistinctCountValidator

HyperLogLog개의 다양한 컨텐츠를

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `min_count` | `int \| None` | 아니요 | `None` | 최소 고유값 개수 |
| `max_count` | `int \| None` | 아니요 | `None` | 최대 고유값 개수 |
| `precision` | `int` | 아니요 | `14` | HLL 정밀 비트 |

### ApproximateUniqueRatioValidator

대략적인 비율입니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `min_ratio` | `float` | 아니요 | `0.0` | 최소 고유 비율 |
| `max_ratio` | `float` | 아니요 | `1.0` | 최대 고유 비율 |

---

## 4. 분포 검증기 <span id="4-distribution-validators"></span>

수입: `from truthound.validators.distribution import *`

### BetweenValidator

지정된 범위 내의 값입니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `min_value` | `float \| None` | 아니요 | `None` | 최소값 |
| `max_value` | `float \| None` | 아니요 | `None` | 최대값 |
| `inclusive` | `bool` | 아니요 | `True` | 경계 포함 |

### RangeValidator

열 이름을 기준으로 예상 범위를 자동 감지합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| (매개 변수 없음) | - | - | - | 내장 KNOWN_RANGES 매핑 사용 |

**자동 감지 범위:**
- `age`: [0, 150]
- `percentage/percent/pct/rate/score`: [0, 100]
- `rating`: [0, 5]
- `year`: [1900, 2100]
- `month`: [1, 12], `day`: [1, 31]
- `hour`: [0, 23], `minute/second`: [0, 59]
- `price/quantity/count/amount`: [0, 없음]

### PositiveValidator

모든 값 > 0. 모든 숫자 열에 자동으로 적용됩니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| (매개 변수 없음) | - | - | - | `NumericValidatorMixin`을 사용하여 숫자 열을 자동 감지합니다. |

```python
# Validates all numeric columns have positive values
validator = PositiveValidator()
issues = validator.validate(lf)
```

### NonNegativeValidator

모든 값 >= 0. 모든 숫자 열에 자동으로 적용됩니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| (매개 변수 없음) | - | - | - | `NumericValidatorMixin`을 사용하여 숫자 열을 자동 감지합니다. |

```python
# Validates all numeric columns have non-negative values
validator = NonNegativeValidator()
issues = validator.validate(lf)
```

### InSetValidator

값은 허용된 세트에 있어야 합니다. 모든 열에 적용됩니다(또는 `columns` kwarg를 통해 지정됨).

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `allowed_values` | `list[Any]` | 예 | - | 허용된 값의 목록 |

```python
validator = InSetValidator(allowed_values=["active", "inactive", "pending"])
issues = validator.validate(lf)
```

### NotInSetValidator

값은 금지 된 세트에 없어야합니다. 모든 열에 적용됩니다 (또는 `columns` kwarg를 통해 지정됨).

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `forbidden_values` | `list[Any]` | 예 | - | 금지된 값 목록 |

```python
validator = NotInSetValidator(forbidden_values=["N/A", "unknown", ""])
issues = validator.validate(lf)
```

### IncreasingValidator

값이 단조 증가합니다. 모든 숫자 열에 자동으로 적용됩니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `strict` | `bool` | 아니요 | `False` | 동일한 값 없음(No Equal Values) |

```python
# Check for monotonic increase across all numeric columns
validator = IncreasingValidator(strict=True)
issues = validator.validate(lf)
```

### DecreasingValidator

단조롭게 감소하는 값입니다. 모든 숫자 열에 자동으로 적용됩니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `strict` | `bool` | 아니요 | `False` | • 엄격하게 감소 (동등한 값 없음) |

```python
validator = DecreasingValidator()
issues = validator.validate(lf)
```

### OutlierValidator

IQR 기반 이상치 감지. 모든 숫자 열에 자동으로 적용됩니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `iqr_multiplier` | `float` | 아니요 | `1.5` | 경계값 계산에 사용할 사분위 범위 배수 |

```python
validator = OutlierValidator(iqr_multiplier=2.0)
issues = validator.validate(lf)
```

**공식:** `Bounds = [Q1 - k×IQR, Q3 + k×IQR]`

### ZScoreOutlierValidator

Z-점수 이상값 감지. 모든 숫자 열에 자동으로 적용됩니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `threshold` | `float` | 아니요 | `3.0` | 이상치 검출을 위한 Z-점수 임계값 |

```python
validator = ZScoreOutlierValidator(threshold=2.5)
issues = validator.validate(lf)
```

### QuantileValidator

분위수 경계를 검증합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `quantile` | `float` | 예 | - | 분위수(0.0~1.0) |
| `max_value` | `float` | 예 | - | 분위수에서 최대값 |

### DistributionValidator

분포 형태 유효성 검사.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `distribution` | `str` | 예 | - | 예상된 분포 |

### KLDivergenceValidator

KL 발산 임계값.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `reference_distribution` | `dict` | 예 | - | 참조 분포 |
| `threshold` | `float` | 예 | - | 최대 KL 발산 |

**공식:** `D_KL(P||Q) = Σ P(x) × log(P(x) / Q(x))`

### ChiSquareValidator

카이제곱 적합도 검정

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `expected_frequencies` | `dict` | 예 | - | 예상된 주파수 |
| `alpha` | `float` | 아니요 | `0.05` | 유의수준 |

### MostCommonValueValidator

최빈값 검증.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `expected_value` | `Any` | 예 | - | 가장 일반적인 값 |
| `min_frequency` | `float` | 아니요 | `0.0` | 최소 주파수 비율 |

---

## 5. 문자열 검증기 <span id="5-string-validators"></span>

수입: `from truthound.validators.string import *`

### RegexValidator

정규식 패턴 매칭

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `pattern` | `str` | **예** | - | Regex 패턴 |
| `columns` | `list[str] \| None` | 아니요 | `None` | 대상 열 |
| `match_full` | `bool` | 아니요 | `True` | 전체 문자열 일치 |
| `case_insensitive` | `bool` | 아니요 | `False` | 대소문자 무시 |
| `mostly` | `float \| None` | 아니요 | `None` | 허용 가능한 일치 비율 |

> **참고:** `RegexValidator`에는 `pattern` 인수가 필수이며 `BUILTIN_VALIDATORS`에 등록되지 않습니다.

```python
validator = RegexValidator(pattern=r"^[A-Z]{3}-\d{4}$")
```

### RegexListValidator

여러 패턴 중 하나 이상과 일치하면 통과합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `patterns` | `list[str]` | 예 | - | 패턴 목록 |

### NotMatchRegexValidator

패턴과 일치해서는 안됩니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `pattern` | `str` | 예 | - | 금지된 패턴 |

### NotMatchRegexListValidator

어떤 패턴과도 일치하지 않아야 합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `patterns` | `list[str]` | 예 | - | 금지된 패턴 |

### LengthValidator

문자열 길이 제약 조건

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `min_length` | `int \| None` | 아니요 | `None` | 최소 길이 |
| `max_length` | `int \| None` | 아니요 | `None` | 최대 길이 |

### EmailValidator

RFC 5322 이메일 형식.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |

### UrlValidator

URL 형식 유효성 검사.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |

### PhoneValidator

전화 번호 형식.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `country_code` | `str \| None` | 아니요 | `None` | 국가 코드 예상 |

### UuidValidator

UUID 형식 (v1-v5).

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |

### IpAddressValidator

IPv4 주소 형식.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `version` | `int \| None` | 아니요 | `None` | IP 버전 (4 또는 6) |

### Ipv6AddressValidator

IPv6 주소 형식.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |

### FormatValidator

열 이름으로 포맷을 자동 감지합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str] \| None` | 아니요 | `None` | 대상 열 |

**자동 감지된 형식:**
- `email` - 이메일, 이메일, 메일
- `phone` - 전화, 전화, 모바일, 휴대 전화
- `url` - URL, 링크, 웹 사이트
- `uuid` - uuid, guid, 우이드, 우이드
- `ip` - ip, ip_address
- `date` - 날짜, dob, 출생
- `code` - product_code, SKU, 바코드

### JsonParseableValidator

유효한 JSON 문자열입니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |

### JsonSchemaValidator

JSON 스키마 유효성 검사

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `schema` | `dict` | 예 | - | JSON 스키마 사양 |

### AlphanumericValidator

영문자와 숫자만 허용합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |

### ConsistentCasingValidator

대소문자 표기 방식 일관성.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `casing` | `str` | 예 | - | 예상 스타일 (snake_case, camelCase 등) |

### LikePatternValidator

SQL LIKE 패턴 일치.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `pattern` | `str` | 예 | - | 패턴 |

```python
validator = LikePatternValidator(column="code", pattern="PRD-%")
```

### NotLikePatternValidator

SQL LIKE 패턴 제외.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `pattern` | `str` | 예 | - | 금지된 LIKE 패턴 |

---

## 6. 날짜·시간 검증기 <span id="6-datetime-validators"></span>

수입: `from truthound.validators.datetime import *`

### DateFormatValidator

날짜 형식 유효성 검사.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `format` | `str` | 예 | - | strptime 형식입니다 |

### DateBetweenValidator

날짜는 범위 안에 있습니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `min_date` | `date \| datetime` | 예 | - | 최소 날짜 |
| `max_date` | `date \| datetime` | 예 | - | 최대 날짜 |

### FutureDateValidator

미래에는 데이트가 있어야 한다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |

### PastDateValidator

날짜는 과거여야 합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |

### DateOrderValidator

시작 날짜 < 종료 날짜.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `start_column` | `str` | 예 | - | 시작일 열 |
| `end_column` | `str` | 예 | - | 종료 날짜 열 |

```python
validator = DateOrderValidator(start_column="start_date", end_column="end_date")
```

### TimezoneValidator

시간대 인식 검증.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `expected_timezone` | `str \| None` | 아니요 | `None` | 예상 시간대 |

### RecentDataValidator

데이터가 최대 허용 경과 시간 이내인지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 날짜 시간 열 |
| `max_age_days` | `int` | 예 | - | 일에서 최대 나이 |

### DatePartCoverageValidator

날짜 부분에 걸쳐 적용.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 날짜 시간 열 |
| `date_part` | `str` | 예 | - | 파트 확인(일, 월, 시간) |
| `min_coverage` | `float` | 예 | - | 최소 적용 비율 |

### GroupedRecentDataValidator

그룹별로 데이터가 최신 상태인지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `datetime_column` | `str` | 예 | - | 날짜 시간 열 |
| `group_column` | `str` | 예 | - | 열 그룹화 |
| `max_age_days` | `int` | 예 | - | 그룹당 최대 나이 |

### DateutilParseableValidator

dateutil로 해석할 수 있는 날짜인지 확인.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |

---

## 7. 집계 검증기 <span id="7-aggregate-validators"></span>

수입: `from truthound.validators.aggregate import *`

### MeanBetweenValidator

열의 평균이 지정 범위 안에 있는지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `min_value` | `float` | 예 | - | 최소 의미 |
| `max_value` | `float` | 예 | - | 최대 평균 |

### MedianBetweenValidator

열의 중앙값이 지정 범위 안에 있는지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `min_value` | `float` | 예 | - | 최소 중앙값 |
| `max_value` | `float` | 예 | - | 최대 중앙값 |

### StdBetweenValidator

표준편차가 지정 범위 안에 있는지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `min_value` | `float` | 예 | - | 최소 std |
| `max_value` | `float` | 예 | - | 최대 std |

### VarianceBetweenValidator

분산이 지정 범위 안에 있는지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `min_value` | `float` | 예 | - | 최소 분산 |
| `max_value` | `float` | 예 | - | 최대 분산 |

### MinBetweenValidator

열의 최솟값이 지정 범위 안에 있는지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `min_value` | `float` | 예 | - | 분 분 |
| `max_value` | `float` | 예 | - | 최소의 최대 |

### MaxBetweenValidator

열의 최댓값이 지정 범위 안에 있는지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `min_value` | `float` | 예 | - | 최소 Max |
| `max_value` | `float` | 예 | - | 최대 Max |

### SumBetweenValidator

열의 합이 지정 범위 안에 있는지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `min_value` | `float` | 예 | - | 최소 합계 |
| `max_value` | `float` | 예 | - | 최대 합계 |

### TypeValidator

집계 수준 형식 유효성 검사입니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str] \| None` | 아니요 | `None` | 대상 열 |

---

## 8. 테이블 간 검증기 <span id="8-cross-table-validators"></span>

수입: `from truthound.validators.cross_table import *`

### CrossTableRowCountValidator

테이블 사이의 행 개수를 비교합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `reference_data` | `pl.DataFrame` | 예 | - | 참조 표 |
| `operator` | `str` | 예 | - | 비교 연산자 |
| `tolerance` | `float` | 아니요 | `0.0` | 수락가능한 포용력 |

### CrossTableRowCountFactorValidator

행 수 비율 검증.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `reference_data` | `pl.DataFrame` | 예 | - | 참조 표 |
| `expected_factor` | `float` | 예 | - | 예상 비율 |
| `tolerance` | `float` | 아니요 | `0.0` | 수락가능한 포용력 |

### CrossTableAggregateValidator

테이블 간의 집계를 비교합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `reference_data` | `pl.DataFrame` | 예 | - | 참조 표 |
| `aggregate` | `str` | 예 | - | 집계 함수 |
| `operator` | `str` | 예 | - | 비교 연산자 |

### CrossTableDistinctCountValidator

테이블 간에 다른 계산을 비교합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 대상 열 |
| `reference_data` | `pl.DataFrame` | 예 | - | 참조 표 |

---

## 9. 쿼리 검증기 <span id="9-query-validators"></span>

수입: `from truthound.validators.query import *`

### ExpressionValidator

Polars 표현 검증.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `expression` | `pl.Expr` | 예 | - | Polars 표현 |
| `description` | `str` | 아니요 | `""` | 설명 |

```python
validator = ExpressionValidator(
    expression=pl.col("price") > 0,
    description="Price must be positive"
)
```

### QueryReturnsSingleValueValidator

Query는 정확히 하나의 값을 반환합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `query` | `pl.Expr` | 예 | - | 쿼리 표현식 |

### QueryReturnsNoRowsValidator

쿼리는 행을 반환하지 않습니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `query` | `pl.Expr` | 예 | - | 필터 식 |

### QueryReturnsRowsValidator

쿼리는 적어도 하나의 행을 반환합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `query` | `pl.Expr` | 예 | - | 필터 식 |

### QueryResultMatchesValidator

쿼리 결과 일치가 예상되었습니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `query` | `pl.Expr` | 예 | - | 쿼리 표현식 |
| `expected` | `Any` | 예 | - | 예상 값 |

### QueryRowCountValidator

쿼리 결과 행 수입니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `filter_expr` | `pl.Expr` | 예 | - | 필터 식 |
| `expected_count` | `int \| None` | 아니요 | `None` | 예상 카운트 |
| `min_count` | `int \| None` | 아니요 | `None` | 최소 카운트 |
| `max_count` | `int \| None` | 아니요 | `None` | 최대 조사 |

### QueryRowCountRatioValidator

일치하는 행의 비율입니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `filter_expr` | `pl.Expr` | 예 | - | 필터 식 |
| `min_ratio` | `float` | 아니요 | `0.0` | 최소 비율 |
| `max_ratio` | `float` | 아니요 | `1.0` | 최대 비율 |

### QueryRowCountCompareValidator

쿼리 사이의 행 개수를 비교합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `query_a` | `pl.Expr` | 예 | - | 첫 번째 쿼리 |
| `query_b` | `pl.Expr` | 예 | - | 두 번째 쿼리 |
| `operator` | `str` | 예 | - | 비교 연산자 |

### QueryColumnValuesValidator

쿼리 결과에서 열 값의 유효성을 검사합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `query` | `pl.Expr` | 예 | - | 쿼리 표현식 |
| `column` | `str` | 예 | - | 열 검증 |
| `expected_values` | `set` | 예 | - | 예상 값 |

### QueryColumnUniqueValidator

쿼리 열의 고유성

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `query` | `pl.Expr` | 예 | - | 쿼리 표현식 |
| `column` | `str` | 예 | - | 열 검사 |

### QueryColumnNotNullValidator

null이 아닌 쿼리 열.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `query` | `pl.Expr` | 예 | - | 쿼리 표현식 |
| `column` | `str` | 예 | - | 열 검사 |

### QueryAggregateValidator

Query 집계 유효성 검사

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 열 |
| `aggregate` | `str` | 예 | - | 집계 함수 |
| `expected_value` | `float` | 예 | - | 예상 값 |
| `tolerance` | `float` | 아니요 | `0.0` | 허용 오차 |

### QueryGroupAggregateValidator

그룹 집계 유효성 검사.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `group_by` | `list[str]` | 예 | - | 그룹 열 |
| `column` | `str` | 예 | - | 집계 열 |
| `aggregate` | `str` | 예 | - | 집계 함수 |

### QueryAggregateCompareValidator

쿼리 간의 집계를 비교합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column` | `str` | 예 | - | 열 |
| `aggregate` | `str` | 예 | - | 집계 함수 |
| `reference_data` | `pl.DataFrame` | 예 | - | 참조 데이터 |

### CustomExpressionValidator

사용자 정의 표현식 문자열.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `expression_str` | `str` | 예 | - | 표현식 문자열 |

### ConditionalExpressionValidator

조건부 표현식.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `condition` | `pl.Expr` | 예 | - | 조건 |
| `then_expr` | `pl.Expr` | 예 | - | 참이면 표현식 |

### MultiConditionValidator

여러 조건.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `conditions` | `list[pl.Expr]` | 예 | - | 조건 목록 |
| `mode` | `str` | 아니요 | `"all"` | 전체/any |

### RowLevelValidator

행 레벨 검증.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `check_expr` | `pl.Expr` | 예 | - | 표현식 검사 |

---

## 10. 다중 열 검증기 <span id="10-multi-column-validators"></span>

수입: `from truthound.validators.multi_column import *`

### ColumnSumValidator

타깃으로 하는 열의 합계입니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str]` | 예 | - | 열 합계 |
| `target_column` | `str` | 예 | - | 예상한 합계 열 |
| `tolerance` | `float` | 아니요 | `0.0` | 허용 오차 |

```python
validator = ColumnSumValidator(
    columns=["subtotal", "tax", "shipping"],
    target_column="total",
    tolerance=0.01
)
```

### ColumnProductValidator

열 곱셈입니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str]` | 예 | - | 곱할 열 |
| `target_column` | `str` | 예 | - | 예상된 제품 열 |
| `tolerance` | `float` | 아니요 | `0.0` | 허용 오차 |

### ColumnDifferenceValidator

열 차이 검증.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column_a` | `str` | 예 | - | 첫 번째 열 |
| `column_b` | `str` | 예 | - | 두 번째 열 |
| `expected_difference` | `float` | 예 | - | 예상된 차이 |

### ColumnRatioValidator

열 비율 검증.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `numerator_column` | `str` | 예 | - | 누메라 |
| `denominator_column` | `str` | 예 | - | 지명자 |
| `expected_ratio` | `float` | 예 | - | 예상 비율 |
| `tolerance` | `float` | 아니요 | `0.0` | 허용 오차 |

### ColumnPercentageValidator

퍼센트 검증.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `part_column` | `str` | 예 | - | 부품 열 |
| `whole_column` | `str` | 예 | - | 전체 열 |
| `min_percentage` | `float` | 아니요 | `0.0` | 최소 백분율 |
| `max_percentage` | `float` | 아니요 | `100.0` | 최대 비율 |

### ColumnComparisonValidator

열 비교.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column_a` | `str` | 예 | - | 첫 번째 열 |
| `column_b` | `str` | 예 | - | 두 번째 열 |
| `operator` | `str` | 예 | - | 연산자(>, <, >=, <=, ==, !=) |

```python
validator = ColumnComparisonValidator(
    column_a="end_date",
    column_b="start_date",
    operator=">"
)
```

### ColumnChainComparisonValidator

Column Chain을 명령합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str]` | 예 | - | 순서대로 열 |
| `operator` | `str` | 예 | - | 비교 연산자 |

### ColumnMutualExclusivityValidator

행마다 결측값이 아닌 값이 최대 한 개인지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str]` | 예 | - | 상호 배타적인 열 |

### ColumnCoexistenceValidator

모두 결측값이거나 모두 결측값이 아닌지 확인합니다.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str]` | 예 | - | 공존하는 열 |

### ColumnDependencyValidator

함수 종속성

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `determinant_column` | `str` | 예 | - | 결정자 |
| `dependent_column` | `str` | 예 | - | 의존하는 항목 |

### ColumnImplicationValidator

A이면 B여야 한다는 조건 검증

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `antecedent` | `pl.Expr` | 예 | - | 조건 |
| `consequent` | `pl.Expr` | 예 | - | 결과 |

### ColumnCorrelationValidator

상관 관계 검증.

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column_a` | `str` | 예 | - | 첫 번째 열 |
| `column_b` | `str` | 예 | - | 두 번째 열 |
| `min_correlation` | `float` | 아니요 | `-1.0` | 최소 상관 관계 |
| `max_correlation` | `float` | 아니요 | `1.0` | 최대 상관관계 |

### ColumnCovarianceValidator

공분산 검증

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `column_a` | `str` | 예 | - | 첫 번째 열 |
| `column_b` | `str` | 예 | - | 두 번째 열 |
| `expected_covariance` | `float` | 예 | - | 예상 공분산 |
| `tolerance` | `float` | 아니요 | `0.0` | 허용 오차 |

### MultiColumnVarianceValidator

다양한 컬럼들

| 매개변수 | 유형 | 필수 | 기본값 | 설명 |
|-----------|------|----------|---------|-------------|
| `columns` | `list[str]` | 예 | - | 분석할 열 |
| `max_variance` | `float` | 예 | - | 최대 분산 |

---

## 11-21. 나머지 카테고리

자세한 파라미터 참조:

- **표 검증기** - 참조 [카테고리 참조](categories.md#table)
- **지리 공간 검증기** - 참조 [카테고리 참조](categories.md#geospatial)
- **드리프트 검증기** - 참조 [카테고리 참조](categories.md#drift)
- **이상 검증기** - 참조 [카테고리 참조](categories.md#anomaly)
- **참조 검증기** - 참조 [카테고리 참조](categories.md#referential)
- **시계열 검증기** - 참조 [카테고리 참조](categories.md#timeseries)
- **비즈니스 규칙 검증기** - 참조 [카테고리 참조](categories.md#business_rule)
- **프로파일링 검증기** - 참조 [카테고리 참조](categories.md#profiling)
- **지역화 검증기** - 참조 [카테고리 참조](categories.md#localization)
- **ML 특성 검증기** - 참조 [카테고리 참조](categories.md#ml_feature)
- **개인정보 검증기** - 참조 [카테고리 참조](categories.md#privacy)

---

## 일반적인 매개 변수

이러한 매개 변수는 많은 검증기에서 공유됩니다.

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `column` | `str` | - | 대상 열 이름 (레거시, 선호 `columns`) |
| `columns` | `list[str]` | `None` | 다중 열 (없음 = 모두) |
| `mostly` | `float` | `None` | 최소 통과 비율 (0.0-1.0) |
| `max_anomaly_ratio` | `float` | `0.1` | 최대 이상 비율 |
| `reference_data` | `pl.DataFrame` | - | 드리프트 비교에 사용할 기준 데이터셋 |
| `tolerance` | `float` | `0.0` | 허용할 수치 오차 |

> **참고**: 대부분의 검증기는 `**kwargs`을 통해 `column`(단일) 및 `columns`(다중) 매개변수를 모두 지원합니다. `columns` 매개 변수는 일관성과 유연성을 위해 선호됩니다. `columns=None`의 경우, 검증기는 일반적으로 모든 적용 가능한 열에 적용됩니다.

---

## 심각도

| 심각도 | 설명 | 일반적인 상태 |
|----------|-------------|-------------------|
| `LOW` | 사소한 문제 | 영향을 받는 1% 미만 |
| `MEDIUM` | 온건 한 염려 | 1-5% 영향 |
| `HIGH` | 중요 한 쟁점 | 5-10% 영향 |
| `CRITICAL` | 심각한 문제 | > 10% 영향 |

---

## 설치 옵션

```bash
# Core validators only
pip install truthound

# With drift detection (scipy)
pip install truthound[drift]

# With anomaly detection (scipy, scikit-learn)
pip install truthound[anomaly]

# All dependencies
pip install truthound[all]
```

---

## 다음 단계

- [카테고리 참조](categories.md) - 카테고리 설명 및 하위 모듈
- [사용자 정의 검증기](custom-validators.md) - 직접 검증기 작성
- [보안 기능](security.md) - ReDoS 및 SQL 주입 보호
