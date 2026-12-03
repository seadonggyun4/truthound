# 사용자 정의 검증기 만들기

프로젝트의 데이터 품질 규칙을 Truthound에서 실행할 수 있는 검증기로 작성합니다.

## 개요

검증기 SDK는 다음 세 가지 작성 방식을 제공합니다.

1. **데코레이터**. 간단한 조건을 함수 하나로 작성할 때 적합합니다.
2. **클래스**. 상속을 통해 상태를 관리하거나 여러 조건을 함께 검사합니다.
3. **빌더**. 메서드를 연결해 일회성 검증기를 구성합니다.

## 준비 사항

- Python 기초 지식
- Truthound 설치(`pip install truthound`)
- Polars DataFrame 사용 경험

## 방법 1. 데코레이터로 검증기 작성

검사 함수에 `@custom_validator`를 붙여 검증기를 정의할 수 있습니다.

```python
from truthound.validators.sdk import (
    custom_validator,
    Validator,
    ValidationIssue,
)
from truthound.types import Severity
import polars as pl

@custom_validator(
    name="positive_values",
    category="numeric",
    description="Checks that all values are positive",
    tags=["numeric", "range", "positive"],
)
class PositiveValuesValidator(Validator):
    """Validate that column values are positive."""

    def __init__(self, allow_zero: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.allow_zero = allow_zero

    def validate(self, lf: pl.LazyFrame) -> list[ValidationIssue]:
        issues = []

        for col in self._get_target_columns(lf):
            # Check column type
            schema = lf.collect_schema()
            if col not in schema or not schema[col].is_numeric():
                continue

            # Count violations
            if self.allow_zero:
                invalid_count = (
                    lf.filter(pl.col(col) < 0)
                    .select(pl.len())
                    .collect()
                    .item()
                )
            else:
                invalid_count = (
                    lf.filter(pl.col(col) <= 0)
                    .select(pl.len())
                    .collect()
                    .item()
                )

            if invalid_count > 0:
                total = lf.select(pl.len()).collect().item()
                issues.append(
                    ValidationIssue(
                        column=col,
                        issue_type="non_positive_value",
                        count=invalid_count,
                        severity=Severity.HIGH,
                        details=f"Found {invalid_count}/{total} non-positive values",
                    )
                )

        return issues
```

### 데코레이터 매개변수

| 매개변수 | 형식 | 설명 |
|-----------|------|-------------|
| `name` | `str` | 레지스트리에서 구분할 고유 이름(필수) |
| `category` | `str` | 그룹을 구분할 범주. 기본값은 `"custom"`입니다. |
| `description` | `str` | 검사 내용 설명 |
| `version` | `str` | 시맨틱 버전. 기본값은 `"1.0.0"`입니다. |
| `author` | `str` | 작성자 이름 또는 이메일 |
| `tags` | `list[str]` | 검색·필터링용 태그 |
| `auto_register` | `bool` | 전역 레지스트리에 자동 등록할지 선택. 기본값은 `True`입니다. |

## 방법 2. 클래스로 검증기 작성

상태를 유지하거나 여러 검사를 조합해야 할 때는 클래스로 정의합니다.

```python
from truthound.validators.sdk import (
    Validator,
    ValidationIssue,
    NumericValidatorMixin,
)
from truthound.types import Severity
import polars as pl

class RangeValidator(Validator, NumericValidatorMixin):
    """Validates that values fall within a specified range."""

    name = "custom_range"
    category = "numeric"

    def __init__(
        self,
        min_value: float | None = None,
        max_value: float | None = None,
        inclusive: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.min_value = min_value
        self.max_value = max_value
        self.inclusive = inclusive

    def validate(self, lf: pl.LazyFrame) -> list[ValidationIssue]:
        issues = []
        columns = self._get_numeric_columns(lf)

        for col in columns:
            # Build filter for violations
            conditions = []

            if self.min_value is not None:
                if self.inclusive:
                    conditions.append(pl.col(col) < self.min_value)
                else:
                    conditions.append(pl.col(col) <= self.min_value)

            if self.max_value is not None:
                if self.inclusive:
                    conditions.append(pl.col(col) > self.max_value)
                else:
                    conditions.append(pl.col(col) >= self.max_value)

            if not conditions:
                continue

            # Combine conditions with OR
            combined = conditions[0]
            for cond in conditions[1:]:
                combined = combined | cond

            invalid_count = (
                lf.filter(combined)
                .select(pl.len())
                .collect()
                .item()
            )

            if invalid_count > 0:
                total = lf.select(pl.len()).collect().item()
                issues.append(
                    ValidationIssue(
                        column=col,
                        issue_type="out_of_range",
                        count=invalid_count,
                        severity=Severity.MEDIUM,
                        details=self._format_message(col, invalid_count, total),
                    )
                )

        return issues

    def _format_message(self, column: str, invalid: int, total: int) -> str:
        range_str = ""
        if self.min_value is not None and self.max_value is not None:
            range_str = f"[{self.min_value}, {self.max_value}]"
        elif self.min_value is not None:
            range_str = f">= {self.min_value}"
        elif self.max_value is not None:
            range_str = f"<= {self.max_value}"

        return f"{column}: {invalid}/{total} values outside range {range_str}"
```

### 사용할 수 있는 믹스인

SDK는 자주 쓰이는 검사 로직을 재사용할 수 있도록 다음 믹스인을 제공합니다.

| 믹스인 | 역할 |
|-------|-------------|
| `NumericValidatorMixin` | `_get_numeric_columns()`로 수치형 열 선택 |
| `StringValidatorMixin` | `_get_string_columns()`로 문자열 열 선택 |
| `DatetimeValidatorMixin` | `_get_datetime_columns()`로 날짜·시간 열 선택 |
| `FloatValidatorMixin` | `_get_float_columns()`로 부동소수점 열 선택 |
| `RegexValidatorMixin` | 정규식의 과도한 실행 시간을 제한해 ReDoS 위험 완화 |
| `StreamingValidatorMixin` | 대용량 데이터의 스트리밍 검증 지원 |

## 방법 3. 빌더 사용

클래스를 작성하지 않고 필요한 메서드를 연결해 검증기를 만들 수 있습니다.

```python
from truthound.validators.sdk import ValidatorBuilder
from truthound.types import Severity
import polars as pl

# Create validator using builder
email_domain_validator = (
    ValidatorBuilder("email_domain")
    .category("string")
    .description("Validates email domain is from allowed list")
    .for_string_columns()
    .check_column(
        lambda col, lf: lf.filter(
            ~pl.col(col).str.contains(r"@(company\.com|partner\.com)$")
        ).select(pl.len()).collect().item()
    )
    .with_issue_type("invalid_email_domain")
    .with_severity(Severity.MEDIUM)
    .with_message("Column '{column}' has {count} emails with invalid domains")
    .build()
)

# Use the validator
issues = email_domain_validator.validate(df.lazy())
```

### 빌더 메서드

| 메서드 | 역할 |
|--------|-------------|
| `.category(str)` | 검증기 범주 지정 |
| `.description(str)` | 설명 지정 |
| `.for_numeric_columns()` | 수치형 열만 선택 |
| `.for_string_columns()` | 문자열 열만 선택 |
| `.for_datetime_columns()` | 날짜·시간 열만 선택 |
| `.check_column(fn)` | 검사 함수 `(col, lf) -> count` 추가 |
| `.with_issue_type(str)` | 문제 유형 지정 |
| `.with_severity(Severity)` | 심각도 지정 |
| `.with_message(str)` | 메시지 서식 지정 |
| `.build()` | 설정한 검증기를 생성해 반환 |

## 검증기 등록

### 자동 등록

`@custom_validator`의 `auto_register=True`(기본값)를 사용하면 검증기가 자동 등록됩니다.

```python
@custom_validator(name="my_validator", category="custom")
class MyValidator(Validator):
    ...

# Now usable via name
import truthound as th
report = th.check(df, validators=["my_validator"])
```

### 수동 등록

데코레이터를 사용하지 않는 검증기는 다음과 같이 등록합니다.

```python
from truthound.validators.sdk import register_validator

@register_validator
class MyValidator(Validator):
    name = "my_validator"
    category = "custom"

    def validate(self, lf: pl.LazyFrame) -> list[ValidationIssue]:
        ...
```

### 검증기 인스턴스 사용

등록하지 않고 검증기 인스턴스를 직접 전달할 수도 있습니다.

```python
import truthound as th

# Create validator instance
validator = RangeValidator(min_value=0, max_value=100)

# Use with th.check()
report = th.check(df, validators=[validator])

# Or call directly
issues = validator.validate(df.lazy())
```

## 검증기 테스트

SDK의 테스트 도구로 예상한 문제를 찾는지 확인할 수 있습니다.

```python
import pytest
import polars as pl
from truthound.validators.sdk import (
    ValidatorTestCase,
    create_test_dataframe,
    assert_no_issues,
    assert_has_issue,
    assert_issue_count,
)
from my_validators import PositiveValuesValidator

class TestPositiveValuesValidator(ValidatorTestCase):
    """Tests for PositiveValuesValidator."""

    def test_passes_for_positive_values(self):
        """Test that validator passes for positive values."""
        df = create_test_dataframe({
            "amount": [1, 2, 3, 4, 5]
        })

        validator = PositiveValuesValidator()
        issues = validator.validate(df.lazy())

        assert_no_issues(issues)

    def test_fails_for_negative_values(self):
        """Test that validator fails for negative values."""
        df = create_test_dataframe({
            "amount": [1, -2, 3, -4, 5]
        })

        validator = PositiveValuesValidator()
        issues = validator.validate(df.lazy())

        assert_issue_count(issues, 1)
        assert_has_issue(issues, column="amount", issue_type="non_positive_value")

    def test_allow_zero_option(self):
        """Test zero handling with allow_zero option."""
        df = create_test_dataframe({
            "amount": [0, 1, 2]
        })

        # Without allow_zero (default)
        validator = PositiveValuesValidator(allow_zero=False)
        issues = validator.validate(df.lazy())
        assert_issue_count(issues, 1)

        # With allow_zero
        validator = PositiveValuesValidator(allow_zero=True)
        issues = validator.validate(df.lazy())
        assert_no_issues(issues)
```

## 작성 지침

### 1. 지연 평가 사용

가능하면 LazyFrame을 사용해 연산을 최적화하세요.

```python
# Good - uses LazyFrame operations
def validate(self, lf: pl.LazyFrame) -> list[ValidationIssue]:
    count = (
        lf.filter(pl.col(col).is_null())
        .select(pl.len())
        .collect()
        .item()
    )
    ...

# Avoid - collects too early
def validate(self, lf: pl.LazyFrame) -> list[ValidationIssue]:
    data = lf.collect()  # Don't do this!
    ...
```

### 2. 해결 방법이 드러나는 메시지 작성

어떤 조건을 만족해야 하는지 알 수 있는 메시지를 반환하세요.

```python
# Good
details = f"Column '{column}' has {count} values below minimum threshold {min_val}"

# Bad
details = "Validation failed"
```

### 3. 진단 정보 포함

문제를 재현하는 데 필요한 세부 정보를 결과에 담으세요.

```python
ValidationIssue(
    column=col,
    issue_type="out_of_range",
    count=invalid_count,
    severity=Severity.MEDIUM,
    details=f"Found {invalid_count} values outside [{min_val}, {max_val}]",
    sample_values=samples[:5] if samples else None,
)
```

### 4. 예외 입력 처리

데이터가 없거나 필요한 열이 누락된 경우도 처리하세요.

```python
def validate(self, lf: pl.LazyFrame) -> list[ValidationIssue]:
    issues = []
    schema = lf.collect_schema()

    for col in self._get_target_columns(lf):
        # Check if column exists
        if col not in schema:
            continue

        # Check for empty data
        count = lf.select(pl.len()).collect().item()
        if count == 0:
            continue

        # Regular validation
        ...

    return issues
```

### 5. 자료형 필터 사용

SDK의 자료형 필터로 규칙을 적용할 열을 제한하세요.

```python
from truthound.validators.sdk import NUMERIC_TYPES, STRING_TYPES

class MyValidator(Validator, NumericValidatorMixin):
    def validate(self, lf: pl.LazyFrame) -> list[ValidationIssue]:
        # Only processes numeric columns
        for col in self._get_numeric_columns(lf):
            ...
```

## 엔터프라이즈 기능

SDK는 운영용 검증기를 위한 추가 기능도 제공합니다.

```python
from truthound.validators.sdk import (
    EnterpriseSDKManager,
    EnterpriseConfig,
    SandboxBackend,
    ResourceLimits,
)

# Configure enterprise features
config = EnterpriseConfig(
    sandbox_backend=SandboxBackend.PROCESS,
    resource_limits=ResourceLimits(
        max_memory_mb=512,
        max_cpu_percent=50,
        max_execution_time_seconds=30,
    ),
    enable_signing=True,
)

manager = EnterpriseSDKManager(config)

# Execute validator in sandbox
result = manager.execute_validator(my_validator, df.lazy())
```

자세한 내용은 [검증기 API 레퍼런스](../python-api/validators.md)에서 확인하세요.

## 다음 단계

- [검증기 가이드](../guides/validators.md)에서 내장 검증기를 살펴보세요.
- [Python API 레퍼런스](../python-api/validators.md)에서 SDK 전체 인터페이스를 확인하세요.
- [데이터 프로파일링 가이드](../guides/profiler.md)에서 검증 규칙을 자동 생성하세요.
