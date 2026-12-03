# 검증기

Validator 인터페이스 및 등록 시스템.

직접 `ValidatorDAG()` 호출자는 이름 기반 대체를 유지합니다. 동일한 검증기 이름을 다시 추가하면 이전 노드를 대체합니다. `ValidatorDAG(preserve_instances=True)`은 각 인스턴스를 별개의 노드 ID로 유지합니다. 유효성 검사 커널은 이 모드를 사용하므로 별도로 계획된 검사는 동일한 알고리즘이나 표시 이름을 사용하는 경우에도 자체 결과를 유지합니다.

SDK 인-프로세스 메모리, CPU 및 결합된 리소스-한계 컨텍스트는 호스트 하드 제한을 보존하고, 기존 한계보다 더 느슨한 소프트 제한을 적용하지 않으며, 예외를 포함하여 종료에 대한 이전 제한을 복원합니다. 이러한 제한은 프로세스 전체이며 동시 작업 격리가 아닙니다. 관련 OS 시설 사용 모니터링이 없는 플랫폼; 별도의 하위 프로세스 샌드박스 하드 제한은 변경되지 않습니다.

표현식 기반 요약/완전 실패 주파수는 내림차순으로 정렬됩니다. 동일한 빈도는 부분 횟수 제한을 포함하여 첫 번째 발생 순서를 유지합니다. 구조화된 카운트와 사람이 읽을 수 있는 상위 실패 세부 정보는 해당 순서를 공유합니다. 샘플 행 순서 및 총 위반 횟수는 변경되지 않습니다.

`ValidationDetail.from_dict()`은 실패한 행 레코드를 포함하여 `to_dict()`에서 생성한 값 표현을 DataFrame로 복원합니다. 행 레코드는 원래 물리적 Dtype 스키마를 인코딩하지 않습니다. `ValidationRunResult.from_dict()`은 검사 및 실행 수준 문제에 대해 구조화된 세부 사항과 `ExceptionInfo` 분류/추적/재시도 필드를 유지합니다. 빈 샘플 목록은 비어 있습니다.

`referential_integrity` 및 `streaming_referential_integrity`은 null 소스 값을 무시하고 참조 열에 대해 나머지 값을 검증합니다. 고아 값이 없는 데이터 세트는 안티 조인이 비어 있는 경우를 포함하여 아무런 문제가 발생하지 않습니다. 위반은 반복된 고아 키를 포함하여 고아 **rows**를 계산합니다. 반환된 샘플은 독립적으로 `sample_size`으로 제한되며 위반 카운트가 아닙니다.

## 검증기 기본 클래스

모든 검증기는 `Validator` 기본 클래스를 상속합니다.

### 정의

```python
from truthound.validators.base import Validator

class Validator(ABC):
    """Abstract base class for all validators."""

    name: str = "base"        # Unique validator identifier
    category: str = "general" # Validator category

    # DAG execution metadata
    dependencies: set[str] = set()  # Validators that must run before this
    provides: set[str] = set()      # Capabilities this validator provides
    priority: int = 100             # Lower = runs earlier within same phase

    @abstractmethod
    def validate(self, lf: pl.LazyFrame) -> list[ValidationIssue]:
        """Execute validation and return issues."""

    def validate_safe(self, lf: pl.LazyFrame) -> ValidatorExecutionResult:
        """Run validation with graceful error handling."""

    def validate_with_timeout(self, lf: pl.LazyFrame) -> list[ValidationIssue]:
        """Run validation with timeout protection."""

    # VE-3: Metric deduplication
    def get_required_metrics(self, columns: list[str]) -> list[MetricKey]:
        """Declare metrics this validator needs (for deduplication)."""

    def validate_with_metrics(self, lf: pl.LazyFrame, metric_store: SharedMetricStore) -> list[ValidationIssue]:
        """Run validation using pre-computed metrics from the store."""

    # VE-4: Conditional execution
    def should_skip(self, prior_results: dict[str, ValidatorExecutionResult]) -> tuple[bool, str | None]:
        """Decide whether to skip based on prior results."""

    def get_skip_conditions(self) -> list[SkipCondition]:
        """Declare fine-grained skip conditions."""
```

### 클래스 속성

| 속성 | 유형 | 설명 |
|-----------|------|-------------|
| `name` | `str` | 고유한 검증자 식별자 |
| `category` | `str` | 카테고리 (완전성, 유일성 등) |
| `dependencies` | `set[str]` | 이 전에 실행해야 하는 검증기 |
| `provides` | `set[str]` | 이 검증기가 제공하는 기능 |
| `priority` | `int` | 실행 우선 순위 (낮음 = 이전) |

### 메서드

#### `validate()`

LazyFrame에 대한 유효성 검사를 실행합니다.

```python
@abstractmethod
def validate(self, lf: pl.LazyFrame) -> list[ValidationIssue]:
    """
    Execute validation.

    Args:
        lf: Polars LazyFrame to validate

    Returns:
        List of ValidationIssue objects
    """
```

#### `validate_safe()`

오류 처리로 유효성 검사를 실행합니다.

```python
def validate_safe(self, lf: pl.LazyFrame) -> ValidatorExecutionResult:
    """Run validation with graceful error handling."""
```

#### `validate_with_timeout()`

시간 초과 보호로 유효성 검사를 실행합니다.

```python
def validate_with_timeout(self, lf: pl.LazyFrame) -> list[ValidationIssue]:
    """Run validation with timeout protection."""
```

#### `get_required_metrics()` (VE-3)의 명세

검증자 간에 중복 제거를 위한 공유 메트릭 종속성을 선언합니다.

```python
def get_required_metrics(self, columns: list[str]) -> list[MetricKey]:
    """
    Declare base metrics this validator needs.

    Args:
        columns: Columns this validator will operate on.

    Returns:
        List of MetricKey objects to be pre-computed.
    """
    return []  # Override in subclasses
```

내장 된 미터법 선언이있는 검증기 : `NullValidator`, `NotNullValidator`, `CompletenessRatioValidator`, `UniqueValidator`, `UniqueRatioValidator`, `DistinctCountValidator`, `BetweenValidator`.

#### `validate_with_metrics()` (VE-3)의 명세

`SharedMetricStore`의 사전 계산된 메트릭을 사용하여 유효성 검사를 실행합니다.

```python
def validate_with_metrics(
    self,
    lf: pl.LazyFrame,
    metric_store: SharedMetricStore,
) -> list[ValidationIssue]:
    """
    Run validation using pre-computed metrics from the store.
    Default: delegates to validate().
    """
    return self.validate(lf)
```

#### `should_skip()` (VE-4)에 대하여

이전 결과를 기준으로 이 검증기를 건너뛸지 결정합니다.

```python
def should_skip(
    self,
    prior_results: dict[str, ValidatorExecutionResult],
) -> tuple[bool, str | None]:
    """
    Returns:
        (should_skip, reason) — True when this validator should be skipped.
    """
```

이 방법은 두 가지 조건을 검사합니다:
1. `dependencies`이 실패/타임아웃/스킵 상태로 끝났는지 여부.
2. `get_skip_conditions()`이 이전 결과에 대해 True로 평가되는지 여부.

#### `get_skip_conditions()` (VE-4)에 대하여

기본 의존성 실패를 넘어 세분화된 건너뛰기 조건을 선언합니다.

```python
def get_skip_conditions(self) -> list[SkipCondition]:
    """
    Returns:
        List of SkipCondition objects.

    Example:
        return [
            SkipCondition(depends_on="schema_check", skip_when="failed"),
            SkipCondition(depends_on="null_check", skip_when="critical"),
        ]
    """
    return []
```

---

## ValidationIssue

단일 유효성 검사 문제를 나타냅니다.

### 정의

```python
from truthound.validators.base import ValidationIssue

@dataclass
class ValidationIssue:
    """Represents a single data quality issue found during validation."""

    # Core fields (always populated)
    column: str
    issue_type: str
    count: int
    severity: Severity

    # Legacy detail fields (backward compatible)
    details: str | None = None
    expected: Any | None = None
    actual: Any | None = None
    sample_values: list[Any] | None = None

    # VE-2: Structured validation result
    result: ValidationDetail | None = None
    validator_name: str | None = None
    success: bool = False

    # VE-5: Exception context
    exception_info: ExceptionInfo | None = None
```

### 필드

| 필드 | 유형 | 설명 |
|-------|------|-------------|
| `column` | `str` | 열 이름 (또는 테이블 레벨의 경우 "*") |
| `issue_type` | `str` | 문제 유형(e.g., "null_values", "out_of_range") |
| `count` | `int` | 영향받는 행 수 |
| `severity` | `Severity` | 심각도 문제 |
| `details` | `str \| None` | 사람이 읽을 수 있는 설명 |
| `expected` | `Any \| None` | 예상된 값 또는 제약 조건 |
| `actual` | `Any \| None` | 실제 값을 찾았습니다 |
| `sample_values` | `list[Any] \| None` | 문제적 값의 샘플 |
| `result` | `ValidationDetail \| None` | 구조화된 결과 세부 정보 (VE-2) |
| `validator_name` | `str \| None` | 이 문제를 만든 검증기의 이름 |
| `success` | `bool` | 유효성 검사 통과 여부 |
| `exception_info` | `ExceptionInfo \| None` | 검증 실패 시 예외 컨텍스트(VE-5) |

### 편의 시설(VE-2)

```python
@property
def unexpected_percent(self) -> float | None:
    """Delegates to result.unexpected_percent."""

@property
def unexpected_rows(self) -> pl.DataFrame | None:
    """Delegates to result.unexpected_rows."""

@property
def debug_query(self) -> str | None:
    """Delegates to result.debug_query."""
```

### 메서드

```python
def to_dict(self) -> dict:
    """Convert to dictionary for JSON serialization.
    Includes result and exception_info when present."""
```

---

## ValidationRunResult 연동

검증기는 `ValidationRunResult`으로 문제를 공급하며, 이는 `th.check()`에 의해 반환되는 표준 런타임 출력입니다.

### 정의

```python
from truthound.core.results import CheckResult, ValidationRunResult

@dataclass(frozen=True)
class ValidationRunResult:
    suite_name: str
    source: str
    row_count: int
    column_count: int
    checks: tuple[CheckResult, ...]
    issues: tuple[ValidationIssue, ...]
    execution_issues: tuple[ExecutionIssue, ...]
    metadata: dict[str, Any]
```

### Validator가 기여하는 것

| 필드 | 설명 |
|-------|-------------|
| `checks` | 검증기/검사 이름으로 그룹화된 검사 실행 결과 |
| `issues` | 검증기가 내보낸 문제 플랫 |
| `execution_issues` | `catch_exceptions=True`에서의 예외 |
| `metadata` | 실행을 위한 플래너, 컨텍스트 및 아티팩트 정보 |

### 사용법

```python
import truthound as th
from truthound.types import Severity

run = th.check("data.csv", validators=["null", "duplicate"])

print(run.source)
print(len(run.checks))
print(len(run.issues))

for issue in run.issues:
    print(issue.validator_name, issue.column, issue.issue_type)

critical_only = run.filter_by_severity(Severity.CRITICAL)
print(len(critical_only.issues))
```

### CheckResult

```python
@dataclass(frozen=True)
class CheckResult:
    name: str
    category: str = "general"
    success: bool = True
    issue_count: int = 0
    issues: tuple[ValidationIssue, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
```

이 두 가지 질문에 대답하는 안정적인 방법을 제공합니다.

- "검증자/검사에서 무엇을 생산했습니까?"
- "모든 과정에서 어떤 문제가 발생 했습니까?"

---

## 심각성 열거

심각도 수준은 검증 문제의 중요성을 나타냅니다.

```python
from truthound.types import Severity

class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"
```

### 심각도 지침

| 심각도 | 용도 | 기본 임계값 |
|----------|---------|-------------------|
| `LOW` | 사소한 문제, 정보 | 영향받는 행 < 5% |
| `MEDIUM` | 해결해야 할 문제 | 영향받는 행 5~20% |
| `HIGH` | 데이터 품질에 영향을 미치는 중요한 문제 | 영향받는 행 20~50% |
| `CRITICAL` | 문제 차단, 데이터 사용 불가능 | 영향받는 행 > 50% |

!!! info "정보 심각도 수준 없음"
    Truthound은 `INFO` 심각도 수준이 없습니다. 가장 낮은 수준은 `LOW`입니다.

### 비교 지원

```python
# Severity supports comparison operators (custom __ge__, __gt__, __le__, __lt__)
Severity.HIGH > Severity.LOW      # True
Severity.MEDIUM >= Severity.LOW   # True
Severity.CRITICAL > Severity.HIGH # True
Severity.LOW < Severity.MEDIUM    # True
```

---

## ValidatorConfig

검증자를 위한 불변의 구성.

### 정의

```python
from truthound.validators.base import ValidatorConfig

@dataclass(frozen=True)
class ValidatorConfig:
    """Immutable configuration for validators."""

    columns: tuple[str, ...] | None = None
    exclude_columns: tuple[str, ...] | None = None
    severity_override: Severity | None = None
    sample_size: int = 5
    mostly: float | None = None  # Fraction of rows that must pass
    timeout_seconds: float | None = 300.0
    graceful_degradation: bool = True
    log_errors: bool = True

    # VE-1: Result format
    result_format: ResultFormat | ResultFormatConfig = ResultFormat.SUMMARY

    # VE-5: Exception isolation
    catch_exceptions: bool = True          # False = abort on first error
    max_retries: int = 0                   # Retry count for transient errors
    partial_failure_mode: str = "collect"   # "collect" | "skip" | "raise"
```

### 필드

| 필드 | 유형 | 기본값 | 설명 |
|-------|------|---------|-------------|
| `columns` | `tuple[str, ...]` | `None` | 검사할 열 |
| `exclude_columns` | `tuple[str, ...]` | `None` | 제외할 열 |
| `severity_override` | `Severity` | `None` | 계산된 심각도 재정의 |
| `sample_size` | `int` | `5` | 수집할 표본 값 수 |
| `mostly` | `float` | `None` | 통과한 행의 비율이 지정한 기준(0.0~1.0)을 충족하면 검사를 통과합니다. |
| `timeout_seconds` | `float` | `300.0` | 유효성 검사 시간 초과 |
| `graceful_degradation` | `bool` | `True` | 실패로 처리하는 대신 오류가 난 항목을 건너뛰기 |
| `log_errors` | `bool` | `True` | 오류가 발생할 때 로그 |
| `result_format` | `ResultFormat \| ResultFormatConfig` | `SUMMARY` | 결과 세부 수준 (VE-1) |
| `catch_exceptions` | `bool` | `True` | (VE-5) 중단 대신 예외 분리 |
| `max_retries` | `int` | `0` | 일시적인 오류에 대한 재시도 횟수 (VE-5) |
| `partial_failure_mode` | `str` | `"collect"` | 부분 실패 처리 방법 : `"collect"` (부분 결과 수집), `"skip"` (디카드 제거), `"raise"` (재 인상) (VE-5) |

---

## 사용자 정의 검증기 만들기

### 간단한 예 <span id="simple-example"></span>

```python
from truthound.validators.base import Validator, ValidationIssue, ValidatorConfig
from truthound.types import Severity
import polars as pl

class PositiveValidator(Validator):
    """Check that numeric values are positive."""

    name = "positive_check"
    category = "range"

    def __init__(self, config: ValidatorConfig | None = None, **kwargs):
        super().__init__(config, **kwargs)

    def validate(self, lf: pl.LazyFrame) -> list[ValidationIssue]:
        issues = []
        df = lf.collect()

        # Get numeric columns to validate
        cols = self._get_target_columns(lf, dtype_filter=NUMERIC_TYPES)

        for col in cols:
            negative_count = df.filter(pl.col(col) < 0).height
            if negative_count > 0:
                total = df.height
                ratio = negative_count / total

                issues.append(ValidationIssue(
                    column=col,
                    issue_type="negative_values",
                    count=negative_count,
                    severity=self._calculate_severity(ratio),
                    details=f"{negative_count} negative values ({ratio:.1%})",
                ))

        return issues
```

### th.check() 사용

```python
import truthound as th
from my_validators import PositiveValidator

# Use custom validator instance
validator = PositiveValidator(columns=("amount", "quantity"))
report = th.check("data.csv", validators=[validator])

# Or register and use by name
from truthound.validators import BUILTIN_VALIDATORS
BUILTIN_VALIDATORS["positive"] = PositiveValidator

report = th.check("data.csv", validators=["positive"])
```

### @validator 데코레이터 사용하기

`@validator` 데코레이터는 값 수준 유효성 검사 함수에서 사용자 지정 유효성 검사를 만드는 간단한 방법을 제공합니다. 이 함수는 단일 값을 가져와서 유효한 경우 `True`을 반환해야 하며 유효하지 않은 경우 `False`를 반환합니다.

```python
import truthound as th

@th.validator
def is_positive(value: int) -> bool:
    """Check if a value is positive."""
    return value > 0

@th.validator
def is_valid_email_domain(value: str) -> bool:
    """Check if email has valid domain."""
    return value.endswith("@company.com")

# Use with th.check()
report = th.check("data.csv", validators=[is_positive, is_valid_email_domain])
```

데코레이터:

- `CustomValidator` 클래스에서 함수를 래핑합니다.
- 모든 적용 가능한 열에 자동으로 유효성 검사 적용
- 실패율에 근거를 둔 엄격을 산출합니다 (>30% = 높은, >10% = 중간, 그렇지 않으면 낮은)
- 함수 이름을 검증기 이름으로 사용합니다

DataFrame 또는 LazyFrame 전체에 액세스해야 하는 더 복잡한 유효성 검사 로직의 경우 대신 `Validator` 서브클래스(위의 [간단한 예](#simple-example) 참조)를 직접 사용해야 합니다.

---

## 내장 검증기

### 완전성

| 검증기 | 설명 |
|-----------|-------------|
| `NullValidator` | null 값 확인 |
| `NotNullValidator` | null이 없는지 확인 |
| `CompletenessRatioValidator` | 완료율 확인 |

### 고유성

| 검증기 | 설명 |
|-----------|-------------|
| `DuplicateValidator` | 중복된 행 확인 |
| `UniqueValidator` | 열 고유성 보장 |
| `PrimaryKeyValidator` | 기본 키 제약 조건 검증 |

### 범위

| 검증기 | 설명 |
|-----------|-------------|
| `RangeValidator` | 숫자 범위 확인 |
| `BetweenValidator` | 값 범위 확인 |
| `PositiveValidator` | 값이 양수인지 확인 |
| `NonNegativeValidator` | 음수가 아닌 값 보장 |

### 형식

| 검증기 | 설명 |
|-----------|-------------|
| `EmailValidator` | 이메일 형식 검증 |
| `PhoneValidator` | 전화 형식 검사 |
| `URLValidator` | URL 형식 검사 |
| `RegexValidator` | 사용자 정의 정규식 패턴 |

### 스키마

| 검증기 | 설명 |
|-----------|-------------|
| `TypeValidator` | 데이터 형식 검증 |
| `ColumnExistsValidator` | 열 존재 확인 |
| `SchemaValidator` | 전체 스키마 유효성 검사 |

전체 검증자 문서(289개의 검증자)는 [검증기 가이드](../guides/validators.md)을 참조하십시오.

---

## 오류 처리

### ValidationTimeoutError

유효성 검사가 설정된 시간 초과를 초과할 때 발생합니다.

```python
from truthound.validators.base import ValidationTimeoutError

try:
    issues = validator.validate_with_timeout(lf)
except ValidationTimeoutError as e:
    print(f"Timed out after {e.timeout_seconds}s")
```

### ColumnNotFoundError

필요한 열을 찾을 수 없을 때 발생합니다.

```python
from truthound.validators.base import ColumnNotFoundError

try:
    issues = validator.validate(lf)
except ColumnNotFoundError as e:
    print(f"Column '{e.column}' not found")
    print(f"Available: {e.available_columns}")
```

### ValidatorExecutionResult

오류 처리와 함께 유효성 검사 결과.

```python
from truthound.validators.base import ValidatorExecutionResult, ValidationResult

result = validator.validate_safe(lf)

if result.status == ValidationResult.SUCCESS:
    print(f"Found {len(result.issues)} issues")
elif result.status == ValidationResult.TIMEOUT:
    print(f"Timed out: {result.error_message}")
elif result.status == ValidationResult.SKIPPED:
    print(f"Skipped: {result.error_message}")
elif result.status == ValidationResult.FAILED:
    print(f"Failed: {result.error_message}")

# VE-5: Extended fields
if result.exception_info:
    print(f"Category: {result.exception_info.failure_category}")
    print(f"Retries: {result.retry_count}")
if result.partial_issues:
    print(f"Partial results collected: {len(result.partial_issues)}")
```

---

## SkipCondition (VE-4)에 대하여

이전 결과를 기반으로 검증기를 건너뛸 때를 선언합니다.

```python
from truthound.validators.base import SkipCondition

@dataclass(frozen=True)
class SkipCondition:
    depends_on: str                          # Upstream validator name
    skip_when: str = "failed"                # "failed" | "critical" | "any_issue"
    reason_template: str = "Skipped due to {depends_on} {skip_when}"
```

**skip_when의 형태:**

| 모드 | 건너뛰기 |
|------|-----------|
| `"failed"` | 업스트림이 실패 또는 TIMEOUT 종료됨 |
| `"critical"` | CRITICAL-Severity 이슈를 발생시킨 업스트림 |
| `"any_issue"` | 업스트림은 모든 문제를 생성 |

**사용법:**

```python
class RangeValidator(Validator):
    def get_skip_conditions(self) -> list[SkipCondition]:
        return [
            SkipCondition(depends_on="schema_check", skip_when="failed"),
            SkipCondition(depends_on="null_check", skip_when="critical"),
        ]
```

---

## ExceptionInfo (VE-5)에 대하여

자동 분류와 자세한 예외 정보.

```python
from truthound.validators.base import ExceptionInfo

@dataclass
class ExceptionInfo:
    raised_exception: bool = False
    exception_type: str | None = None
    exception_message: str | None = None
    exception_traceback: str | None = None
    retry_count: int = 0
    max_retries: int = 0
    is_retryable: bool = False
    validator_name: str | None = None
    column: str | None = None
    expression_alias: str | None = None
    failure_category: str = "unknown"
```

**예외 분류:**

| 분류 | 예외 유형 |
|----------|----------------|
| `transient` | `TimeoutError`, `ConnectionError`, `OSError`, `ValidationTimeoutError` |
| `configuration` | `ValueError`, `TypeError`, `KeyError`, `ColumnNotFoundError` |
| `data` | Polars `ComputeError`, `SchemaError` |
| `permanent` | 다른 모든 예외 |

**팩토리:**

```python
info = ExceptionInfo.from_exception(
    exc=some_error,
    validator_name="null_check",
    column="email",
)
print(info.failure_category)  # e.g., "transient"
print(info.is_retryable)      # True for transient errors
```

## 관련 문서

- [검증기 가이드](../guides/validators.md) - 모든 289 검증기
- [사용자 정의 검증기 튜토리얼](../tutorials/custom-validator.md) - 단계별 가이드
- [th.check()](core-functions.md#thcheck) - 검증기 사용
