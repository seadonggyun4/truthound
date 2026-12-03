# truthound new validator

보일러플레이트 코드를 사용한 사용자 지정 검증자를 만듭니다.

## 명령 구문

```bash
truthound new validator <name> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `name` | 예 | 검증기 이름 (snake_case) |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--output` | `-o` | `.` | 출력 디렉터리 |
| `--template` | `-t` | `basic` | 템플릿 형식 |
| `--author` | `-a` | None | 작성자 이름 |
| `--description` | `-d` | None | 검증기 설명 |
| `--category` | `-c` | `custom` | 검증기 카테고리 |
| `--tests/--no-tests` | | `--tests` | 테스트 코드 생성 |
| `--docs/--no-docs` | | `--no-docs` | 문서 생성 |
| `--severity` | `-s` | `MEDIUM` | 기본 심각도 수준 |
| `--pattern` | | None | 정규식 패턴(패턴 템플릿용) |
| `--min` | | None | 최소값 (범위 템플릿) |
| `--max` | | None | 최대값 (범위 템플릿) |

## 설명

`new validator` 명령은 검증기 보일러 플레이트를 생성합니다.

1. **생성** 검증기 클래스 파일
2. **생성** 테스트 파일 (선택 사항)
3. **생성** 문서 (선택 사항)
4. **설정** 적당한 구조

## 템플릿

| 템플릿 | 설명 | 권장 용도 |
|----------|-------------|----------|
| `basic` | 최소 검증자 구조 | 간단한 검사 |
| `column` | 열 수준 검증기 | 대상 열 유효성 검사 |
| `pattern` | Regex 패턴 매칭 | 형식 유효성 검사 |
| `range` | 숫자 범위 검증기 | 경계 검사 |
| `comparison` | 교차 열 비교 | 열 관계 |
| `composite` | 다중 검증기 조합 | 복잡한 규칙 |
| `full` | 모든 기능 포함 | 운영 검증자 |

## 예제

### 기본 검증기

```bash
truthound new validator my_validator
```

생성 된 구조:
```
./my_validator/
├── __init__.py
├── validator.py
└── tests/
    └── test_validator.py
```

생성 된 코드 (`my_validator/validator.py`):
```python
from truthound.validators.base import Validator
from truthound.validators.report import ValidationIssue

class MyValidator(Validator):
    """Custom validator: my_validator"""

    name = "my_validator"
    severity = "MEDIUM"

    def validate(self, df, columns=None):
        issues = []
        # Add validation logic here
        return issues
```

### 열 검증기

```bash
truthound new validator null_check --template column --tests
```

생성된 코드:
```python
from truthound.validators.base import Validator
from truthound.validators.report import ValidationIssue
import polars as pl

class NullCheckValidator(Validator):
    """Column-level validator: null_check"""

    name = "null_check"
    severity = "MEDIUM"

    def __init__(self, columns=None):
        self.columns = columns

    def validate(self, df, columns=None):
        issues = []
        target_columns = columns or self.columns or df.columns

        for col in target_columns:
            if col not in df.columns:
                continue
            # Add column validation logic here

        return issues
```

### 패턴 검증자

```bash
truthound new validator email_format --template pattern --pattern "^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$"
```

생성된 코드:
```python
import re
from truthound.validators.base import Validator
from truthound.validators.report import ValidationIssue

class EmailFormatValidator(Validator):
    """Pattern validator: email_format"""

    name = "email_format"
    severity = "MEDIUM"
    pattern = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")

    def validate(self, df, columns=None):
        issues = []
        for col in columns or df.columns:
            if df[col].dtype != pl.Utf8:
                continue
            non_matching = df.filter(
                ~pl.col(col).str.contains(self.pattern.pattern)
            )
            if len(non_matching) > 0:
                issues.append(ValidationIssue(
                    validator=self.name,
                    column=col,
                    message=f"Found {len(non_matching)} values not matching pattern",
                    severity=self.severity,
                ))
        return issues
```

### 범위 검증기

```bash
truthound new validator percentage --template range --min 0 --max 100
```

생성된 코드:
```python
from truthound.validators.base import Validator
from truthound.validators.report import ValidationIssue
import polars as pl

class PercentageValidator(Validator):
    """Range validator: percentage"""

    name = "percentage"
    severity = "MEDIUM"
    min_value = 0
    max_value = 100

    def validate(self, df, columns=None):
        issues = []
        for col in columns or df.columns:
            if not df[col].dtype.is_numeric():
                continue
            out_of_range = df.filter(
                (pl.col(col) < self.min_value) | (pl.col(col) > self.max_value)
            )
            if len(out_of_range) > 0:
                issues.append(ValidationIssue(
                    validator=self.name,
                    column=col,
                    message=f"Found {len(out_of_range)} values outside range [{self.min_value}, {self.max_value}]",
                    severity=self.severity,
                ))
        return issues
```

### 모든 기능을 갖춘 검증기

```bash
truthound new validator customer_data \
  --template full \
  --docs \
  --author "John Doe" \
  --description "Validates customer data integrity" \
  --category compliance
```

생성 된 구조:
```
./customer_data/
├── __init__.py
├── validator.py
├── docs/
│   └── README.md
├── examples/
│   └── basic_usage.py
└── tests/
    └── test_validator.py
```

### 사용자 정의 출력 디렉터리

```bash
truthound new validator my_check -o ./validators/
```

`./validators/my_check/` 디렉토리에 파일을 만듭니다.

### 비교 검증기

```bash
truthound new validator date_order --template comparison
```

열 간의 관계를 검증하는 경우(e.g., start_date < end_date).

### 합성 검증기

```bash
truthound new validator full_address --template composite
```

여러 개의 validation rule을 하나로 결합하는 것

## 템플릿 비교

| 템플릿 | 열 | 패턴 | 범위 | 테스트 | 문서 |
|----------|---------|---------|-------|-------|------|
| basic | - | - | - | 예 | - |
| column | 예 | - | - | 예 | - |
| pattern | 예 | 예 | - | 예 | - |
| range | 예 | - | 예 | 예 | - |
| comparison | 멀티 | - | - | 예 | - |
| composite | 멀티 | - | - | 예 | - |
| full | 예 | 옵션 | 옵션 | 예 | 예 |

## 사용 사례

### 1. 사업 규칙의 유효성 검사

```bash
truthound new validator order_status \
  --template pattern \
  --pattern "^(pending|confirmed|shipped|delivered|cancelled)$" \
  --description "Validate order status values"
```

### 2. 데이터 품질 확인

```bash
truthound new validator price_range \
  --template range \
  --min 0.01 \
  --max 999999.99 \
  --severity HIGH
```

### 3. 준수 검증

```bash
truthound new validator ssn_format \
  --template pattern \
  --pattern "^\d{3}-\d{2}-\d{4}$" \
  --category compliance \
  --docs
```

### 4. 다 란 검증

```bash
truthound new validator date_sequence \
  --template comparison \
  --description "Ensure created_at < updated_at"
```

## 생성 된 테스트 코드

```python
import pytest
import polars as pl
from my_validator import MyValidator

class TestMyValidator:
    def test_validate_valid_data(self):
        df = pl.DataFrame({
            "col1": [1, 2, 3],
            "col2": ["a", "b", "c"],
        })
        validator = MyValidator()
        issues = validator.validate(df)
        assert len(issues) == 0

    def test_validate_invalid_data(self):
        df = pl.DataFrame({
            "col1": [None, 2, 3],
        })
        validator = MyValidator()
        issues = validator.validate(df)
        # Add assertions based on your validation logic
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 생성 오류 |
| 2 | 유효하지 않은 인자 |

## 관련 명령

- [`new reporter`](new-reporter.md) - 사용자 지정 리포터 만들기
- [`new plugin`](new-plugin.md) - 플러그인 패키지 만들기
- [`new templates`](new-templates.md) - 사용 가능한 템플릿 목록

## 관련 문서

- [스캐폴딩 개요](index.md)
- [사용자 정의 검증기 튜토리얼](../../tutorials/custom-validator.md)
- [검증기 가이드](../../guides/validators.md)
