# 콘솔 리포터

Console Reporter는 Rich 라이브러리를 사용하여 아름답게 채색된 유효성 검사 결과를 터미널로 출력합니다.

## 기본 사용법

```python
from truthound.reporters import get_reporter

reporter = get_reporter("console")
output = reporter.render(run_result)
print(output)

# Or print directly
reporter.print(run_result)
```

## 설정 옵션

`ConsoleReporterConfig`은 다음 옵션을 제공합니다.

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `color` | `bool` | `True` | ANSI 색상 출력 사용하기 |
| `width` | `int \| None` | `None` | 출력 폭 (없음 = 단자 폭) |
| `show_header` | `bool` | `True` | 헤더 섹션 표시 |
| `show_summary` | `bool` | `True` | 요약 통계 표시 |
| `show_issues_table` | `bool` | `True` | 문제 표 표시 |
| `compact` | `bool` | `False` | 컴팩트 모드(간단한 출력) |
| `severity_colors` | `dict[str, str]` | 기본 색상 맵 | 심각도 당 색상 |

### 기본 심각도 색상

```python
DEFAULT_SEVERITY_COLORS = {
    "critical": "bold red",
    "high": "red",
    "medium": "yellow",
    "low": "green",
    "info": "blue",
}
```

## 사용 예시

### 기본 사용법

```python
from truthound.reporters import get_reporter
from truthound.reporters.console_reporter import ConsoleReporterConfig

# Default settings
reporter = get_reporter("console")
output = reporter.render(result)

# Custom settings
config = ConsoleReporterConfig(
    color=True,
    width=120,
    compact=False,
    show_issues_table=True,
)
reporter = get_reporter("console", **config.__dict__)
```

### 컴팩트 모드

```python
reporter = get_reporter("console", compact=True)
output = reporter.render(result)
```

컴팩트 모드는 단일 라인 요약을 출력합니다:
```
✓ Validation PASSED: 10/10 validators passed (100.0%) in 0.05s
```

또는 실패시 :
```
✗ Validation FAILED: 8/10 validators passed (80.0%) - 2 critical, 0 high, 0 medium, 0 low issues
```

### 색상 비활성화

CI 환경이나 파일 출력에 대해 색상을 비활성화 할 수 있습니다.

```python
reporter = get_reporter("console", color=False)
```

### 직접 터미널 출력

`print()` 메서드는 Rich Console을 통해 터미널로 직접 출력됩니다.

```python
reporter = get_reporter("console")
reporter.print(run_result)  # Direct terminal output
```

## 출력 형식

### 전체 출력 (기본값)

```
╭─────────────────────────────────────────────────────────────╮
│              Truthound Validation Report                    │
╰─────────────────────────────────────────────────────────────╯

Data Asset: customer_data.csv
Run ID: abc123-def456
Status: FAILED
Timestamp: 2024-01-15 10:30:45

┌──────────────────────────────────────────────────────────────┐
│                         Summary                              │
├──────────────────────────────────────────────────────────────┤
│ Total Validators: 10                                         │
│ Passed: 8                                                    │
│ Failed: 2                                                    │
│ Pass Rate: 80.0%                                             │
│ Execution Time: 0.05s                                        │
└──────────────────────────────────────────────────────────────┘

Issues by Severity:
  🔴 Critical: 1
  🟠 High: 1
  🟡 Medium: 0
  🟢 Low: 0

┌──────────────┬──────────┬───────────┬─────────────────────────┐
│ Validator    │ Column   │ Severity  │ Message                 │
├──────────────┼──────────┼───────────┼─────────────────────────┤
│ NullValidator│ email    │ critical  │ 5 null values found     │
│ RangeValidator│ age     │ high      │ 3 values out of range   │
└──────────────┴──────────┴───────────┴─────────────────────────┘
```

## 클래스 속성

```python
class ConsoleReporter:
    name = "console"
    file_extension = ".txt"
    content_type = "text/plain"
```

## API 레퍼런스

### ConsoleReporter

```python
class ConsoleReporter(ValidationReporter[ConsoleReporterConfig]):
    """Rich-based console reporter."""

    def render(self, data: ValidationRunResult) -> str:
        """Render the canonical validation run result as string."""
        ...

    def print(self, data: ValidationRunResult) -> None:
        """Print the canonical validation run result directly to terminal."""
        ...

    def render_compact(self, data: ValidationRunResult) -> str:
        """Render compact single-line summary."""
        ...
```

## 의존성

Console Reporter는 Rich 라이브러리를 사용합니다.

```bash
pip install rich
```

Truthound의 기본 종속성에 리치가 포함되어 있습니다.
