# truthound new reporter

3.0 리포터 계약에 맞는 리포터 기본 파일을 생성합니다.

## 명령 구문

```bash
truthound new reporter <name> [OPTIONS]
```

## 생성 되는 것

템플릿으로 생성한 패키지에는 다음 항목이 포함됩니다:

- `ValidationReporter` 구현
- 리포터 설정 데이터 클래스
- 선택적인 시험
- 선택적 문서

생성된 코드는 이전 pre-3.0 보고서 개체 표면이 아닌 `ValidationRunResult`을 대상으로 합니다.

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--output` | `-o` | `.` | 출력 디렉터리 |
| `--template` | `-t` | `basic` | `basic` 또는 `full` |
| `--author` | `-a` | None | 작성자 이름 |
| `--description` | `-d` | None | 리포터 설명 |
| `--tests/--no-tests` | | `--tests` | 테스트 생성 |
| `--docs/--no-docs` | | `--no-docs` | 문서 생성 |
| `--extension` | `-e` | `.txt` | 출력 파일 확장자 |
| `--content-type` | | `text/plain` | MIME 콘텐츠 유형 |

## 기본 예

```bash
truthound new reporter my_reporter
```

생성 된 구조:

```text
./my_reporter/
├── __init__.py
└── reporter.py
```

대표 생성 코드:

```python
from dataclasses import dataclass
from typing import TYPE_CHECKING

from truthound.reporters.base import ReporterConfig, ValidationReporter
from truthound.reporters.factory import register_reporter

if TYPE_CHECKING:
    from truthound.core import ValidationRunResult


@dataclass
class MyReporterReporterConfig(ReporterConfig):
    include_passed: bool = False
    include_samples: bool = True
    max_issues: int | None = None


@register_reporter("my_reporter")
class MyReporterReporter(ValidationReporter[MyReporterReporterConfig]):
    name = "my_reporter"
    file_extension = ".txt"
    content_type = "text/plain"

    @classmethod
    def _default_config(cls) -> MyReporterReporterConfig:
        return MyReporterReporterConfig()

    def render(self, data: "ValidationRunResult") -> str:
        presentation = self.present(data)
        legacy_view = presentation.to_legacy_view()
        results = [r for r in legacy_view.results if not r.success]

        lines = [
            f"Validation Report: {presentation.source}",
            f"Status: {presentation.status}",
            f"Run ID: {presentation.run_id}",
            "",
        ]

        for result in results:
            lines.append(f"{result.validator_name}: {result.message}")

        return "\\n".join(lines)
```

## 전체 템플릿

```bash
truthound new reporter detailed_report --template full --docs
```

전체 템플릿은 SDK 믹스인 및 다음과 같은 더 많은 구성 노브를 추가합니다.

- sorting
- 심각도 필터링
- 풍부한 직렬화 도우미
- 문서와 테스트를 위한 기본 파일 생성

## 생성된 리포터의 계약

리포터 템플릿은 다음 3.0 개념을 기반으로 합니다.

- `ValidationReporter`
- `ReporterConfig`
- `ValidationRunResult`
- `RunPresentation`
- `presentation.to_legacy_view()`을 통한 호환성 행은 도우미 또는
  formatter는 정말로 레거시 모양의 행을 필요로 합니다.

생성 된 코드 또는 사용자 지정 코드에서 문제 메타데이터가 필요한 경우 다음과 같은 필드를 사용합니다.

- `result.validator_name`
- `result.column`
- `result.severity`
- `result.message`

## 전형적인 후속

기본 파일을 생성한 후:

1. 형식별 옵션에 대한 구성 데이터 클래스를 조정합니다.
2. `presentation = self.present(data)`을 사용하여 높은 수준의 요약 데이터를 사용합니다.
3. 당신이 평평하게 할 때 `legacy_view = presentation.to_legacy_view()` 사용
   테이블 또는 그룹 도우미의 호환성 행.
4. `get_reporter(...)`을 통해 전화할 리포터 이름을 등록합니다.

## 관련 문서

- [리포터 가이드](../../guides/reporters/index.md)
- [리포터 SDK](../../guides/reporter-sdk.md)
- [파이썬 API: 리포터](../../python-api/reporters.md)
