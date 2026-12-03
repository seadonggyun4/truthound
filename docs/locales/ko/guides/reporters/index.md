# 리포터 가이드

Truthound 리포터는 `ValidationRunResult`을 인간, CI 시스템 및 다운스트림 자동화에 적합한 형식으로 렌더링합니다. 3.0에서 표준 런타임 입력은 `th.check()`가 반환하는 불변 유효성 검사 커널 결과입니다.

이 가이드는 필요할 때만 사용 가능합니다:

- 여러 형식으로 실행된 동일한 유효성 검사 렌더링
- 결과를 CI 주석 또는 요약에 게시
- 자동화를 위한 수출 구조화된 출력
- 3.0 리포터 SDK 위에 사용자 지정 리포터 빌드

## 빠른 시작

```python
import truthound as th
from truthound.reporters import get_reporter

run_result = th.check("data.csv")

# Built-in factory reporters
json_output = get_reporter("json").render(run_result)
markdown_output = get_reporter("markdown").render(run_result)

# Write directly to disk
get_reporter("html").write(run_result, "reports/data-quality.html")
```

## 리포터 유형

Truthound에는 서로 연동되는 여러 리포터 유형이 있습니다. 유형에 따라 사용하는 레지스트리가 다릅니다.

| 유형 | 여기서 시작 | 기본 입력 | 참고 |
|--------|------------|---------------|-------|
| 내장된 검증 리포터 | `get_reporter(...)` | `ValidationRunResult` | `console`, `json`, `markdown`, `html` 및 CI 별칭에 대한 씬 기본 레지스트리 |
| CI 플랫폼 전용 리포터 | `truthound.reporters.ci` | `ValidationRunResult` | 제공자별 주석, 요약 및 CI 아티팩트 |
| SDK 템플릿 및 사용자 지정 제작 | `truthound.reporters.sdk` | `ValidationRunResult` | YAML/CSV/NDJSON/JUnit/table 템플릿과 리포터 작성 도우미 |
| 품질 리포터 | `truthound.reporters.quality` | 품질 점수/보고 가능한 객체 | 별도의 규칙 품질 점수 보고 서브시스템 |

품질 점수 보고서에 `get_quality_reporter(...)`이 아닌 `get_reporter(...)`을 사용하십시오.

## 경로 선택

### 내장된 유효성 검사기 사용

표준 유효성 검사 실행 형식을 원할 경우 `get_reporter(...)`을 사용하십시오.

- `console`
- `json`
- `markdown`
- `html`
- `ci`
- `github`, `gitlab` 또는 `jenkins`와 같은 공급자 별칭

### CI 플랫폼 전용 리포터 사용

일반 JSON/Markdown 파일 대신 플랫폼 네이티브 주석, 빌드 요약 또는 코드 품질 아티팩트를 사용할 때는 `truthound.reporters.ci`을 사용합니다.

공개 입력은 여전히 `ValidationRunResult`에서 시작됩니다. 제공자 이미터는 내부적으로 포맷팅을 위해 `LegacyValidationResultView` 호환성 프로젝션으로 실행됩니다.

### SDK 템플릿 사용

다음과 같은 추가 내보내기 형식이 필요할 때 SDK 템플릿을 사용하십시오.

- `YAMLReporter`
- `CSVReporter`
- `NDJSONReporter`
- `JUnitXMLReporter`
- `TableReporter`

이들은 `truthound.reporters.sdk.templates` 이하 살고 얇은 내장 `get_reporter(...)` 표면의 일부가 아닙니다.

### 사용자 정의 리포터 만들기

원하는 경우 `ValidationReporter` 또는 리포터 SDK를 사용하십시오.

- 사용자 지정 서식 규칙
- 추가 필터링 또는 그룹화
- 조직별 수출
- 재사용 가능한 리포터 플러그인

먼저 `RunPresentation`부터 시작합니다. 도우미나 믹스인이 레거시 모양의 행을 필요로 할 때만 `to_legacy_view()`에 전화하십시오.

### 품질 리포터 사용

프로파일러 워크플로우에서 규칙 품질 점수를 보고할 때 `truthound.reporters.quality`을 사용합니다. 이는 자체 팩토리, 필터, 엔진 및 CLI 경로를 가진 별도의 하위 시스템입니다.

## 입력 모델

`ValidationRunResult`은 Truthound 3.0의 표준 리포터 입력입니다. 리포터는 여전히 내부적으로 레거시 호환성 객체를 조정할 수 있지만, 현재 문서와 새로운 사용자 지정 리포터는 실행 결과를 직접 타겟팅해야 합니다.

```python
import truthound as th

run_result = th.check("data.csv")

print(run_result.success)
print(len(run_result.checks))
print(len(run_result.issues))
print(run_result.source)
print(run_result.run_id)
```

3.0의 공통 문제 필드:

- `issue.validator_name`
- `issue.issue_type`
- `issue.column`
- `issue.severity`
- `issue.message`
- `issue.count`

## 내장 리포터 레지스트리

### 표준 출력

```python
from truthound.reporters import get_reporter

reporter = get_reporter("console")
print(reporter.render(run_result))
```

### 한 번의 실행으로 여러 출력

```python
from truthound.reporters import get_reporter

for fmt in ["json", "markdown", "html"]:
    reporter = get_reporter(fmt)
    reporter.write(run_result, f"reports/result{reporter.file_extension}")
```

### CI-원본 출력

```python
from truthound.reporters import get_reporter

github_reporter = get_reporter("github")
exit_code = github_reporter.report_to_ci(run_result)
```

내장된 팩토리은 CI 별칭을 노출하지만, 풍부한 CI 제품군은 공급자별 옵션을 직접 제어해야 할 때 `truthound.reporters.ci` 미만으로 유지됩니다.

## SDK 템플릿 리포터

SDK를 통해 미리 만들어진 리포터 클래스입니다.

```python
from truthound.reporters.sdk.templates import (
    CSVReporter,
    JUnitXMLReporter,
    NDJSONReporter,
    TableReporter,
    YAMLReporter,
)

yaml_output = YAMLReporter().render(run_result)
xml_output = JUnitXMLReporter().render(run_result)
```

권장된 용도:

| 리포터 | 권장 용도 |
|----------|----------|
| `YAMLReporter` | 인간에 의해 읽히는 구조화된 수출 |
| `CSVReporter` | 스프레드시트 워크플로우 |
| `NDJSONReporter` | 이벤트/로그 파이프라인 |
| `JUnitXMLReporter` | 테스트 보고서 수집 |
| `TableReporter` | 텍스트 표 압축 |

## 주요 워크플로우

### 자동화를 위한 JSON, 인간을 위한 Markdown

```python
from truthound.reporters import get_reporter

json_reporter = get_reporter("json")
markdown_reporter = get_reporter("markdown")

json_reporter.write(run_result, "artifacts/validation.json")
markdown_reporter.write(run_result, "artifacts/validation.md")
```

### HTML 보고서와 적절한 의존성 기대

```python
from truthound.reporters import get_reporter

html_reporter = get_reporter("html", title="Customer Quality Report")
html_reporter.write(run_result, "site/customer-quality.html")
```

`html` 출력은 `jinja2`을 사용합니다. 모든 환경에서 전체 HTML 렌더러를 사용하려면 보고 엑스트라를 설치하십시오.

### 사용자 지정 리포터 등록

```python
from truthound.reporters.base import ReporterConfig, ValidationReporter
from truthound.reporters.factory import register_reporter


@register_reporter("severity-summary")
class SeveritySummaryReporter(ValidationReporter[ReporterConfig]):
    name = "severity-summary"
    file_extension = ".txt"
    content_type = "text/plain"

    @classmethod
    def _default_config(cls) -> ReporterConfig:
        return ReporterConfig()

    def render(self, data) -> str:
        presentation = self.present(data)
        counts = presentation.issue_counts_by_severity
        return "\n".join(
            [
                f"status={presentation.status}",
                f"critical={counts.get('critical', 0)}",
                f"high={counts.get('high', 0)}",
                f"medium={counts.get('medium', 0)}",
                f"low={counts.get('low', 0)}",
            ]
        )
```

## 리포터 유형

| 유형 | 초기 계약 | 여기서 시작 |
|--------|-------------------|------------|
| 콘솔 | 터미널 우선 인간 출력 | [콘솔 리포터](console.md) |
| JSON/YAML 데이터 시트 | 기계 읽기 쉬운 구조화된 산출 | [JSON 및 YAML](json-yaml.md) |
| HTML/마크다운 | 문서, 아티팩트, 정적 게시 | [HTML 및 Markdown](html-markdown.md) |
| CI/CD | 플랫폼 주석 및 요약 | [CI/CD 리포터](ci-reporters.md) |
| SDK | 사용자 정의 리포터 구현 | [리포터 SDK](../reporter-sdk.md) |
| 품질 | 규칙 품질 점수 보고서 및 필터 | [품질 리포터 가이드](../quality-reporter.md) |

## 문제 해결

### Python에서 YAML 또는 JUnit이 필요하지만 `get_reporter(...)`은 노출되지 않습니다.

SDK 템플릿을 직접 사용하십시오.

```python
from truthound.reporters.sdk.templates import YAMLReporter, JUnitXMLReporter
```

이러한 형식은 기본 제공 유효성 검사 리포터 레지스트리가 아닌 SDK 템플릿 제품군의 일부입니다.

### legacy report-like object 를 가지고 있습니다.

현재 코드는 `ValidationRunResult`을 통과하는 것을 선호한다. 리포터 어댑터는 호환성을 위해 여전히 존재하지만, 새로운 문서와 새로운 통합은 실행 결과 모델에 표준화되어야 한다.

### `run_result.issues`보다 더 풍부한 액세스를 원합니다.

사용자 정의 리포터에서는 다음을 사용합니다:

```python
presentation = self.present(run_result)
legacy_view = presentation.to_legacy_view()
```

`presentation`은 공유 3.0 렌더링 모델을 제공하는 반면, `legacy_view`은 평평한 결과 행에서 작동하는 도우미 믹스인에 대한 호환성 프로젝션을 제공합니다.

## 관련 문서

- [파이썬 API: 리포터](../../python-api/reporters.md)
- [콘솔 리포터](console.md)
- [JSON 및 YAML](json-yaml.md)
- [HTML 및 Markdown](html-markdown.md)
- [CI/CD 리포터](ci-reporters.md)
- [리포터 SDK](../reporter-sdk.md)
- [품질 리포터 가이드](../quality-reporter.md)
