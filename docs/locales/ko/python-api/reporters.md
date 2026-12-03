# 리포터

`ValidationRunResult`를 위한 산출 표면.

## 캐논 계약

Truthound 3.0 리포터 API는 `ValidationRunResult` 주위에 구축됩니다.

- `th.check()` 반환 `ValidationRunResult`
- `truthound.reporters` 지원되는 입력을 해당 모델에 정식화합니다.
- 내장된 검증 리포터가 `RunPresentation` 공유로 렌더링
- consistent `truthound.stores.results.ValidationResult` 객체는 여전히 어댑터 경계를 통해 수락되지만, 선호되는 런타임 계약은 아닙니다.

새 코드를 시작하는 경우 `ValidationRunResult`을 직접 전달하십시오.

## 용도에 맞는 리포터 유형 선택

Truthound의 리포터 서페이스는 서로 관련이 있지만 모두 동일한 레지스트리나 서브시스템은 아닙니다.

| 유형 | 진입점 | 기본 입력 | 무엇을 위한 것인가 |
|--------|-------------|---------------|----------------|
| 내장된 검증 리포터 | `truthound.reporters.get_reporter(...)` | `ValidationRunResult` | JSON, Markdown, HTML, 콘솔 및 CI 별칭 |
| CI 플랫폼 전용 리포터 | `truthound.reporters.ci` | `ValidationRunResult` | 플랫폼별 주석, 요약 및 아티팩트 |
| SDK 템플릿 | `truthound.reporters.sdk.templates` | `ValidationRunResult` | YAML, CSV, NDJSON, JUnit XML, 테이블 출력 |
| 품질 보고 하위 시스템 | `truthound.reporters.quality` | 품질 점수/보고 가능한 객체 | 규칙 품질 점수 보고서, 필터 및 파이프라인 |

`truthound.reporters.quality`은 내장된 `get_reporter(...)` 레지스트리의 일부가 아닙니다.

## 빠른 시작

```python
import truthound as th
from truthound.reporters import get_reporter
from truthound.reporters.sdk.templates import YAMLReporter

run_result = th.check("data.csv")

json_output = get_reporter("json").render(run_result)
markdown_output = get_reporter("markdown").render(run_result)
yaml_output = YAMLReporter().render(run_result)

get_reporter("html").write(run_result, "report.html")
```

## 붙박이 `get_reporter(...)` 기입

내장 레지스트리는 의도적으로 얇습니다. 리포지터의 모든 하위 시스템이 아닌 표준 유효성 검사 실행 형식과 CI 별칭을 다룹니다.

| 형식 | 리포터 | 참고 |
|--------|----------|-------|
| `console` | `ConsoleReporter` | 부유한 끝 산출 |
| `json` | `JSONReporter` | 기계 판독 가능한 검증 페이로드 |
| `markdown` | `MarkdownReporter` | 문서, PR 코멘트, 위키 출력 |
| `html` | `HTMLReporter` | 브라우저 친화적 검증 보고서 페이지 |
| `ci` | 플랫폼 자동 검출 | 활성 CI 리포터를 선택합니다 |
| `github` | `GitHubActionsReporter` | GitHub 주석 및 요약 |
| `gitlab` | `GitLabCIReporter` | GitLab CI/코드 품질 출력 |
| `jenkins` | `JenkinsReporter` | 젠킨스 지향적 CI 출력 |
| `azure` | `AzureDevOpsReporter` | Azure DevOps 로깅 명령 |
| `circleci` | `CircleCIReporter` | CircleCI 메타 데이터 출력 |
| `bitbucket` | `BitbucketPipelinesReporter` | Bitbucket 파이프라인 요약 |

이 레지스트리 외부에 있는 가족에 대 한 직접 가져오기를 사용 하 여:

- SDK 템플릿: `truthound.reporters.sdk.templates`
- 사용자 정의 리포터 작성: `truthound.reporters.sdk`
- 품질 서브 시스템: `truthound.reporters.quality`

## 공유 입력 모델

코드와 문서 전체에 `ValidationRunResult` 용어를 사용하십시오.

```python
import truthound as th
from truthound.reporters import get_reporter

run_result = th.check("data.csv")

print(run_result.run_id)
print(len(run_result.checks))
print(len(run_result.issues))

reporter = get_reporter("json")
print(reporter.render(run_result))
```

검증 리포터는 실행 결과에서 `RunPresentation` 공유 모델을 구축합니다. 이것이 JSON, HTML, Markdown 및 CI 출력을 정렬 상태로 유지합니다.

## 검증 결과용 내장 리포터

### `ConsoleReporter`

```python
from truthound.reporters.console_reporter import ConsoleReporter

reporter = ConsoleReporter(color=True, compact=False)
print(reporter.render(run_result))
```

### `JSONReporter`

```python
from truthound.reporters.json_reporter import JSONReporter

reporter = JSONReporter(indent=2, include_null_values=True)
print(reporter.render(run_result))
```

대표 출력 형태:

```json
{
  "report_type": "validation",
  "generated_at": "2026-03-21 20:41:09",
  "title": "Truthound Validation Report",
  "result": {
    "run_id": "run_20260321_204109_2770ac12",
    "run_time": "2026-03-21T20:41:09.672591",
    "data_asset": "dict",
    "status": "failure",
    "success": false
  },
  "statistics": {
    "total_validators": 5,
    "passed_validators": 3,
    "failed_validators": 2
  },
  "issues": [
    {
      "validator": "unique",
      "column": "id",
      "issue_type": "unique_violation",
      "severity": "critical"
    }
  ]
}
```

### `MarkdownReporter`

```python
from truthound.reporters.markdown_reporter import MarkdownReporter

reporter = MarkdownReporter(include_toc=True, include_badges=True)
markdown = reporter.render(run_result)
```

### `HTMLReporter`

```python
from truthound.reporters.html_reporter import HTMLReporter

reporter = HTMLReporter(title="Customer Data Quality")
reporter.write(run_result, "report.html")
```

`HTMLReporter`은 `jinja2`이 필요합니다. 프로덕션 문서나 CI에서 HTML 출력을 원한다면 보고 엑스트라를 설치하세요.

## CI 플랫폼 전용 리포터

CI 가족은 `truthound.reporters.ci` 미만에 살고 있습니다.

```python
from truthound.reporters.ci import GitHubActionsReporter

reporter = GitHubActionsReporter()
exit_code = reporter.report_to_ci(run_result)
```

공개 입력은 `ValidationRunResult`이지만 CI 리포터는 공유 프레젠테이션 모델을 구축 한 후 `LegacyValidationResultView` 호환성 프로젝션에 대해 내부적으로 포맷합니다. 이 분할은 의도적입니다. 외부 코드는 표준 실행 결과를 전달하고 CI 방출기는 제공자 별 주석 및 요약에 필요한 평평한 모양을 얻습니다.

## SDK 템플릿 및 사용자 지정 리포터

Truthound은 또한 `truthound.reporters.sdk.templates`에 따라 선택적 템플릿 리포터를 배송합니다. 이들은 내장 된 `get_reporter(...)` 레지스트리의 일부가 아니지만 직접 가져올 수 있습니다.

| 클래스 | 경로 가져오기 | 일반적인 사용 |
|------|-------------|-------------|
| `YAMLReporter` | `truthound.reporters.sdk.templates` | 인간 읽기 쉬운 구조화 수출 |
| `CSVReporter` | `truthound.reporters.sdk.templates` | 스프레드시트 워크플로우 |
| `NDJSONReporter` | `truthound.reporters.sdk.templates` | 로그/이벤트 파이프라인 |
| `JUnitXMLReporter` | `truthound.reporters.sdk.templates` | 테스트 보고서 통합 |
| `TableReporter` | `truthound.reporters.sdk.templates` | 일반 텍스트 또는 컴팩트 테이블 |

```python
from truthound.reporters.sdk.templates import JUnitXMLReporter, YAMLReporter

yaml_output = YAMLReporter().render(run_result)
xml_output = JUnitXMLReporter().render(run_result)
```

새로운 사용자 지정 리포터의 경우 하위 클래스 `ValidationReporter` 그래서 당신은 3.0 표준화 및 프리젠 테이션 흐름을 상속합니다.

```python
from truthound.core.results import ValidationRunResult
from truthound.reporters.base import ReporterConfig, ValidationReporter


class CSVReporter(ValidationReporter[ReporterConfig]):
    name = "csv"
    file_extension = ".csv"
    content_type = "text/csv"

    @classmethod
    def _default_config(cls) -> ReporterConfig:
        return ReporterConfig()

    def render(self, data: ValidationRunResult) -> str:
        presentation = self.present(data)
        lines = ["validator,column,issue_type,severity,count"]
        for issue in presentation.issues:
            lines.append(
                f"{issue.validator_name},{issue.column},{issue.issue_type},{issue.severity},{issue.count}"
            )
        return "\n".join(lines)
```

내장 레지스트리를 통해 사용 가능하게 하려면 런타임에 등록하십시오.

```python
from truthound.reporters import register_reporter

register_reporter("csv", CSVReporter)
```

## 관련 그러나 분리: 품질보고

`truthound.reporters.quality`는 별도의 품질 점수 보고 시스템입니다. 주요 입력은 `get_quality_reporter(...)` 및 보고 가능한 품질 점수 객체이며, `ValidationRunResult`는 사용하지 않습니다.

```python
from truthound.reporters.quality import get_quality_reporter

reporter = get_quality_reporter("console")
```

`th.check()`으로 반환된 유효성 검사 실행을 렌더링할 때가 아니라 프로파일러의 규칙 품질 점수를 보고할 때 사용합니다.

## 호환성 노트

- `truthound.stores.results.ValidationResult`을 리포터에 직접 전달하는 것은 호환 경로이지 기본 3.0 계약이 아닙니다.
- 이전 문서나 플러그인을 마이그레이션하는 경우 `ValidationRunResult`을 진리의 원천으로 간주하고 경계에서 오래된 DTO를 조정하십시오.
- 레거시 `Report` 개체는 3.0에서 정식 리포터 입력이 아닙니다.
- 제거된 런타임 `Report` 가정에 대한 업그레이드 지침은 [3.0 마이그레이션](../guides/migration-3.0.md)을 참조하십시오.

## 함께 읽을 문서

- [Core 함수](core-functions.md)
- [가이드: 리포터](../guides/reporters/index.md)
- [가이드: 리포터 SDK](../guides/reporter-sdk.md)
- [품질 보고서: Quality Reporter](../guides/quality-reporter.md)
- [가이드: DataDocs](../guides/datadocs/index.md)
- [3.0 마이그레이션](../guides/migration-3.0.md)
