# JSON 및 YAML

기계가 출력을 소비할 때 JSON을 사용합니다. 사람이 읽기 쉽고 diff가 가능한 구조화된 내보내기가 필요할 때 YAML을 사용하십시오.

JSON은 내장된 유효성 검사 리포터 레지스트리에 속합니다. YAML과 NDJSON은 SDK 템플릿 리포터이며 `get_reporter(...)`의 일부가 아닙니다.

## JSON 리포터

`json`은 내장 리포터 팩토리 표면의 일부입니다.

```python
from truthound.reporters import get_reporter

reporter = get_reporter("json", indent=2)
json_output = reporter.render(run_result)
```

### 일반적인 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `indent` | `int \| None` | `2` | 예쁜 인쇄 들여쓰기 |
| `sort_keys` | `bool` | `False` | 출력 키 정렬 |
| `ensure_ascii` | `bool` | `False` | ASCII가 아닌 문자를 탈출 |
| `include_null_values` | `bool` | `True` | null/빈 필드 유지 |
| `date_format` | `str` | `"iso"` | `iso` 또는 `timestamp` |

### 작업 흐름 예

```python
from truthound.reporters import get_reporter

reporter = get_reporter("json", indent=2)
reporter.write(run_result, "artifacts/validation.json")
```

JSON 페이로드는 프레젠테이션 지향이며 표준 `ValidationRunResult`으로 제작되었습니다.

## YAML 리포터

YAML 출력은 SDK 템플릿 리포터 제품군에서 제공합니다.

```python
from truthound.reporters.sdk.templates import YAMLReporter

reporter = YAMLReporter(indent=2, include_passed=False)
yaml_output = reporter.render(run_result)
```

### 일반적인 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `default_flow_style` | `bool` | `False` | 인라인 중첩 구조 |
| `indent` | `int` | `2` | YAML 들여쓰기 |
| `include_passed` | `bool` | `False` | 호환성 행 포함 |
| `sort_keys` | `bool` | `False` | 사전 키 정렬 |

### 출력 형태

YAML 리포터는 `validation_result:`에 뿌리를 둔 호환성 지향 문서를 생성합니다. 이는 SDK 템플릿의 예상 동작이며 `ValidationRunResult`로 유지되는 표준 3.0 런타임 계약을 변경하지 않습니다.

```yaml
validation_result:
  run_id: run_20260321_120000_abcd1234
  data_asset: customers.csv
  status: failure
  issues:
    - validator: null
      column: email
      severity: critical
      message: Found null values
```

## NDJSON 리포터

라인 지향 이벤트 파이프라인의 경우 SDK 템플릿 리포터를 사용하십시오.

```python
from truthound.reporters.sdk.templates import NDJSONReporter

reporter = NDJSONReporter()
ndjson_output = reporter.render(run_result)
```

좋은 적합:

- 로그 전달
- 스트리밍 섭취
- Splunk / ELK 스타일 파이프 라인
- 추가 감사 아티팩트

## 파일 출력

이 모든 리포터는 디스크에 직접 쓸 수 있습니다.

```python
from truthound.reporters import get_reporter
from truthound.reporters.sdk.templates import YAMLReporter

get_reporter("json").write(run_result, "validation.json")
YAMLReporter().write(run_result, "validation.yaml")
```

## 의존성 노트

- Core 리포터 인터페이스에서 `JSONReporter`을 사용할 수 있습니다.
- `YAMLReporter`은 `PyYAML`이 필요합니다.
- `NDJSONReporter`은 리포터 SDK 템플릿을 제공하지만 추가 기능이 없습니다.
  SDK 표면을 넘어서는 외부 의존성.
- `YAMLReporter` 및 `NDJSONReporter`은 내장에 포함되지 않습니다.
  `get_reporter(...)` 등록

## 올바른 형식을 선택

| 형식 | 사용 시기 |
|--------|----------|
| JSON | 다른 시스템이 출력을 분석합니다. |
| YAML | 검토자는 읽기 쉬운 구조화된 내보내기가 필요합니다. |
| NDJSON | 이벤트는 라인별로 스트리밍 또는 추가되어야 합니다. |

## 관련 문서

- [리포터 가이드](index.md)
- [HTML 및 Markdown](html-markdown.md)
- [CI/CD 리포터](ci-reporters.md)
- [파이썬 API: 리포터](../../python-api/reporters.md)
