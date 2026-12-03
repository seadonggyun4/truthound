# 리포터 SDK

이 페이지는 중첩된 리포터-가이드 링크에 대한 호환성 브리지입니다.

정식 리포터 SDK 문서 라이브에서
[리포터 SDK](../reporter-sdk.md).

다음을 위해 해당 페이지 사용:

- `ValidationRunResult`에 근거한 3.0 저작 계약
- `ValidationReporter` + `RunPresentation` 워크플로우
- `to_legacy_view()`이 적절한시기에 대한 지침
- SDK 템플릿, 빌더, 믹스인, 스키마 도우미 및 테스트 유틸리티

만약 당신이 리포터 가이드에서 여기 도착, 당신은 또한 다시 갈 수 있습니다.
[리포터 가이드](index.md) 가족사진
```python
from truthound.reporters.sdk import StreamingMixin

class MyReporter(StreamingMixin, ValidationReporter):
    def render(self, data):
        legacy_view = self.present(data).to_legacy_view()
        # Generate in chunks
        for chunk in self.stream_results(legacy_view.results, chunk_size=100):
            yield self.format_chunk(chunk)

    def render_lines(self, data):
        legacy_view = self.present(data).to_legacy_view()
        # Line-by-line streaming
        formatter = lambda r: f"{r.validator_name}: {r.message}"
        return self.render_streaming(legacy_view.results, formatter)
```

**주요 메서드:**

| 방법 | 설명 |
|--------|-------------|
| `stream_results(results, chunk_size)` | 청크 반복기 |
| `stream_lines(results, formatter)` | 라인 반복기 |
| `render_streaming(results, formatter)` | 스트리밍 결과를 문자열에 결합 |

---

## 빌더

### @create_reporter 데코레이터

리포터로 변환 기능:

```python
from truthound.reporters.sdk import create_reporter

@create_reporter(
    name="simple",
    extension=".txt",
    content_type="text/plain"
)
def render_simple(result, config):
    """Simple text reporter."""
    lines = [
        f"Source: {result.source}",
        f"Status: {'PASS' if result.success else 'FAIL'}",
        f"Issues: {len(result.issues)}",
    ]
    return "\n".join(lines)

# Automatically registered
from truthound.reporters import get_reporter
reporter = get_reporter("simple")
```

### @create_validation_reporter 데코레이터

전체 ValidationReporter 기능을 포함:

```python
from truthound.reporters.sdk import create_validation_reporter
from truthound.reporters.base import ReporterConfig

class MyConfig(ReporterConfig):
    prefix: str = ">"
    include_timestamp: bool = True

@create_validation_reporter(
    name="prefixed",
    extension=".txt",
    config_class=MyConfig
)
def render_prefixed(result, config):
    status = "PASS" if result.success else "FAIL"
    lines = []
    if config.include_timestamp:
        lines.append(f"{config.prefix} Time: {result.run_time}")
    lines.append(f"{config.prefix} Status: {status}")
    return "\n".join(lines)
```

### ReporterBuilder

플루언트 빌더 패턴:

```python
from truthound.reporters.sdk import ReporterBuilder

# ReporterBuilder takes name in constructor
reporter_class = (
    ReporterBuilder("custom")
    .with_extension(".custom")
    .with_content_type("text/plain")
    .with_mixin(FormattingMixin)
    .with_mixin(FilteringMixin)
    .with_renderer(lambda self, data: f"Status: {'PASS' if data.success else 'FAIL'}")
    .build()
)

# Create instance
instance = reporter_class()
output = instance.render(run_result)
```

**빌더 메서드:**

| 방법 | 설명 |
|--------|-------------|
| `ReporterBuilder(name)` | 리포터 이름으로 빌더 생성 |
| `with_extension(ext)` | 파일 확장자 설정 |
| `with_content_type(type)` | MIME 형식 설정 |
| `with_mixin(mixin_class)` | 믹스인 추가 |
| `with_mixins(*mixins)` | 여러 믹스인 추가 |
| `with_config_class(cls)` | 설정 클래스 지정 |
| `with_renderer(func)` | render 함수 지정 (자아, 데이터를 인자로 받음) |
| `with_post_processor(func)` | 후처리기 함수 추가 |
| `with_attribute(name, value)` | 클래스 속성 추가 |
| `register_as(name)` | 팩토리 등록 이름 지정 |
| `build()` | 리포터 클래스 만들기 |

---

## 템플릿

SDK는 미리 정의된 리포터 템플릿을 제공합니다.

### CSVReporter

```python
from truthound.reporters.sdk import CSVReporter

reporter = CSVReporter(
    delimiter=",",
    include_header=True,
    include_passed=False,
    quoting="minimal"  # minimal, all, none, nonnumeric
)
csv_output = reporter.render(result)
```

**CSVReporterConfig 옵션:**

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `delimiter` | `str` | `","` | 필드 구분자 |
| `include_header` | `bool` | `True` | 헤더 행 포함 |
| `include_passed` | `bool` | `False` | 전달된 항목 포함 |
| `quoting` | `str` | `"minimal"` | 인용 스타일 |
| `columns` | `list[str]` | `None` | 포함할 열(없음=모두) |

### YAMLReporter

```python
from truthound.reporters.sdk import YAMLReporter

reporter = YAMLReporter(
    default_flow_style=False,
    indent=2,
    include_passed=False,
    sort_keys=False
)
yaml_output = reporter.render(result)
```

**YAMLReporterConfig 옵션:**

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `default_flow_style` | `bool` | `False` | 흐름 스타일 사용 |
| `indent` | `int` | `2` | 들여쓰기 크기 |
| `include_passed` | `bool` | `False` | 전달된 항목 포함 |
| `sort_keys` | `bool` | `False` | 키 정렬 |

### JUnitXMLReporter

CI/CD 통합을 위한 JUnit XML 형식:

```python
from truthound.reporters.sdk import JUnitXMLReporter

reporter = JUnitXMLReporter(
    testsuite_name="Truthound Validation",
    include_stdout=True,
    include_properties=True
)
xml_output = reporter.render(result)
```

**JUnitXMLReporterConfig 옵션:**

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `testsuite_name` | `str` | `"Truthound Validation"` | 테스트 스위트 이름 |
| `include_stdout` | `bool` | `True` | 시스템 아웃 포함 |
| `include_properties` | `bool` | `True` | 속성 포함 |
| `include_passed` | `bool` | `False` | 통과된 테스트 포함 |

### NDJSONReporter

Newline Delimited JSON (로그 수집 시스템 통합용):

```python
from truthound.reporters.sdk import NDJSONReporter

reporter = NDJSONReporter(
    include_metadata=True,
    include_passed=False,
    compact=True
)
ndjson_output = reporter.render(result)
```

**NDJSONReporter설정 옵션:**

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `include_metadata` | `bool` | `True` | 메타데이터 줄 포함 |
| `include_passed` | `bool` | `False` | 전달된 항목 포함 |
| `compact` | `bool` | `True` | 컴팩트 JSON |

### TableReporter

텍스트 테이블 출력:

```python
from truthound.reporters.sdk import TableReporter

reporter = TableReporter(
    style="grid",  # ascii, markdown, grid, simple
    max_width=120,
    include_passed=False
)
table_output = reporter.render(result)
```

**TableReporterConfig의 선택권:**

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `style` | `str` | `"ascii"` | 표 스타일 |
| `max_width` | `int` | `120` | 최대 폭 |
| `include_passed` | `bool` | `False` | 전달된 항목 포함 |
| `show_index` | `bool` | `False` | 색인 보기 |

---

## 스키마 검사

출력 형식 유효성 검사를 위한 스키마 시스템입니다.

### 기본 사용법

```python
from truthound.reporters.sdk import validate_output, JSONSchema

# Define schema
schema = JSONSchema(
    required_fields=["status", "data_asset", "issues"],
    field_types={
        "status": str,
        "data_asset": str,
        "issues": list,
        "pass_rate": float,
    }
)

# Validate output
result = validate_output(json_output, schema)
if not result.is_valid:
    for error in result.errors:
        print(f"Error: {error.message}")
```

### 스키마 유형

#### JSONSchema

```python
from truthound.reporters.sdk import JSONSchema

schema = JSONSchema(
    required_fields=["status", "data_asset"],
    field_types={"status": str, "issues": list},
    allow_extra_fields=True,
    max_depth=10
)
```

**설정:**

| 옵션 | 유형 | 설명 |
|--------|------|-------------|
| `required_fields` | `list[str]` | 필수 필드 목록 |
| `field_types` | `dict[str, type]` | 필드 종류 |
| `allow_extra_fields` | `bool` | 추가 필드 허용 |
| `max_depth` | `int` | 최대 중첩 깊이 |

#### XMLSchema

```python
from truthound.reporters.sdk import XMLSchema

schema = XMLSchema(
    root_element="testsuites",
    required_elements=["testsuite", "testcase"],
    required_attributes={"testsuite": ["name", "tests"]},
    validate_dtd=False
)
```

**설정:**

| 옵션 | 유형 | 설명 |
|--------|------|-------------|
| `root_element` | `str` | 루트 요소 이름 |
| `required_elements` | `list[str]` | 필수 요소 목록 |
| `required_attributes` | `dict[str, list[str]]` | 요소당 필수 속성 |
| `validate_dtd` | `bool` | DTD 검사 |

#### CSVSchema

```python
from truthound.reporters.sdk import CSVSchema

schema = CSVSchema(
    required_columns=["validator", "column", "severity", "message"],
    column_types={"severity": str, "count": int},
    allow_extra_columns=True,
    min_rows=0
)
```

**설정:**

| 옵션 | 유형 | 설명 |
|--------|------|-------------|
| `required_columns` | `list[str]` | 필수 열 목록 |
| `column_types` | `dict[str, type]` | 열 형식 |
| `allow_extra_columns` | `bool` | 추가 열 허용 |
| `min_rows` | `int` | 최소 행 수 |

#### TextSchema

```python
from truthound.reporters.sdk import TextSchema

schema = TextSchema(
    required_patterns=[r"Status:", r"Pass Rate:"],
    forbidden_patterns=[r"ERROR", r"EXCEPTION"],
    max_length=100000,
    encoding="utf-8"
)
```

**설정:**

| 옵션 | 유형 | 설명 |
|--------|------|-------------|
| `required_patterns` | `list[str]` | 필요한 패턴 (regex) |
| `forbidden_patterns` | `list[str]` | 금지된 패턴 (regex) |
| `max_length` | `int` | 최대 문자 수 |
| `encoding` | `str` | 인코딩 |

### Schema 등록 및 관리

```python
from truthound.reporters.sdk import (
    register_schema,
    get_schema,
    unregister_schema,
    validate_reporter_output,
)

# Register schema
register_schema("my_format", schema)

# Get schema
my_schema = get_schema("my_format")

# Remove schema
unregister_schema("my_format")

# Auto-validate reporter output
is_valid = validate_reporter_output("json", json_output)
```

### Schema 추론 및 병합

```python
from truthound.reporters.sdk import infer_schema, merge_schemas

# Infer schema from sample data
inferred = infer_schema(sample_output, format="json")

# Merge multiple schemas
merged = merge_schemas([schema1, schema2], strategy="union")
```

---

## 테스트 유틸리티

리포터 테스트용 유틸리티입니다.

### 모의 데이터 생성

#### create_mock_result

```python
from truthound.reporters.sdk import create_mock_result

# Default mock result
result = create_mock_result()

# Custom settings
result = create_mock_result(
    data_asset="test_data.csv",
    status="failure",
    pass_rate=0.75,
    issue_count=5,
    severity_distribution={"critical": 2, "high": 2, "medium": 1}
)
```

**매개 변수:**

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `data_asset` | `str` | `"test_data.csv"` | 데이터 자산 이름 |
| `status` | `str` | `"failure"` | 검사 상태 |
| `pass_rate` | `float` | `0.8` | 패스 레이트 |
| `issue_count` | `int` | `3` | 이슈 카운트 |
| `severity_distribution` | `dict` | `None` | 심각도별 문제 |

#### MockResultBuilder

플루언트 빌더 패턴:

```python
from truthound.reporters.sdk import MockResultBuilder

result = (
    MockResultBuilder()
    .with_data_asset("orders.parquet")
    .with_status("failure")
    .with_pass_rate(0.65)
    .add_issue(
        validator="NullValidator",
        column="email",
        severity="critical",
        message="Found 10 null values"
    )
    .add_issue(
        validator="RangeValidator",
        column="age",
        severity="high",
        message="5 values out of range"
    )
    .with_run_time("2024-01-15T10:30:45")
    .build()
)
```

**빌더 메서드:**

| 방법 | 설명 |
|--------|-------------|
| `with_data_asset(name)` | 데이터 자산 이름 설정 |
| `with_status(status)` | 검증 상태 설정 |
| `with_pass_rate(rate)` | 패스율 설정 |
| `with_run_time(time)` | 실행 시간 설정 |
| `add_issue(...)` | 문제 추가 |
| `add_issues(issues)` | 여러 문제 추가 |
| `build()` | 만들기 MockValidationResult |

#### create_mock_results

여러 결과 생성:

```python
from truthound.reporters.sdk import create_mock_results

# Generate 5 random results
results = create_mock_results(count=5)

# Various status distributions
results = create_mock_results(
    count=10,
    status_distribution={"success": 0.7, "failure": 0.3}
)
```

### 어설션 함수

#### 일반 검증

```python
from truthound.reporters.sdk import assert_valid_output

# Auto-detect and validate output format
assert_valid_output(output, format="json")
assert_valid_output(output, format="xml")
assert_valid_output(output, format="csv")
```

#### JSON 유효성 검사

```python
from truthound.reporters.sdk import assert_json_valid

# Basic JSON validation
assert_json_valid(json_output)

# Validate with schema
assert_json_valid(json_output, schema=my_schema)

# Validate required fields
assert_json_valid(json_output, required_fields=["status", "issues"])
```

#### XML 검사

```python
from truthound.reporters.sdk import assert_xml_valid

# Basic XML validation
assert_xml_valid(xml_output)

# Validate root element
assert_xml_valid(xml_output, root_element="testsuites")

# Validate with XSD schema
assert_xml_valid(xml_output, xsd_path="schema.xsd")
```

#### CSV 검증

```python
from truthound.reporters.sdk import assert_csv_valid

# Basic CSV validation
assert_csv_valid(csv_output)

# Validate columns
assert_csv_valid(
    csv_output,
    required_columns=["validator", "column", "severity"],
    min_rows=1
)
```

#### 패턴 매칭

```python
from truthound.reporters.sdk import assert_contains_patterns

assert_contains_patterns(
    output,
    patterns=[
        r"Status: (success|failure)",
        r"Pass Rate: \d+\.\d+%",
        r"Total Issues: \d+"
    ]
)
```

### ReporterTestCase

테스트 케이스를 위한 기본 클래스:

```python
from truthound.reporters.sdk import ReporterTestCase
from truthound.reporters import get_reporter

class TestMyReporter(ReporterTestCase):
    reporter_name = "my_format"

    def test_basic_render(self):
        """Basic rendering test."""
        reporter = get_reporter(self.reporter_name)
        result = self.create_sample_result()

        output = reporter.render(result)

        self.assert_output_valid(output)
        self.assertIn("Status:", output)

    def test_empty_issues(self):
        """Test with no issues."""
        result = self.create_result_with_no_issues()
        output = self.render(result)

        self.assert_output_valid(output)

    def test_edge_cases(self):
        """Edge case tests."""
        for edge_case in self.get_edge_cases():
            with self.subTest(edge_case=edge_case.name):
                output = self.render(edge_case.data)
                self.assert_output_valid(output)
```

**제공되는 방법:**

| 방법 | 설명 |
|--------|-------------|
| `create_sample_result()` | 표준 샘플 결과 생성 |
| `create_result_with_no_issues()` | 문제 없이 결과 만들기 |
| `create_result_with_many_issues(n)` | n 문제로 결과 만들기 |
| `get_edge_cases()` | 반환 에지 케이스 목록 |
| `render(result)` | 리포터와 함께 렌더링 |
| `assert_output_valid(output)` | 출력 검사 |

### 테스트 데이터 생성

```python
from truthound.reporters.sdk import (
    create_sample_data,
    create_edge_case_data,
    create_stress_test_data,
)

# Standard sample data
sample = create_sample_data()

# Edge case data
edge_cases = create_edge_case_data()
# Returns: empty_result, single_issue, max_severity, unicode_content, ...

# Stress test data
stress = create_stress_test_data(
    issue_count=10000,
    validator_count=100
)
```

### 출력 캡처 및 벤치마킹

#### capture_output

```python
from truthound.reporters.sdk import capture_output

# Capture stdout/stderr
with capture_output() as captured:
    reporter.print(result)

print(f"Stdout: {captured.stdout}")
print(f"Stderr: {captured.stderr}")
```

#### benchmark_reporter

```python
from truthound.reporters.sdk import benchmark_reporter, BenchmarkResult

# Benchmark reporter performance
result: BenchmarkResult = benchmark_reporter(
    reporter=get_reporter("json"),
    data=create_stress_test_data(issue_count=1000),
    iterations=100
)

print(f"Mean time: {result.mean_time:.4f}s")
print(f"Std dev: {result.std_dev:.4f}s")
print(f"Min time: {result.min_time:.4f}s")
print(f"Max time: {result.max_time:.4f}s")
print(f"Throughput: {result.throughput:.2f} ops/sec")
```

**BenchmarkResult의 분야:**

| 필드 | 유형 | 설명 |
|-------|------|-------------|
| `mean_time` | `float` | 평균 실행 시간(초) |
| `std_dev` | `float` | 표준 편차 |
| `min_time` | `float` | 최소 실행 시간 |
| `max_time` | `float` | 최대 실행 시간 |
| `throughput` | `float` | 초당 처리량 |
| `iterations` | `int` | 반복 횟수 |

---

## 사용자 지정 리포터 등록

### 데코레이터에 등록

```python
from truthound.reporters import register_reporter
from truthound.reporters.base import ValidationReporter, ReporterConfig

@register_reporter("my_custom")
class MyCustomReporter(ValidationReporter[ReporterConfig]):
    name = "my_custom"
    file_extension = ".custom"

    def render(self, run_result):
        presentation = self.present(run_result)
        return f"Custom: {presentation.status}"
```

### 수동 등록

```python
from truthound.reporters.factory import register_reporter

register_reporter("my_custom", MyCustomReporter)

# Usage
reporter = get_reporter("my_custom")
```

---

## API 레퍼런스

### SDK 내보내기

```python
from truthound.reporters.sdk import (
    # Mixins
    FormattingMixin,
    AggregationMixin,
    FilteringMixin,
    SerializationMixin,
    TemplatingMixin,
    StreamingMixin,

    # Builder
    ReporterBuilder,
    create_reporter,
    create_validation_reporter,

    # Templates
    CSVReporter,
    YAMLReporter,
    JUnitXMLReporter,
    NDJSONReporter,
    TableReporter,

    # Schema
    ReportSchema,
    JSONSchema,
    XMLSchema,
    CSVSchema,
    TextSchema,
    ValidationResult,
    ValidationError,
    SchemaError,
    validate_output,
    register_schema,
    get_schema,
    unregister_schema,
    validate_reporter_output,
    infer_schema,
    merge_schemas,

    # Testing
    ReporterTestCase,
    create_mock_result,
    create_mock_results,
    create_mock_validator_result,
    MockResultBuilder,
    MockValidationResult,
    MockValidatorResult,
    assert_valid_output,
    assert_json_valid,
    assert_xml_valid,
    assert_csv_valid,
    assert_contains_patterns,
    create_sample_data,
    create_edge_case_data,
    create_stress_test_data,
    capture_output,
    benchmark_reporter,
    BenchmarkResult,
)
```
