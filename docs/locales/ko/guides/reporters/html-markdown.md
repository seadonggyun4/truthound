# HTML 및 마크다운 리포터

HTML 및 Markdown 형식으로 유효성 검사 보고서를 생성하는 리포터.

Profile과 Validation은 전달된 Core 결과에 별도 공개 통계 필터를 적용하지 않습니다.
호스팅 애플리케이션은 renderer 외부에서 접근 권한을 제어하며 공개 여부에 따라
리포트 내용을 변경하지 않습니다. 해당 renderer가 지원하는 Core 리포트 테마를 제공합니다.
3.1.14부터 SVG Profile renderer는 표·차트 글자에 선택한 테마의 전경색을 적용하며,
상위 값 빈도를 백분율이 아닌 실제 건수로 표시합니다.
Profile 컬럼명·차트 label·패턴·권고·알림은 텍스트로 escape하고, 대화형 차트 JSON이
주변 script 태그를 닫지 못하게 합니다. 입력과 표시할 원문은 보존하며 데이터를 제거하지 않습니다.

3.1.14 renderer는 표의 실제 검사명과 실행 재시도 수를 보존합니다.
검사명은 HTML로 실행하지 않고 텍스트로 escape합니다.
3.1.14 결과 모델은 issue 상세가 없거나 가려져 있어도 명시적으로 실패한 check를
실패로 보존하며 issue를 만들어내지 않습니다. 설치된 패키지가 3.1.14 이상인지
확인해야 합니다. Profile과 Validation은 다른 결과 타입을 입력받으므로
같은 테마가 같은 섹션·정보량을 뜻하지 않습니다. 실제 빈 결과는 기존 의미를 유지합니다.

Profile의 표·차트·카드는 `inferred_type`, `physical_type`, 구형 `dtype` 중
비어 있지 않은 첫 문자열을 자료형으로 표시하며, 모두 없으면 `unknown`을 사용합니다.
명시적으로 전달한 `unknown`은 그대로 유지합니다. 이는 표기 호환성 규칙으로,
자료형을 추론하거나 입력·품질 계산을 바꾸지 않으며 label은 계속 텍스트로 escape합니다.

PDF의 긴 섹션과 표는 다음 페이지로 이어질 수 있습니다. 장·섹션 제목은 이어지는
내용과 함께 배치하고, 한 페이지에 들어가는 컬럼 카드는 분리하지 않습니다.
긴 컬럼명은 표 셀 안에서 줄바꿈합니다. 인쇄 전용 배치 규칙이며 화면 테마,
원래 값과 리포트 계산은 유지합니다.

상수·단일 행 입력에서 정의되지 않은 왜도·첨도는 JSON `null`로 직렬화하며,
측정값 0으로 대체하지 않습니다. 유한한 왜도·첨도, 다른 통계와 원본 값은
그대로 유지합니다. 모든 비유한 값을 정제하는 기능은 아닙니다.

## HTML 리포터

### 기본 사용법

```python
from truthound.reporters import get_reporter

reporter = get_reporter("html")
html_output = reporter.render(run_result)
```

### 설정 옵션

`HTMLReporterConfig`은 다음 옵션을 제공합니다.

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `template` | `str \| None` | `None` | 사용자 정의 Jinja2 템플릿 |
| `template_path` | `str \| None` | `None` | 템플릿 파일 경로 |
| `inline_css` | `bool` | `True` | HTML 인라인 CSS |
| `include_js` | `bool` | `True` | 포함하십시오 JavaScript |
| `theme` | `str` | `"light"` | 테마 ("빛", "어두운") |
| `include_charts` | `bool` | `True` | 차트 포함 |
| `responsive` | `bool` | `True` | 반응형 디자인 |

### 사용 예시

#### 기본 HTML 보고서

```python
from truthound.reporters import get_reporter

reporter = get_reporter("html")
html_output = reporter.render(result)

# Save to file
reporter.write(result, "validation_report.html")
```

#### 어두운 테마

```python
reporter = get_reporter("html", theme="dark")
html_output = reporter.render(result)
```

#### 사용자 정의 템플릿

```python
custom_template = """
<!DOCTYPE html>
<html>
<head><title>{{ title }}</title></head>
<body>
  <h1>{{ result.data_asset }} Validation</h1>
  <p>Status: {{ result.status }}</p>
  <ul>
  {% for issue in result.issues %}
    <li>{{ issue.validator_name }}: {{ issue.message }}</li>
  {% endfor %}
  </ul>
</body>
</html>
"""

reporter = get_reporter("html", template=custom_template)
html_output = reporter.render(result)
```

#### 템플릿 파일 사용

```python
reporter = get_reporter("html", template_path="templates/my_report.html")
html_output = reporter.render(result)
```

### 기본 템플릿 기능

기본 HTML 템플릿은 다음과 같습니다.

1. **요약 섹션**: 전체 통계 및 상태
2. **심각도 분석**: 도넛 차트 (ApexCharts)
3. **문제 표**: 정렬/필터 가능 테이블
4. **상세 정보**: 각 검증자 결과에 대한 자세한 정보
5. **반응형 디자인**: 모바일 최적화

### 템플릿 컨텍스트 변수

사용자 정의 템플릿에서 사용할 수 있는 변수:

| 변수 | 유형 | 설명 |
|----------|------|-------------|
| `result` | `RunPresentation` | 공유된 리포터 발표 모델 |
| `title` | `str` | 제목 보고 |
| `timestamp` | `str` | 세대 시간 |
| `config` | `HTMLReporterConfig` | 리포터 설정 |
| `statistics` | `dict` | 통계 정보 |

### 의존성

HTML Reporter는 Jinja2 템플릿 엔진을 사용합니다.

```bash
pip install jinja2
```

---

## 마크다운 리포터

### 기본 사용법

```python
from truthound.reporters import get_reporter

reporter = get_reporter("markdown")
md_output = reporter.render(run_result)
```

### 설정 옵션

`MarkdownReporterConfig`은 다음 옵션을 제공합니다.

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `include_toc` | `bool` | `True` | 목차 포함 |
| `heading_level` | `int` | `1` | 제목 레벨 시작 (1-6) |
| `include_badges` | `bool` | `True` | shields.io 배지 포함 |
| `table_style` | `str` | `"github"` | 표 스타일 |
| `include_details` | `bool` | `True` | 상세 정보 섹션 포함 |
| `include_statistics` | `bool` | `True` | 통계 섹션 포함 |

### 사용 예시

#### 기본 마크다운

```python
from truthound.reporters import get_reporter

reporter = get_reporter("markdown")
md_output = reporter.render(result)
```

출력 예:
```markdown
# Validation Report

![Status](https://img.shields.io/badge/Status-FAILED-red)
![Pass Rate](https://img.shields.io/badge/Pass%20Rate-80%25-yellow)

## Summary

| Metric | Value |
|--------|-------|
| Data Asset | customer_data.csv |
| Run ID | abc123-def456 |
| Status | FAILED |
| Total Validators | 10 |
| Passed | 8 |
| Failed | 2 |
| Pass Rate | 80.0% |

## Issues by Severity

| Severity | Count |
|----------|-------|
| Critical | 1 |
| High | 1 |
| Medium | 0 |
| Low | 0 |

## Failed Validations

### NullValidator - email

- **Severity**: critical
- **Count**: 5
- **Message**: Found 5 null values

### RangeValidator - age

- **Severity**: high
- **Count**: 3
- **Message**: 3 values out of range
```

#### 배지 비활성화

```python
reporter = get_reporter("markdown", include_badges=False)
```

#### 목차 비활성화

```python
reporter = get_reporter("markdown", include_toc=False)
```

#### 제목 단계 조정

문서에 삽입할 때 제목 수준을 조정할 수 있습니다.

```python
# Start from h2
reporter = get_reporter("markdown", heading_level=2)
```

### shields.io 배지

`include_badges=True`이 되면 다음 배지가 생성됩니다.

- **상태 배지**: 패스 (녹색) / 실패 (빨간색)
- **패스 레이트 배지**: 색상은 비율에 따라
- **문제 배지**: 문제 수 표시

```markdown
![Status](https://img.shields.io/badge/Status-PASSED-green)
![Pass Rate](https://img.shields.io/badge/Pass%20Rate-100%25-brightgreen)
![Issues](https://img.shields.io/badge/Issues-0-brightgreen)
```

---

## 표 리포터 (SDK)

SDK에서 제공하는 ASCII/Unicode 테이블 리포터입니다.

### 기본 사용법

```python
from truthound.reporters.sdk import TableReporter

reporter = TableReporter()
table_output = reporter.render(run_result)
```

### 설정 옵션

`TableReporterConfig`은 다음 옵션을 제공합니다.

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `style` | `str` | `"ascii"` | 표 스타일 |
| `include_passed` | `bool` | `False` | 전달된 검증기 포함 |
| `max_column_width` | `int` | `50` | 최대 열 너비 |
| `columns` | `list[str]` | `["validator", "column", "severity", "message"]` | 표시할 열 |
| `sort_by` | `str \| None` | `"severity"` | 정렬 기준 |
| `sort_ascending` | `bool` | `False` | 정렬 |

### 표 스타일

#### ASCII (기본값)
```
+------------+--------+----------+---------------------------+
| validator  | column | severity | message                   |
+------------+--------+----------+---------------------------+
| NullValidator | email | critical | Found 5 null values    |
| RangeValidator | age | high     | 3 values out of range  |
+------------+--------+----------+---------------------------+
```

#### Markdown
```
| validator  | column | severity | message                   |
|------------|--------|----------|---------------------------|
| NullValidator | email | critical | Found 5 null values    |
| RangeValidator | age | high     | 3 values out of range  |
```

#### 그리드 (유니코드)
```
╔════════════╤════════╤══════════╤═══════════════════════════╗
║ validator  │ column │ severity │ message                   ║
╠════════════╪════════╪══════════╪═══════════════════════════╣
║ NullValidator │ email │ critical │ Found 5 null values   ║
║ RangeValidator │ age │ high     │ 3 values out of range ║
╚════════════╧════════╧══════════╧═══════════════════════════╝
```

#### 간단한
```
validator       column   severity   message
-----------     ------   --------   ---------------------------
NullValidator   email    critical   Found 5 null values
RangeValidator  age      high       3 values out of range
```

---

## 파일 출력

```python
# Save HTML file
html_reporter = get_reporter("html")
html_reporter.write(result, "report.html")

# Save Markdown file
md_reporter = get_reporter("markdown")
md_reporter.write(result, "VALIDATION_REPORT.md")
```

## API 레퍼런스

### HTMLReporter

```python
class HTMLReporter(ValidationReporter[HTMLReporterConfig]):
    """HTML format reporter (Jinja2-based)."""

    name = "html"
    file_extension = ".html"
    content_type = "text/html"

    def render(self, data: ValidationRunResult) -> str:
        """Render validation result as HTML."""
        ...
```

### MarkdownReporter

```python
class MarkdownReporter(ValidationReporter[MarkdownReporterConfig]):
    """Markdown format reporter."""

    name = "markdown"
    file_extension = ".md"
    content_type = "text/markdown"

    def render(self, data: ValidationRunResult) -> str:
        """Render validation result as Markdown."""
        ...
```

### TableReporter

```python
class TableReporter(ValidationReporter[TableReporterConfig]):
    """ASCII/Unicode table reporter."""

    name = "table"
    file_extension = ".txt"
    content_type = "text/plain"

    def render(self, data: ValidationRunResult) -> str:
        """Render validation result as table."""
        ...
```
