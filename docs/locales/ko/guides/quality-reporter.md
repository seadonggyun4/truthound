# 품질 리포터 가이드

Quality Reporter 시스템은 Truthound의 규칙 품질 점수보고 하위 시스템입니다. 주요 리포터 표면과 관련이 있지만 `ValidationRunResult`에 사용 된 검증 실행 리포터와 동일하지는 않습니다.

프로파일러 생성 품질 점수, 품질 필터 및 규칙 비교 워크플로를 사용할 때는 이 가이드를 사용하십시오.

`truthound.reporters.quality`은 기본 `truthound.reporters` `get_reporter(...)` 레지스트리에 포함되지 않습니다.

## 개요

Quality Reporter 모듈은 여러 구성 요소로 구성됩니다.

| 구성 요소 | 설명 |
|-----------|-------------|
| **리포터** | 다양한 형식의 보고서 생성 (Console, JSON, HTML, Markdown, JUnit) |
| **필터** | 기준에 따라 점수를 선택하는 구성 가능한 필터 시스템 |
| **엔진** | 캐싱 및 병렬 처리가 가능한 파이프라인 기반 보고서 생성 |
| **CLI 명령** | 보고, 필터링 및 비교를 위한 명령줄 도구 |

## 계약 경계

이 서브시스템은 다음을 사용합니다:

- 입력: 질 점수/reportable 목표
- 팩토리: `get_quality_reporter(...)`
- 파이프라인: `QualityReportEngine`와 `QualityReportPipeline`

이 서브시스템은 다음을 사용하지 않습니다:

- `ValidationRunResult` 기본 입력
- `truthound.reporters.get_reporter(...)`에서 내장 된 유효성 검사 리포터 레지스트리

## 빠른 시작

### Python API

```python
from truthound.profiler.quality import RuleQualityScorer, ValidationRule, RuleType
from truthound.reporters.quality import (
    get_quality_reporter,
    QualityFilter,
    QualityReportEngine,
)

# Score some rules
scorer = RuleQualityScorer()
scores = scorer.score_all(rules, data)

# Generate a console report
reporter = get_quality_reporter("console")
print(reporter.render(scores))

# Generate an HTML report with charts
reporter = get_quality_reporter("html", include_charts=True)
reporter.write(scores, "quality_report.html")

# Filter and report
good_scores = QualityFilter.by_level(min_level="good").apply(scores)
reporter.render(good_scores)
```

### CLI

```bash
# Generate console report
th quality report scores.json

# Generate HTML report
th quality report scores.json -f html -o report.html

# Filter scores
th quality filter scores.json --min-level good -o filtered.json

# Compare rules by quality
th quality compare scores.json --sort-by f1

# View summary statistics
th quality summary scores.json
```

## 리포터

### 사용 가능한 형식

| 형식 | 확장 기능 | 설명 |
|--------|-----------|-------------|
| `console` | `.txt` | 색상과 테이블이 있는 풍부한 터미널 출력 |
| `json` | `.json` | API 및 처리를 위한 구조화된 JSON |
| `html` | `.html` | 선택적 대화식 차트가 포함된 스타일링된 HTML |
| `markdown` | `.md` | 문서 및 GitHub에 대한 마크 다운 |
| `junit` | `.xml` | CI/CD 통합을 위한 JUnit XML |

### 콘솔 리포터

Rich library 마크업을 사용하여 다채로운 단말 출력을 생성합니다.

```python
from truthound.reporters.quality import ConsoleQualityReporter

reporter = ConsoleQualityReporter(
    color=True,       # Enable colors
    width=120,        # Terminal width
)
print(reporter.render(scores))
```

출력 예:
```
Quality Score Report

┌────────────────┬───────────┬─────────┬───────────┬────────┬──────────┬──────┐
│ Rule Name      │ Level     │ F1      │ Precision │ Recall │ Confid.  │ Use? │
├────────────────┼───────────┼─────────┼───────────┼────────┼──────────┼──────┤
│ email_format   │ excellent │ 95.50%  │ 96.00%    │ 95.00% │ 90.00%   │ ✓    │
│ age_range      │ good      │ 87.00%  │ 88.00%    │ 86.00% │ 85.00%   │ ✓    │
│ phone_pattern  │ poor      │ 53.40%  │ 55.00%    │ 52.00% │ 50.00%   │ ✗    │
└────────────────┴───────────┴─────────┴───────────┴────────┴──────────┴──────┘
```

### JSON 리포터

구조화 된 JSON 출력을 생성합니다.

```python
from truthound.reporters.quality import JsonQualityReporter

reporter = JsonQualityReporter(
    indent=2,        # JSON indentation
    sort_keys=True,  # Sort object keys
)
json_output = reporter.render(scores)
```

출력 구조:
```json
{
  "scores": [
    {
      "rule_name": "email_format",
      "rule_type": "pattern",
      "column": "email",
      "metrics": {
        "f1_score": 0.955,
        "precision": 0.96,
        "recall": 0.95,
        "accuracy": 0.97,
        "confidence": 0.9,
        "quality_level": "excellent"
      },
      "recommendation": "Excellent quality. Safe to use.",
      "should_use": true
    }
  ],
  "count": 3,
  "statistics": {...},
  "generated_at": "2026-01-28T10:30:00"
}
```

### HTML 리포터

선택적인 대화식 차트 (ApexCharts)와 스타일 HTML을 생산합니다.

```python
from truthound.reporters.quality import HtmlQualityReporter
from truthound.reporters.quality.config import QualityReporterConfig, ChartType

config = QualityReporterConfig(
    title="My Quality Report",
    include_charts=True,
    chart_types=[ChartType.BAR, ChartType.GAUGE, ChartType.RADAR],
    theme="light",  # light, dark, minimal
)

reporter = HtmlQualityReporter(config=config)
reporter.write(scores, "report.html")
```

### 마크다운 리포터

문서화에 적합한 Markdown을 생성합니다.

```python
from truthound.reporters.quality import MarkdownQualityReporter

reporter = MarkdownQualityReporter(
    title="Quality Report",
    description="Automated rule quality assessment",
)
md_output = reporter.render(scores)
```

### JUnit 리포터

CI/CD 통합을 위한 JUnit XML을 생성합니다. 임계값 아래의 점수는 실패로 보고됩니다.

```python
from truthound.reporters.quality.reporters import JUnitQualityReporter

reporter = JUnitQualityReporter(min_f1=0.7)
xml_output = reporter.render(scores)
```

## 필터

필터 시스템은 다양한 기준에 따라 품질 점수를 선택할 수있는 구성 가능한 방법을 제공합니다.

### 기본 필터

```python
from truthound.reporters.quality.filters import QualityFilter

# Filter by quality level
excellent_only = QualityFilter.by_level("excellent")
good_or_better = QualityFilter.by_level(min_level="good")

# Filter by metric values
high_f1 = QualityFilter.by_metric("f1_score", ">=", 0.9)
low_precision = QualityFilter.by_metric("precision", "<", 0.7)

# Filter by confidence
high_confidence = QualityFilter.by_confidence(min_value=0.8)

# Filter by column
specific_columns = QualityFilter.by_column(include=["email", "phone"])
exclude_columns = QualityFilter.by_column(exclude=["internal_id"])

# Filter by rule type
pattern_rules = QualityFilter.by_rule_type(include=["pattern"])

# Filter by recommendation
recommended = QualityFilter.by_recommendation(should_use=True)
```

### 필터 결합

필터는 AND, OR 및 NOT 연산자를 사용하여 결합할 수 있습니다.

```python
# Using methods
combined = (
    QualityFilter.by_level(min_level="good")
    .and_(QualityFilter.by_confidence(min_value=0.8))
)

# Using operators
combined = (
    QualityFilter.by_level("excellent")
    | QualityFilter.by_level("good")
) & QualityFilter.by_recommendation(should_use=True)

# Negation
not_poor = QualityFilter.by_level("poor").not_()
# or
not_poor = ~QualityFilter.by_level("poor")

# Complex combinations
filter_obj = QualityFilter.all_of(
    QualityFilter.by_level(min_level="acceptable"),
    QualityFilter.by_confidence(min_value=0.6),
    QualityFilter.by_recommendation(should_use=True),
)
```

### 사용자 정의 필터

조건 함수를 사용하여 사용자 지정 필터를 만듭니다.

```python
# Custom predicate filter
long_names = QualityFilter.custom(
    predicate=lambda s: len(s.rule_name) > 10,
    name="long_names",
    description="Rules with names longer than 10 characters",
)

# Apply filter
result = long_names.apply(scores)
```

### 설정에서 필터

설정 객체로부터 필터를 만듭니다 (YAML/JSON 설정에 유용합니다).

```python
from truthound.reporters.quality.config import QualityFilterConfig

config = QualityFilterConfig(
    min_level="acceptable",
    min_f1=0.7,
    min_confidence=0.5,
    should_use_only=True,
    include_columns=["email", "phone"],
)

filter_obj = QualityFilter.from_config(config)
filtered_scores = filter_obj.apply(scores)
```

## 보고서 엔진

보고서 엔진은 보고서를 생성하기 위한 파이프라인 기반 접근 방식을 제공합니다.

### 기본 사용법

```python
from truthound.reporters.quality.engine import (
    QualityReportEngine,
    generate_quality_report,
)

# Using the engine
engine = QualityReportEngine()
result = engine.generate(
    scores,
    format="html",
    output_path="report.html",
    filter=QualityFilter.by_level(min_level="good"),
    sort_order=ReportSortOrder.F1_DESC,
    max_scores=20,
)

print(f"Generated in {result.generation_time_ms}ms")
print(f"Scores included: {result.scores_count}")

# Convenience function
result = generate_quality_report(scores, format="json")
```

### 파이프라인 API

더 많은 제어를 위해 파이프라인 API를 직접 사용하십시오.

```python
from truthound.reporters.quality.engine import QualityReportPipeline
from truthound.reporters.quality.config import ReportSortOrder

pipeline = (
    QualityReportPipeline()
    .filter(QualityFilter.by_level(min_level="acceptable"))
    .sort(ReportSortOrder.F1_DESC)
    .limit(10)
    .statistics()
    .render("html")
    .write("report.html")
)

context = pipeline.execute(scores)

print(f"Filtered count: {context.filtered_count}")
print(f"Statistics: {context.statistics.to_dict()}")
```

### 편의 함수

```python
from truthound.reporters.quality.engine import (
    filter_quality_scores,
    compare_quality_scores,
)

# Filter scores
filtered = filter_quality_scores(
    scores,
    min_level="acceptable",
    min_f1=0.7,
    should_use_only=True,
)

# Compare and rank scores
ranked = compare_quality_scores(
    scores,
    sort_by="f1_score",
    descending=True,
)
```

## CLI 명령

### 품질 보고서

다양한 형식으로 품질 보고서를 생성합니다.

```bash
# Basic console report
th quality report scores.json

# HTML report with charts
th quality report scores.json -f html -o report.html --charts

# JSON report filtered by level
th quality report scores.json -f json --min-level good

# Markdown with custom title
th quality report scores.json -f markdown -o QUALITY.md --title "Rule Quality Assessment"

# Filter and limit
th quality report scores.json -f html -o report.html --min-f1 0.8 --max 20

# Only recommended rules
th quality report scores.json --should-use-only
```

### 품질 필터

기준에 따라 품질 점수를 필터링합니다.

```bash
# Filter by minimum level
th quality filter scores.json --min-level good

# Filter by F1 score range
th quality filter scores.json --min-f1 0.7 --max-f1 0.95

# Filter by specific columns
th quality filter scores.json --columns email,phone,name

# Filter by rule types
th quality filter scores.json --rule-types pattern,range

# Invert filter (show non-matching)
th quality filter scores.json --min-level good --invert

# Save filtered results
th quality filter scores.json --min-level acceptable -o filtered.json
```

### 품질 비교

품질 지표에 따라 규칙을 비교하고 순위를 매깁니다.

```bash
# Rank by F1 score (default)
th quality compare scores.json

# Rank by precision
th quality compare scores.json --sort-by precision

# Top 10 rules
th quality compare scores.json --max 10

# Ascending order
th quality compare scores.json --asc

# Group by column
th quality compare scores.json --group-by column

# Group by quality level
th quality compare scores.json --group-by level

# Save comparison
th quality compare scores.json -o comparison.json
```

### 품질 요약

요약 통계를 표시합니다.

```bash
th quality summary scores.json
```

출력:
```
Quality Score Summary

Total Rules: 25

Quality Level Distribution:
┌──────────────┬───────┬────────────┐
│ Level        │ Count │ Percentage │
├──────────────┼───────┼────────────┤
│ Excellent    │ 8     │ 32.0%      │
│ Good         │ 10    │ 40.0%      │
│ Acceptable   │ 4     │ 16.0%      │
│ Poor         │ 2     │ 8.0%       │
│ Unacceptable │ 1     │ 4.0%       │
└──────────────┴───────┴────────────┘

Recommendations:
  Should Use: 22
  Should Not Use: 3

Metric Averages:
┌────────────┬─────────┬─────────┬─────────┐
│ Metric     │ Average │ Min     │ Max     │
├────────────┼─────────┼─────────┼─────────┤
│ F1 Score   │ 83.25%  │ 45.00%  │ 98.50%  │
│ Precision  │ 85.10%  │ 48.00%  │ 99.00%  │
│ Recall     │ 81.40%  │ 42.00%  │ 98.00%  │
│ Confidence │ 78.00%  │ 35.00%  │ 95.00%  │
└────────────┴─────────┴─────────┴─────────┘
```

## 설정

### QualityReporterConfig

리포터의 기본 설정 클래스입니다.

```python
from truthound.reporters.quality.config import (
    QualityReporterConfig,
    QualityDisplayMode,
    ReportSortOrder,
    ChartType,
)

config = QualityReporterConfig(
    # Output settings
    output_path="report.html",
    title="Quality Score Report",
    description="Automated assessment of validation rules",

    # Content settings
    include_metrics=True,
    include_confusion_matrix=True,
    include_confidence_intervals=True,
    include_trend_analysis=False,
    include_recommendations=True,
    include_statistics=True,
    include_summary=True,
    include_charts=True,

    # Formatting
    metric_precision=4,           # Decimal places
    percentage_format=True,       # Display as percentages
    timestamp_format="%Y-%m-%d %H:%M:%S",

    # Display
    display_mode=QualityDisplayMode.NORMAL,  # COMPACT, NORMAL, DETAILED, FULL
    sort_order=ReportSortOrder.F1_DESC,
    max_scores=None,              # None for all

    # HTML-specific
    theme="light",                # light, dark, minimal
    chart_library="apexcharts",   # apexcharts, chartjs
    chart_types=[ChartType.BAR, ChartType.GAUGE],
    custom_css=None,
)
```

### 프리셋 설정

```python
# Compact (minimal details)
config = QualityReporterConfig.compact()

# Detailed (all metrics)
config = QualityReporterConfig.detailed()

# Full (everything enabled)
config = QualityReporterConfig.full()
```

## 사용자 지정 리포터

기본 클래스를 확장하여 사용자 지정 리포터를 만듭니다.

```python
from truthound.reporters.quality.base import BaseQualityReporter
from truthound.reporters.quality.config import QualityReporterConfig
from truthound.reporters.quality.factory import register_quality_reporter

@register_quality_reporter("csv")
class CsvQualityReporter(BaseQualityReporter[QualityReporterConfig]):
    name = "csv"
    file_extension = ".csv"
    content_type = "text/csv"

    def render(self, data):
        scores = self.normalize_input(data)
        scores = self.sort_scores(scores)

        lines = ["rule_name,level,f1,precision,recall,should_use"]
        for score in scores:
            m = score.metrics
            lines.append(
                f"{score.rule_name},{m.quality_level.value},"
                f"{m.f1_score},{m.precision},{m.recall},{score.should_use}"
            )
        return "\n".join(lines)

# Use it
reporter = get_quality_reporter("csv")
csv_output = reporter.render(scores)
```

## 통합 예제

### CI/CD 파이프라인

```yaml
# GitHub Actions
steps:
  - name: Run quality checks
    run: |
      th quality report scores.json -f junit -o quality.xml
      th quality report scores.json -f html -o quality.html

  - name: Upload quality report
    uses: actions/upload-artifact@v3
    with:
      name: quality-report
      path: quality.html

  - name: Publish test results
    uses: EnricoMi/publish-unit-test-result-action@v2
    with:
      files: quality.xml
```

### 자동 경고

```python
from truthound.reporters.quality import QualityFilter, generate_quality_report

# Score rules
scores = scorer.score_all(rules, data)

# Check for degraded rules
degraded = QualityFilter.all_of(
    QualityFilter.by_level(max_level="poor"),
    QualityFilter.by_recommendation(should_use=False),
).apply(scores)

if degraded:
    # Generate alert report
    result = generate_quality_report(degraded, format="markdown")
    send_slack_alert(f"Quality Alert: {len(degraded)} rules degraded\n{result.content}")
```

### 대시보드 통합

```python
from truthound.reporters.quality.base import QualityStatistics

# Calculate statistics for dashboard
stats = QualityStatistics.from_scores(scores)

# Send to monitoring system
metrics = {
    "quality.total_rules": stats.total_count,
    "quality.excellent_count": stats.excellent_count,
    "quality.should_use_count": stats.should_use_count,
    "quality.avg_f1": stats.avg_f1,
    "quality.min_f1": stats.min_f1,
}
prometheus_client.push_metrics(metrics)
```

## 권장 사항

1. 당신의 사용 케이스를 위한 **적절한 형식을 사용하십시오.**:
   - 빠른 검사를 위한 콘솔
   - API/프로그래밍용 JSON
   - 이해관계자 보고서를 위한 HTML
   - 문서 표시
   - CI/CD를 위한 JUnit

2. **필터 일찍** 보고서 크기를 줄이고 관련 점수에 집중합니다.

3. **품질 기준 설정** 도메인에 적합한:
   ```python
   from truthound.reporters.quality.config import QualityThresholds

   thresholds = QualityThresholds(
       excellent=0.95,
       good=0.85,
       acceptable=0.70,
       poor=0.50,
   )
   ```

4. **모니터링 동향** 시간 동안 보고서를 저장하고 비교합니다.

5. **CI/CD와 통합** 품질 회귀를 일찍 잡아.

## API 레퍼런스

### 모듈

- `truthound.reporters.quality.protocols` - 프로토콜 정의
- `truthound.reporters.quality.config` - 구성 클래스
- `truthound.reporters.quality.base` - 기본 클래스 및 통계
- `truthound.reporters.quality.filters` - 필터 시스템
- `truthound.reporters.quality.formatters` - 출력 포맷터
- `truthound.reporters.quality.reporters` - 리포터 구현체
- `truthound.reporters.quality.factory` - 팩토리 함수
- `truthound.reporters.quality.engine` - 엔진 및 파이프 라인 보고서

### 키 클래스

| 클래스 | 설명 |
|-------|-------------|
| `BaseQualityReporter` | 모든 리포터의 추상 기본 클래스 |
| `QualityReporterConfig` | 주 구성 클래스 |
| `QualityFilter` | 필터를 생성하는 팩토리 |
| `QualityReportEngine` | 고급 보고서 생성 |
| `QualityReportPipeline` | 보고서를 위한 구성 가능한 파이프라인 |
| `QualityStatistics` | 집계 통계 계산기 |

### 키 기능

| 함수 | 설명 |
|----------|-------------|
| `get_quality_reporter(format, **kwargs)` | 형식 이름으로 리포터 만들기 |
| `generate_quality_report(scores, format, ...)` | 보고서 직접 생성 |
| `filter_quality_scores(scores, ...)` | 기준에 따라 점수 필터링 |
| `compare_quality_scores(scores, ...)` | 점수 정렬 및 비교 |
