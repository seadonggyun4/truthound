# 섹션

Truthound Data Docs 보고서는 9개의 섹션 유형으로 구성됩니다.

## 섹션 종류

```python
from truthound.datadocs import SectionType

class SectionType(str, Enum):
    OVERVIEW = "overview"
    COLUMNS = "columns"
    QUALITY = "quality"
    PATTERNS = "patterns"
    DISTRIBUTION = "distribution"
    CORRELATIONS = "correlations"
    RECOMMENDATIONS = "recommendations"
    ALERTS = "alerts"
    CUSTOM = "custom"
```

## 섹션 구성

### 기본 섹션 순서

```python
from truthound.datadocs import ReportConfig, SectionType

config = ReportConfig(
    sections=[
        SectionType.OVERVIEW,
        SectionType.QUALITY,
        SectionType.COLUMNS,
        SectionType.PATTERNS,
        SectionType.DISTRIBUTION,
        SectionType.CORRELATIONS,
        SectionType.RECOMMENDATIONS,
        SectionType.ALERTS,
    ],
)
```

### 특정 섹션만 포함

```python
# Simple report with summary information only
config = ReportConfig(
    sections=[
        SectionType.OVERVIEW,
        SectionType.QUALITY,
        SectionType.ALERTS,
    ],
)
```

## 섹션 세부 정보

### 1. 개요

카드 형식으로 키 데이터 집합 메트릭을 표시합니다.

**표시된 항목:**
- **행 수**: 총 행 수
- **열 수**: 총 열 수
- **메모리**: 예상 메모리 사용량
- **중복**: 중복된 행 수 (있는 경우)
- **누락**: 총 null 셀 (있는 경우)
- **품질 점수**: 전체 품질 점수 (0-100)

**차트:**
- 데이터 유형 분포 (도넛 차트)

### 2. 질 (자료 질)

품질 차원에 따라 점수를 표시합니다.

**측정법:**
- **전체**: 전체 품질 점수
- **완전성**: 데이터 완성도( null 비율에 기초)
- **고유성**: 유일성 (독특한 비율에 기초)

**차트:**
- 열별로 값 분포 누락 (수평 막대)

**경고:**
- 높은 누락 값 열 경고
- 상수 열 알림
- 행 경고 복제

### 3. 열 (열 세부 정보)

각 열에 대한 자세한 정보를 제공합니다.

**테이블:**
| 열 | 유형 | 결측값 비율(%) | 고유 % | 구별 |
|--------|------|--------|----------|----------|
| name | string | 0.0% | 95.2% | 952 |
| age | integer | 2.5% | 8.3% | 83 |

**메타데이터:**
- 각 열에 대한 자세한 프로필 데이터

### 4. 패턴 (탐지 패턴)

자동으로 감지된 데이터 패턴을 나열합니다.

**표시된 항목:**
- **열**: 패턴이 검출된 열
- **패턴**: 패턴 유형(이메일, 전화, UUID 등)
- **레직스**: 정규 표현식과 일치
- **일치 비율**: 일치 비율
- **일치한 표본**: 샘플 값

> 이 섹션은 패턴이 감지되지 않으면 숨겨집니다.

### 5. 분배 (가치 분배)

값 분포 분석 결과를 표시합니다.

**차트:**
- 수평 바(Horizontal Bar)

### 6. 상관 관계

열 간의 상관 관계를 표시합니다.

**디스플레이 형식:**
```
column_a ↔ column_b: 0.85 (strong positive correlation)
column_c ↔ column_d: -0.72 (strong negative correlation)
```

> 상관 데이터가 없는 경우 이 섹션이 숨겨집니다.

### 7. 추천

자동 생성 개선 제안 목록.

**예:**
- NotNullValidator 추가 열 '이메일'
- EmailFormatValidator 추가 열 '이메일'
- 중복된 행 감지 구현 고려
- 누락된 값이 높은 열에 대한 데이터 수집 검토

> 이 섹션은 추천이 없는 경우 숨김입니다.

### 8. 경고

데이터 품질 문제 경고를 표시합니다.

**심각도 수준:**

| 심각도 | 색상 | 설명 |
|----------|-------|-------------|
| 정보 | 파란색 | 정보 제공 |
| 경고 | 노란색 | 관심 필수 |
| 오류 | 빨간색 | 문제 발견 |
| 중요 | 진한 빨강색 | 심각한 문제 |

**AlertSpec 구조:**

```python
from truthound.datadocs import AlertSpec, SeverityLevel

alert = AlertSpec(
    title="High Missing Values in 'email'",
    message="Column has 65.3% missing values",
    severity=SeverityLevel.WARNING,
    column="email",
    metric="null_ratio",
    value=0.653,
    threshold=0.5,
    suggestion="Consider imputation or removal",
)
```

> 이 섹션은 경고가 없는 경우 숨겨집니다.

### 9. 관례

사용자 정의 콘텐츠를 포함할 수 있습니다.

## SectionSpec

섹션 구성을 위한 데이터 클래스입니다.

```python
from truthound.datadocs import SectionSpec, SectionType, ChartSpec, AlertSpec

section = SectionSpec(
    section_type=SectionType.OVERVIEW,
    title="Overview",
    subtitle="Dataset summary and key metrics",
    charts=[ChartSpec(...)],      # Chart list
    tables=[{"headers": [...], "rows": [...]}],  # Table list
    metrics={"row_count": 1000},  # Metrics dictionary
    alerts=[AlertSpec(...)],      # Alert list
    text_blocks=["recommendation 1", "recommendation 2"],  # Text list
    custom_html="",               # Custom HTML
    collapsible=False,            # Whether collapsible
    collapsed_default=False,      # Default collapsed state
    priority=0,                   # Sort priority
    visible=True,                 # Visibility
    metadata={},                  # Additional metadata
)
```

## 섹션 렌더러

### 기본 사용법

```python
from truthound.datadocs import get_section_renderer, SectionType

# Get section renderer
renderer = get_section_renderer(SectionType.OVERVIEW)

# Render section
html = renderer.render(section_spec, chart_renderer, theme_config)
```

### 사용 가능한 렌더러

```python
from truthound.datadocs import (
    OverviewSection,
    ColumnsSection,
    QualitySection,
    PatternsSection,
    DistributionSection,
    CorrelationsSection,
    RecommendationsSection,
    AlertsSection,
    CustomSection,
)

# Direct usage
renderer = OverviewSection()
html = renderer.render(section_spec, chart_renderer, theme_config)
```

## 사용자 정의 섹션 렌더러

### 새 섹션 렌더러 등록

```python
from truthound.datadocs import (
    BaseSectionRenderer,
    SectionSpec,
    register_section_renderer,
)

@register_section_renderer("executive_summary")
class ExecutiveSummarySection(BaseSectionRenderer):
    """Executive summary section."""

    section_type = "executive_summary"

    def render(
        self,
        spec: SectionSpec,
        chart_renderer,
        theme_config,
    ) -> str:
        metrics = spec.metrics
        return f"""
        <section class="executive-summary">
            <h2>{spec.title}</h2>
            <div class="key-metrics">
                <div class="metric">
                    <span class="value">{metrics.get('quality_score', 0)}</span>
                    <span class="label">Quality Score</span>
                </div>
                <div class="metric">
                    <span class="value">{len(spec.alerts)}</span>
                    <span class="label">Issues Found</span>
                </div>
            </div>
            <div class="recommendation">
                {spec.text_blocks[0] if spec.text_blocks else ''}
            </div>
        </section>
        """
```

### 사용자 정의 섹션 사용

```python
from truthound.datadocs import ReportConfig, SectionType

config = ReportConfig(
    sections=[
        "executive_summary",  # Custom section (string)
        SectionType.OVERVIEW,
        SectionType.QUALITY,
        SectionType.COLUMNS,
    ]
)
```

## API 레퍼런스

### SectionType의 에눔

```python
class SectionType(str, Enum):
    OVERVIEW = "overview"
    COLUMNS = "columns"
    QUALITY = "quality"
    PATTERNS = "patterns"
    DISTRIBUTION = "distribution"
    CORRELATIONS = "correlations"
    RECOMMENDATIONS = "recommendations"
    ALERTS = "alerts"
    CUSTOM = "custom"
```

### SeverityLevel의 에눔

```python
class SeverityLevel(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"
```

### AlertSpec

```python
@dataclass
class AlertSpec:
    title: str                           # Alert title
    message: str                         # Alert message
    severity: SeverityLevel = SeverityLevel.INFO  # Severity
    column: str | None = None            # Related column
    metric: str | None = None            # Related metric name
    value: float | None = None           # Current value
    threshold: float | None = None       # Threshold value
    suggestion: str | None = None        # Improvement suggestion
```

### SectionSpec

```python
@dataclass
class SectionSpec:
    section_type: SectionType            # Section type
    title: str                           # Section title
    subtitle: str = ""                   # Subtitle
    charts: list[ChartSpec]              # Chart list
    tables: list[dict[str, Any]]         # Table list
    metrics: dict[str, Any]              # Metrics dictionary
    alerts: list[AlertSpec]              # Alert list
    text_blocks: list[str]               # Text block list
    custom_html: str = ""                # Custom HTML
    collapsible: bool = False            # Whether collapsible
    collapsed_default: bool = False      # Default collapsed state
    priority: int = 0                    # Sort priority
    visible: bool = True                 # Visibility
    metadata: dict[str, Any]             # Additional metadata
```

## 관련 문서

- [HTML 리포트](html-reports.md) - HTML 보고서 생성
- [차트](charts.md) - 차트 렌더링
- [사용자 정의 렌더러](custom-renderers.md) - 맞춤형 렌더러 개발
