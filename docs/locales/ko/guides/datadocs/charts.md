# 차트

Truthound Data Docs은 출력 형식을 기준으로 최적의 차트 렌더러를 자동으로 선택합니다.

## 차트 라이브러리

| 출력 형식 | 차트 렌더러 | 특성 |
|---------------|----------------|-----------------|
| **HTML** | ApexCharts | 대화식, 툴팁, 애니메이션, 줌 |
| **PDF** | SVG | 요구되는 JavaScript, 정체되는 연출 없음 |

## 지원되는 차트 유형

```python
from truthound.datadocs import ChartType

# All supported chart types
class ChartType(str, Enum):
    BAR = "bar"
    HORIZONTAL_BAR = "horizontal_bar"
    LINE = "line"
    PIE = "pie"
    DONUT = "donut"
    HISTOGRAM = "histogram"
    HEATMAP = "heatmap"
    SCATTER = "scatter"
    BOX = "box"
    GAUGE = "gauge"
    RADAR = "radar"
    TABLE = "table"
```

### Renderer의 지원 상태

| 차트 종류 | ApexCharts (HTML) | SVG (PDF) 다운로드 |
|------------|-------------------|-----------|
| 바 | ✅ | ✅ |
| 수평 바 | ✅ | ✅ |
| 줄 | ✅ | ✅ |
| 파이 | ✅ | ✅ |
| 도넛 | ✅ | ✅ |
| 히스토그램 | ✅ | ✅ (막대그래프로 대체) |
| 히트맵 | ✅ | ❌ |
| 분산 | ✅ | ❌ |
| 박스 플롯 | ✅ | ❌ |
| 계기 | ✅ | ❌ |
| 레이더 | ✅ | ❌ |

> PDF 출력에서 지원되지 않는 차트 유형은 막대 차트로 대체됩니다.

## ChartSpec

차트 구성을 위한 데이터 클래스입니다.

```python
from truthound.datadocs import ChartSpec, ChartType

chart = ChartSpec(
    chart_type=ChartType.DONUT,
    title="Data Types Distribution",
    subtitle="Column types breakdown",
    labels=["string", "integer", "float", "datetime"],
    values=[10, 5, 3, 2],
    series=None,              # For multi-series
    colors=["#2563eb", "#7c3aed", "#db2777", "#ea580c"],
    height=300,
    width=None,               # None = responsive
    show_legend=True,
    show_labels=True,
    show_grid=True,
    animation=True,
    options={},               # Additional chart-specific options
)
```

## 차트 렌더러 사용

### 기본 사용법

```python
from truthound.datadocs import (
    get_chart_renderer,
    ChartLibrary,
    ChartSpec,
    ChartType,
)

# ApexCharts renderer (for HTML)
renderer = get_chart_renderer(ChartLibrary.APEXCHARTS)

# SVG renderer (for PDF)
renderer = get_chart_renderer(ChartLibrary.SVG)

# Render chart
chart_spec = ChartSpec(
    chart_type=ChartType.BAR,
    title="Top Columns by Null Ratio",
    labels=["col_a", "col_b", "col_c"],
    values=[45.5, 23.1, 12.8],
)

html = renderer.render(chart_spec)
```

### CDN 의존성 검증

```python
from truthound.datadocs import CDN_URLS, ChartLibrary

# ApexCharts CDN URL
print(CDN_URLS[ChartLibrary.APEXCHARTS])
# ['https://cdn.jsdelivr.net/npm/apexcharts@3.45.1/dist/apexcharts.min.js']

# SVG has no external dependencies
print(CDN_URLS[ChartLibrary.SVG])
# []
```

## ApexCharts 렌더러

HTML 보고서의 기본 차트 렌더러입니다.

```python
from truthound.datadocs.charts import ApexChartsRenderer

renderer = ApexChartsRenderer()

# Check dependencies
deps = renderer.get_dependencies()
# ['https://cdn.jsdelivr.net/npm/apexcharts@3.45.1/dist/apexcharts.min.js']

# Render chart
chart_spec = ChartSpec(
    chart_type=ChartType.DONUT,
    title="Data Types",
    labels=["string", "integer", "float"],
    values=[10, 5, 3],
)
html = renderer.render(chart_spec)
```

### ApexCharts 옵션 사용자 지정

```python
chart_spec = ChartSpec(
    chart_type=ChartType.LINE,
    title="Quality Trend",
    labels=["Jan", "Feb", "Mar", "Apr"],
    values=[85, 87, 82, 90],
    options={
        "stroke": {"curve": "smooth"},
        "markers": {"size": 4},
        "yaxis": {"min": 0, "max": 100},
    },
)
```

## SVG 렌더러

PDF 출력을 위한 JavaScript-free 렌더러.

```python
from truthound.datadocs.charts import SVGChartRenderer

renderer = SVGChartRenderer()

# No dependencies
deps = renderer.get_dependencies()  # []

# Render chart
html = renderer.render(chart_spec)  # Returns pure SVG HTML
```

### SVG 지원 차트

SVG 렌더러는 기본적으로 다음 차트 유형을 지원합니다.

- 바
- 수평 바
- 줄
- 파이
- 도넛

다른 차트 유형은 막대 차트로 대체됩니다.

## 사용자 정의 차트 렌더러

### Renderer 등록하기

```python
from truthound.datadocs import (
    BaseChartRenderer,
    ChartSpec,
    register_chart_renderer,
)

@register_chart_renderer("plotly")
class PlotlyChartRenderer(BaseChartRenderer):
    """Plotly-based chart renderer."""

    library = "plotly"

    def render(self, spec: ChartSpec) -> str:
        import json

        trace = {
            "type": spec.chart_type.value,
            "x": spec.labels,
            "y": spec.values,
        }

        chart_id = f"chart-{id(spec)}"
        return f"""
        <div id="{chart_id}"></div>
        <script>
            Plotly.newPlot('{chart_id}', [{json.dumps(trace)}]);
        </script>
        """

    def get_dependencies(self) -> list[str]:
        return ["https://cdn.plot.ly/plotly-latest.min.js"]
```

### 사용자 정의 렌더러 사용

```python
from truthound.datadocs import get_chart_renderer

# Get registered custom renderer
renderer = get_chart_renderer("plotly")
html = renderer.render(chart_spec)
```

## HTMLReportBuilder에서 차트 라이브러리 지정하기

기본적으로 HTML 보고서는 ApexCharts을 사용하고 PDF는 SVG를 사용합니다.

```python
from truthound.datadocs import HTMLReportBuilder

# HTML report (ApexCharts auto-selected)
builder = HTMLReportBuilder(theme="light")
html = builder.build(profile)

# PDF export (SVG auto-selected)
from truthound.datadocs import export_to_pdf
export_to_pdf(profile, "report.pdf")  # Internally uses _use_svg=True
```

## API 레퍼런스

### ChartLibrary의 에눔

```python
from truthound.datadocs import ChartLibrary

class ChartLibrary(str, Enum):
    APEXCHARTS = "apexcharts"  # For HTML reports (default)
    SVG = "svg"                # For PDF export
```

### ChartSpec의 완전한 분야

```python
@dataclass
class ChartSpec:
    chart_type: ChartType        # Chart type (required)
    title: str = ""              # Chart title
    subtitle: str = ""           # Subtitle
    labels: list[str]            # X-axis labels
    values: list[float | int]    # Data values
    series: list[dict] | None = None  # Multi-series data
    colors: list[str] | None = None   # Color palette
    height: int = 300            # Chart height (px)
    width: int | None = None     # Chart width (None=responsive)
    show_legend: bool = True     # Display legend
    show_labels: bool = True     # Display labels
    show_grid: bool = True       # Display grid
    animation: bool = True       # Enable animation
    options: dict[str, Any]      # Additional options
```

### BaseChartRenderer 프로토콜

```python
class BaseChartRenderer(ABC):
    library: str  # Chart library name

    @abstractmethod
    def render(self, spec: ChartSpec) -> str:
        """Render chart to HTML."""
        ...

    @abstractmethod
    def get_dependencies(self) -> list[str]:
        """Return list of required CDN URLs."""
        ...
```

## 관련 문서

- [HTML 리포트](html-reports.md) - HTML 보고서 생성
- [섹션](sections.md) - 섹션 렌더러
- [PDF 내보내기](pdf-export.md) - PDF 내보내기
