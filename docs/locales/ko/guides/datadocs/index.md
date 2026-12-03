# Data Docs 안내

이 가이드는 Truthound의 Python API로 HTML 보고서 생성을 다룹니다. 사용자 정의 된 보고서를 만들고, 테마를 적용하고, PDF로 내보내기위한 실용적인 워크 플로우가 포함됩니다.

---

## 빠른 시작

```python
from truthound.datadocs import generate_html_report

# Generate report from profile
html = generate_html_report(
    profile=profile_dict,
    title="Data Quality Report",
    theme="light",
)

# Save to file
with open("report.html", "w") as f:
    f.write(html)
```

---

## 주요 워크플로우

### 워크 플로우 1 : 유효성 검사 실행 + 프로파일 문서

```python
import truthound as th
from truthound.datadocs import generate_html_report, generate_validation_report
from pathlib import Path

# Step 1: Validate data
run = th.check("data.csv")

# Step 2: Profile data for profile-focused docs
profile = th.profile("data.csv")

# Step 3a: Generate profile docs
profile_html = generate_html_report(
    profile=profile.to_dict(),
    title="Daily Data Quality Report",
    theme="light",
)

# Step 3b: Generate validation docs from the canonical ValidationRunResult
validation_html = generate_validation_report(
    run,
    title="Daily Validation Run",
    theme="light",
)

# Step 4: Save both artifacts
Path("profile-report.html").write_text(profile_html)
Path("validation-report.html").write_text(validation_html)
```

검증 리포트의 `generate_validation_report`와 `ValidationDocsBuilder`는
`locale="en"`(기본값) 또는 `locale="ko"`로 본문 제목·표 머리글·알림을 번역합니다.
canonical 품질 수치·상태 코드·사용자 데이터는 바꾸지 않습니다. 미지원 locale은
`ValueError`입니다. locale 옵션은 3.1.13부터 제공되며 이전 버전에는 없습니다.

### 워크플로우 2: 맞춤형 테마 보고서

```python
from truthound.datadocs import generate_html_report
from truthound.datadocs.themes import ThemeConfig, ThemeColors

# Create custom theme
custom_theme = ThemeConfig(
    name="corporate",
    colors=ThemeColors(
        primary="#0066CC",
        secondary="#004499",
        success="#28A745",
        warning="#FFC107",
        error="#DC3545",
        background="#FFFFFF",
        text="#333333",
    ),
    logo_url="https://company.com/logo.png",
    font_family="'Segoe UI', Tahoma, sans-serif",
)

# Generate with custom theme
html = generate_html_report(
    profile=profile_dict,
    theme=custom_theme,
    title="Q4 Data Quality Report",
    subtitle="Finance Department",
)
```

### 워크 플로우 3 : PDF 내보내기

```python
from truthound.datadocs import generate_html_report
from truthound.datadocs.exporters import PDFExporter

# Generate HTML report
html = generate_html_report(
    profile=profile_dict,
    theme="light",
    chart_library="svg",  # Use SVG for PDF compatibility
)

# Export to PDF
exporter = PDFExporter()
exporter.export(html, output_path="report.pdf")
```

### 워크플로 4: 다국어 보고서

```python
from truthound.datadocs import generate_html_report, HTMLReportBuilder, ReportConfig

# Use ReportConfig to set language
config = ReportConfig(
    theme="light",
    language="ko",  # Korean
)

builder = HTMLReportBuilder(config=config)
html = builder.build(
    profile=profile_dict,
    title="데이터 품질 보고서",
)
```

---

## 전체 문서

Truthound Data Docs 모듈은 데이터 프로파일 결과를 시각적으로 매력적이고 상호 작용하는 HTML 보고서로 변환합니다.

## 하위 문서

| 문서 | 설명 |
|----------|-------------|
| [HTML 리포트](html-reports.md) | 정적 HTML 보고서 생성 |
| [테마](themes.md) | 6 내장 테마 + 사용자 정의 |
| [차트](charts.md) | ApexCharts 및 SVG 차트 렌더링 |
| [섹션](sections.md) | 9가지 섹션 유형의 설정 |
| [버전 관리](versioning.md) | 버전 관리 보고(4가지 전략) |
| [사용자 정의 렌더러](custom-renderers.md) | 사용자 정의 렌더러 개발 |
| [PDF 내보내기](pdf-export.md) | PDF 내보내기 (WeasyPrint) |

---

## 개요

Data Docs은 CI 작업에 첨부하거나, 검토자와 공유하거나, 파이프라인 출력으로 보관할 수 있는 정적 데이터 품질 보고서 아티팩트에 중점을 둡니다.

| 출력 | 기능 | 의존성 |
|--------|---------------|--------------|
| **HTML 보고서** | 독립된 HTML 보고서 생성 | 없음 (CDN 기반) |
| **PDF 보고서** | 인쇄 가능한 배포 아티팩트 | `truthound[pdf]` |
| **마크다운 보고서** | 리뷰 친화적 텍스트 아티팩트 | None |

### 주요 특징

- **제로 의존성**: npm/node 빌드가 필요 없음, CDN에서 JS 로드됨
- **자가**: 단일 HTML 파일이 오프라인에서 작동
- **6 내장 테마**: 기본값, 라이트, 다크, 프로페셔널, 미니멀, 모던 + 엔터프라이즈 사용자 지정
- **자동 차트 렌더링**: HTML의 경우 ApexCharts, PDF의 경우 SVG (자동 선택)
- **반응형 디자인**: 모바일/태블릿/데스크톱 지원
- **인쇄 최적화**: 인쇄하기 쉬운 CSS 포함
- **PDF 내보내기**: 족제비 인쇄 (선택 사항)
- **다국어 지원**: 15개 언어(en, ko, ja, zh, de, fr, es, pt, it, ru, ar, th, vi, id, tr) 지원
- **버전 보고**: 4가지 전략 (증가, 시맨틱, 타임스탬프, GitLike)

---

## 설치

```bash
# Basic installation (HTML report support - requires Jinja2)
pip install truthound[reports]

# PDF export support
pip install truthound[pdf]

# Full installation
pip install truthound[all]
```

> **참고**: HTML 보고서 생성에는 Jinja2가 필요합니다. `truthound[reports]` 또는 `truthound[all]`를 설치하십시오.

PDF 내보내기 시스템 종속성은 [PDF 내보내기](pdf-export.md) 문서를 참조하십시오.

---

## 빠른 시작

### 1. 프로필 생성

```bash
truthound auto-profile data.csv -o profile.json
```

### 2. HTML 보고서 생성

```bash
truthound docs generate profile.json -o report.html
```

### 3. Python API

```python
from truthound.datadocs import generate_html_report

html = generate_html_report(
    profile=profile_dict,
    title="Data Quality Report",
    theme="light",
    output_path="report.html",
)
```

자세한 내용은 [HTML 리포트](html-reports.md) 문서를 참조하십시오.

---

## CLI 명령

### `truthound docs generate`

```bash
truthound docs generate <profile_file> [OPTIONS]

# Options:
#   -o, --output TEXT    Output file path
#   -t, --title TEXT     Report title
#   -s, --subtitle TEXT  Subtitle
#   --theme TEXT         Theme (light, dark, minimal)
#   -f, --format TEXT    Output format (html, pdf)
```

### `truthound docs themes`

```bash
truthound docs themes  # List available themes
```

---

## 아키텍처

```
src/truthound/datadocs/
├── __init__.py          # Module exports
├── base.py              # Types, Enums, Protocols
├── builder.py           # HTMLReportBuilder, ProfileDataConverter
├── charts.py            # ApexChartsRenderer, SVGChartRenderer
├── sections.py          # 9 section renderers
├── styles.py            # CSS stylesheets
│
├── engine/              # Pipeline engine
│   ├── context.py       # ReportContext, ReportData
│   ├── pipeline.py      # ReportPipeline
│   └── registry.py      # ComponentRegistry
│
├── themes/              # Theme system
│   ├── base.py          # ThemeConfig, ThemeColors
│   ├── default.py       # 6 built-in themes
│   ├── enterprise.py    # EnterpriseTheme
│   └── loader.py        # YAML/JSON loader
│
├── renderers/           # Custom renderers
│   ├── base.py          # BaseRenderer
│   ├── jinja.py         # JinjaRenderer
│   └── custom.py        # String/File/Callable renderers
│
├── exporters/           # Output formats
│   ├── base.py          # BaseExporter
│   ├── html_reporter.py # HtmlExporter
│   ├── pdf.py           # PdfExporter, OptimizedPdfExporter
│   └── markdown.py      # MarkdownExporter
│
├── versioning/          # Version management
│   ├── version.py       # 4 version strategies
│   ├── storage.py       # InMemory, File storage
│   └── diff.py          # ReportDiffer
│
├── i18n/                # Multilingual support
│   ├── catalog.py       # 15 languages
│   ├── plurals.py       # CLDR plural rules
│   └── formatting.py    # Number/date formatting
```

### 계급 계층

```
BaseChartRenderer (ABC)
├── ApexChartsRenderer  # HTML reports (default)
└── SVGChartRenderer    # PDF export

BaseSectionRenderer (ABC)
├── OverviewSection
├── ColumnsSection
├── QualitySection
├── PatternsSection
├── DistributionSection
├── CorrelationsSection
├── RecommendationsSection
├── AlertsSection
└── CustomSection
```

---

## CI/CD 연동

### GitHub 액션

```yaml
name: Data Quality Report

on:
  schedule:
    - cron: '0 6 * * *'

jobs:
  report:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - run: pip install truthound
      - run: truthound auto-profile data.csv -o profile.json
      - run: truthound docs generate profile.json -o report.html
      - uses: actions/upload-artifact@v4
        with:
          name: data-quality-report
          path: report.html
```

### GitLab CI는이

```yaml
data-quality-report:
  stage: report
  image: python:3.11
  script:
    - pip install truthound
    - truthound auto-profile data.csv -o profile.json
    - truthound docs generate profile.json -o report.html
  artifacts:
    paths:
      - report.html
```

---

## 문제 해결

### 차트가 렌더링되지 않음

JavaScript을 CDN에서 로드할 수 없는 환경에서는 PDF 형식을 사용하십시오.

```bash
truthound docs generate profile.json -o report.pdf --format pdf
```

### PDF 내보내기 실패

시스템 라이브러리가 필요합니다. [PDF 내보내기](pdf-export.md) 문서를 참조하십시오.

## 관련 문서

- [HTML 리포트](html-reports.md) - 정적 HTML 보고서 생성
- [테마](themes.md) - 테마 사용자 정의
- [차트](charts.md) - 차트 렌더링
- [PDF 내보내기](pdf-export.md) - PDF 내보내기
