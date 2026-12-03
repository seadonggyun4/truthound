# 문서 명령

데이터 품질 보고서를 만드는 문서 생성 명령.

## 개요

| 명령 | 설명 | 주요 사용 사례 |
|---------|-------------|------------------|
| [`generate`](generate.md) | HTML/PDF 보고서 생성 | 정적 보고서 생성 |
| [`themes`](themes.md) | 사용 가능한 테마 목록 | 테마 선택 |

## Data Docs은 무엇일까요?

Data Docs은 프로필 데이터에서 생성 된 사람이 읽을 수있는 보고서입니다.

- **정적 HTML 파일** - 독립적 인 서버가 필요하지 않습니다.
- **PDF 보고서** - 인쇄 가능한 문서
- **CI/CD 아티팩트** - 빌드 출력으로 저장
- **공유 가능** - 이메일, 슬랙 또는 웹 호스팅

## 워크플로우

```mermaid
graph LR
    A[Data] --> B[profile]
    B --> C[profile.json]
    C --> D[docs generate]
    D --> E[report.html]
    D --> F[report.pdf]
```

## 간단한 예제

### HTML 보고서 생성

```bash
# Basic HTML report
truthound docs generate profile.json -o report.html

# With custom title and theme
truthound docs generate profile.json -o report.html --title "Q4 Data Report" --theme dark
```

### PDF 보고서 생성

```bash
# PDF output
truthound docs generate profile.json -o report.pdf --format pdf
```

!!! warning "PDF 시스템 종속성"
    PDF 내보내기에는 WeasyPrint **and** 시스템 라이브러리 (Pango, Cairo 등)가 필요합니다.

    ```bash
    # macOS
    brew install pango cairo gdk-pixbuf libffi

    # Ubuntu/Debian
    sudo apt-get install libpango-1.0-0 libpangocairo-1.0-0 libgdk-pixbuf2.0-0 libffi-dev

    # Then install Python package
    pip install truthound[pdf]
    ```

    [Data Docs 안내](../../guides/datadocs/pdf-export.md#1-system-library-installation) 문의드립니다.

### 테마 목록

```bash
truthound docs themes
```

## 보고서 기능

### 차트 렌더링

차트 라이브러리 선택 자동:

| 출력 형식 | 차트 렌더러 | 설명 |
|---------------|----------------|-------------|
| **HTML** | ApexCharts | 도구 설명 및 애니메이션이 포함 된 최신 대화 형 차트 |
| **PDF** | SVG | PDF 렌더링에 최적화된 제로 의존성 |

!!! tip "테마 인식 차트"
    차트는 선택한 테마에 자동으로 적응합니다. 어두운 모드 보고서는 최적의 가독성을 위해 모든 차트 요소(축 레이블, 범례, 도구 설명)에 밝은 색의 텍스트를 사용합니다.

### 테마 설정

| Theme | 설명 |
|-------|-------------|
| `light` | 한국 공공기관/연구용 A4 보고서 스타일이며 기본 테마 |
| `dark` | 같은 A4 정보 구조를 유지하는 다크 보고서 스타일 |
| `minimal` | 흑백/저채도 중심의 간결한 A4 보고서 스타일 |

## 사용 사례

### 1. CI/CD 통합

```yaml
# GitHub Actions
- name: Generate Data Report
  run: |
    truthound profile data.csv --format json -o profile.json
    truthound docs generate profile.json -o report.html --theme light

- name: Upload Report
  uses: actions/upload-artifact@v4
  with:
    name: data-quality-report
    path: report.html
```

### 2. 예정 보고서

```bash
# Daily report generation
truthound profile daily_data.csv --format json -o profile.json
truthound docs generate profile.json -o "report_$(date +%Y%m%d).html" --title "Daily Data Report"
```

### 3. 이메일 배포

```bash
# Generate PDF for email
truthound docs generate profile.json -o report.pdf --format pdf --theme light
```

## 다음 단계

- [generate](generate.md) - 보고서 생성
- [themes](themes.md) - 사용 가능한 테마 목록

## 관련 문서

- [Data Docs 안내](../../guides/datadocs.md)
- [프로필 명령](../core/profile.md)
- [자동 프로필 명령](../profiler/auto-profile.md)
