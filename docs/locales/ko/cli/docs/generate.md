# truthound docs generate

프로필 데이터에서 HTML 또는 PDF 보고서를 생성합니다.

!!! warning "의존성"
    - HTML 보고서는 Jinja2가 필요합니다 : `pip install truthound[reports]`
    - PDF 보고서는 WeasyPrint : `pip install truthound[pdf]`이 필요합니다.

## 명령 구문

```bash
truthound docs generate <profile_file> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `profile_file` | 예 | 프로필 파일의 경로 (JSON from auto-profile) |

!!! warning "일반적인 실수"
    이 명령은 데이터 파일이 아닌 **프로필 JSON 파일**을 필요로 합니다.
    데이터 파일(CSV, Parquet 등)을 전달하면 유용한 오류가 표시됩니다.

    ```
    Error: 'data.csv' appears to be a data file, not a profile JSON.

    This command requires a profile JSON file from 'auto-profile'.

    To generate a report from your data:
      1. First, create a profile:
         truthound auto-profile data.csv -o profile.json

      2. Then, generate the report:
         truthound docs generate profile.json -o report.html
    ```

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--output` | `-o` | None | 출력 파일 경로 |
| `--title` | `-t` | `Data Profile Report` | 제목 보고 |
| `--subtitle` | `-s` | `""` | 자막 보고 |
| `--theme` | | `light` | 테마 (밝음, 어둡음, 최소) |
| `--format` | `-f` | `html` | 출력 형식 (html, pdf) |

## 설명

`docs generate` 명령은 프로파일 데이터로부터 사람이 읽을 수 있는 보고서를 생성합니다.

1. **파세스는** 프로필 JSON 데이터
2. **적용** 선택한 테마 및 스타일링
3. ApexCharts(HTML) 또는 SVG(PDF)를 사용하는 **렌더** 차트
4. **출력** 독립형 HTML 또는 PDF 파일

### 생성된 보고서 기능

- **자가** - 스타일과 스크립트가 포함된 단일 파일
- **오프라인 보기** - 서버 또는 인터넷이 필요하지 않습니다
- **CI/CD 준비** - 빌드 아티팩트로 저장
- **공유 가능** - 웹에서 이메일, 슬랙 또는 호스트

## 예제

### 기본 HTML 보고서

```bash
truthound docs generate profile.json -o report.html
```

출력: `report.html` - 모든 브라우저에서 볼 수 있는 독립 실행형 HTML 파일입니다.

### 사용자 정의 제목과 테마

```bash
truthound docs generate profile.json -o report.html --title "Q4 Data Quality Report" --subtitle "Production Database" --theme dark
```

### PDF 출력

```bash
truthound docs generate profile.json -o report.pdf --format pdf
```

!!! warning "PDF 시스템 종속성"
    PDF 내보내기에는 WeasyPrint **and** 시스템 라이브러리 (Pango, Cairo 등)가 필요합니다.

    `pip install truthound[pdf]`은 Python 패키지만 설치합니다. 시스템 라이브러리도 설치해야 합니다.

    ```bash
    # macOS
    brew install pango cairo gdk-pixbuf libffi

    # Ubuntu/Debian
    sudo apt-get install libpango-1.0-0 libpangocairo-1.0-0 libgdk-pixbuf2.0-0 libffi-dev

    # Then install Python package
    pip install truthound[pdf]
    ```

    [Data Docs 안내](../../guides/datadocs/pdf-export.md#1-system-library-installation) 전체 설치 지침을 참조하십시오.

### 전체 예제

```bash
truthound docs generate profile.json \
  -o quarterly_report.html \
  --title "Q4 2025 Data Quality Report" \
  --subtitle "Customer Analytics Pipeline" \
  --theme light
```

## 테마

| 테마 | 설명 | 권장 용도 |
|-------|-------------|----------|
| `light` | 한국 공공기관/연구용 A4 보고서 스타일이며 기본 테마 | 인쇄 보고서, 공식 검토 |
| `dark` | 같은 A4 정보 구조를 유지하는 다크 보고서 스타일 | 어두운 환경의 화면 검토 |
| `minimal` | 흑백/저채도 중심의 간결한 A4 보고서 스타일 | 내부 보고서, 흑백 인쇄 |

`default`는 `light`의 hidden alias입니다. `professional`과 `modern`은 한 릴리스 동안 `light`로 매핑되는 deprecated alias이며 공개 테마 목록에는 표시하지 않습니다.

## 차트 렌더링

- **HTML 보고서**: 툴팁과 애니메이션이 포함된 최신 대화식 차트에 ApexCharts 사용
- **PDF 보고서**: 최상의 호환성을 위해 SVG 렌더링 사용(JavaScript 종속성 없음)

차트 라이브러리 선택은 출력 형식에 따라 자동으로 이루어지며, 구성이 필요하지 않습니다.

## 보고서 내용

생성된 보고서는 다음과 같습니다.

### 개요 섹션
- 데이터 집합 요약(행, 열, 크기)
- 데이터 품질 점수
- 생성 타임스탬프

### 열 분석
- 데이터 유형 및 통계
- Null/누락된 값 비율
- 고유 값 수
- 배포 차트

### 품질 지표
- 전체 비율
- 유효성 검사
- 패턴 감지 결과

### 시각화
- 분포 히스토그램
- 관련 열지도
- 누락된 값 패턴

## 사용 사례

### 1. CI/CD 통합

```yaml
# GitHub Actions
- name: Generate Profile
  run: truthound profile data.csv --format json -o profile.json

- name: Generate Report
  run: truthound docs generate profile.json -o report.html --theme light

- name: Upload Artifact
  uses: actions/upload-artifact@v4
  with:
    name: data-quality-report
    path: report.html
```

### 2. 예정 보고서

```bash
#!/bin/bash
# daily_report.sh
DATE=$(date +%Y%m%d)
truthound profile /data/daily_export.csv --format json -o profile.json
truthound docs generate profile.json \
  -o "/reports/daily_${DATE}.html" \
  --title "Daily Data Report - ${DATE}"
```

### 3. 여러 테마

```bash
# Generate reports in multiple themes
for theme in light dark minimal; do
  truthound docs generate profile.json \
    -o "report_${theme}.html" \
    --theme $theme
done
```

### 4. 배포 PDF

```bash
# Generate PDF for email distribution
truthound docs generate profile.json \
  -o report.pdf \
  --format pdf \
  --theme light \
  --title "Monthly Data Quality Summary"
```

## 작업 흐름: 보고할 프로필

```bash
# Step 1: Generate profile
truthound auto-profile data.csv -o profile.json --format json

# Step 2: Generate report
truthound docs generate profile.json -o report.html

# Step 3: Open in browser
open report.html  # macOS
# or: xdg-open report.html  # Linux
# or: start report.html  # Windows
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 생성 오류 |
| 2 | 인자 또는 파일을 찾을 수 없음 |

## 관련 명령

- [`docs themes`](themes.md) - 사용 가능한 테마 목록
- [`profile`](../core/profile.md) - 기본 프로필 생성
- [`auto-profile`](../profiler/auto-profile.md) - 자세한 프로필을 생성

## 관련 문서

- [Data Docs 안내](../../guides/datadocs.md)
- [화이트 라벨링](../../concepts/advanced.md)
