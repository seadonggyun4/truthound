# truthound lineage visualize

데이터 계보의 시각적 표현을 생성합니다. 이 명령은 데이터 흐름의 대화식 또는 정적 다이어그램을 만듭니다.

네이티브 D3·Cytoscape·Graphviz·Mermaid 부분 그래프는 프로세스가 달라도 원본
그래프의 노드 삽입 순서를 유지합니다. 초점 노드를 지정해도 해시 집합의 순회 순서로
노드 순서를 바꾸지 않으며, 탐색 깊이와 필터의 기존 의미는 그대로 유지합니다.

## 명령 구문

```bash
truthound lineage visualize <lineage_file> -o <output> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `lineage_file` | 예 | 계보 파일 경로 (JSON) |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--output` | `-o` | **필수** | 출력 파일 경로 |
| `--renderer` | `-r` | `d3` | 렌더러 (d3, cytoscape, graphviz, 인어) |
| `--theme` | `-t` | `light` | 테마 (빛, 어둠) |
| `--focus` | `-f` | None | 특정 노드에 집중 |

## 설명

`lineage visualize` 명령은 시각적 계보 다이어그램을 생성합니다.

1. 선택된 렌더러가 있는 **렌더**의 계보 그래프
2. **적용** 테마 및 스타일링
3. **지원**의 상호 작용하는과 정체되는 산출
4. **활성화** 특정 노드에 초점을 맞춘 뷰

## 렌더러

### D3.js (`d3`)

JavaScript과 대화 형 HTML 시각화.

**주요 기능:**
- 팬 및 줌
- 노드 드래그
- 마우스 커서 툴팁
- 접을 수 있는 분지
- 검색 기능

```bash
truthound lineage visualize lineage.json -o graph.html --renderer d3
```

**출력**: 대화식 HTML 파일

### Cytoscape.js (`cytoscape`) 파일 정보

고급 대화형 그래프 시각화입니다.

**주요 기능:**
- 다중 레이아웃 알고리즘
- 고급 필터링
- PNG/SVG로 내보내기
- 노드 클러스터링
- 경로 강조 표시

```bash
truthound lineage visualize lineage.json -o graph.html --renderer cytoscape
```

**출력**: 대화식 HTML 파일

### 그래비츠 (`graphviz`)

정적 출판 품질 다이어그램.

**주요 기능:**
- 자동 레이아웃
- 여러 출력 형식 (SVG, PNG, PDF)
- 인쇄 가능한 품질
- 결정론적 레이아웃

```bash
truthound lineage visualize lineage.json -o graph.svg --renderer graphviz
```

**출력**: SVG, PNG 또는 PDF(확장자에 기반)

!!! warning "Graphviz 시스템 종속성"
    `graphviz` 렌더러는 Graphviz 시스템 패키지가 필요합니다.

    ```bash
    # macOS
    brew install graphviz

    # Ubuntu/Debian
    sudo apt-get install graphviz

    # Fedora/RHEL
    sudo dnf install graphviz

    # Windows (via Chocolatey)
    choco install graphviz
    ```

### 인어 (`mermaid`)

마크다운-내재된 다이어그램.

**주요 기능:**
- 텍스트 기반 형식
- Markdown에 삽입 가능
- GitHub/GitLab의 연출
- 문서 친화적

```bash
truthound lineage visualize lineage.json -o graph.md --renderer mermaid
```

**출력**: 인어 다이어그램이 포함된 Markdown 파일

## 예제

### 기본 D3 시각화

```bash
truthound lineage visualize lineage.json -o lineage_graph.html
```

대화식 그래프를 보여주는 브라우저에서 열립니다.

### 어두운 테마로 Cytoscape

```bash
truthound lineage visualize lineage.json -o graph.html --renderer cytoscape --theme dark
```

### 정적 SVG with Graphviz

```bash
truthound lineage visualize lineage.json -o lineage.svg --renderer graphviz
```

### 문서를위한 인어

```bash
truthound lineage visualize lineage.json -o lineage.md --renderer mermaid
```

산출 (`lineage.md`):
````markdown
```mermaid
graph LR
    subgraph Sources
        raw_data[(Raw Data)]
        external_api[(External API)]
    end

    subgraph Transformations
        cleaned_data[Cleaned Data]
        aggregated_data[Aggregated Data]
        api_processed[API Processed]
    end

    subgraph Tables
        analytics_table[Analytics Table]
        data_warehouse[Data Warehouse]
    end

    raw_data --> cleaned_data
    cleaned_data --> aggregated_data
    cleaned_data --> data_warehouse
    aggregated_data --> analytics_table
    external_api --> api_processed
    api_processed --> analytics_table
```
````

### 상세 보기

특정 노드와 그 연결에 집중:

```bash
truthound lineage visualize lineage.json -o focused.html --focus analytics_table
```

출력은 연결된 노드만 중심으로 `analytics_table`을 보여줍니다.

### 어두운 테마로 보기 초점 맞추기

```bash
truthound lineage visualize lineage.json -o focused.html --renderer d3 --theme dark --focus my_node
```

## 렌더러 비교

| 기능 | D3 | 사이토스케이프 | 그래프비즈 | 인어 |
|---------|----|-----------|---------:|---------|
| 대화식 | 예 | 예 | 아니요 | 아니요 |
| 팬/줌 | 예 | 예 | 아니요 | 아니요 |
| 노드 드래그 | 예 | 예 | 아니요 | 아니요 |
| 정적 내보내기 | 아니요 | 예 | 예 | 예 |
| 마크다운 Embed | 아니요 | 아니요 | 아니요 | 예 |
| 사용자 정의 레이아웃 | 기본 | 고급 | 자동 | 기본 |
| 큰 그래프 | 좋은 | 좋은 정보 | 좋은 | 제한 |
| 오프라인 사용 | 예 | 예 | 예 | No*은 |

*인어 렌더러 필요 (GitHub, GitLab 또는 인어 - cli)

## 테마 설정

모든 렌더러는 `light` 및 `dark` 테마를 모두 지원합니다.

```bash
# Light theme (default)
truthound lineage visualize lineage.json -o graph.html --theme light

# Dark theme
truthound lineage visualize lineage.json -o graph.html --theme dark
```

### 테마 비교

| 가로 | 밝은 | 어둡게 |
|--------|-------|------|
| 배경 | 화이트 (`#FFFFFF`) | 해군 (`#1a1a2e`) |
| 텍스트 | 어두운 회색 (`#333`) | 밝은 회색 (`#e0e0e0`) |
| 패널 배경 | 흰색 | 어두운 파란색 (`#16213e`) |
| 노드 색상 | 표준 팔레트 | 밝은 팔레트 |

### 어두운 테마 노드 색상

| 유형 | 밝은 | 어둡게 |
|------|-------|------|
| source | `#4CAF50` | `#66BB6A` |
| table | `#2196F3` | `#42A5F5` |
| file | `#9C27B0` | `#AB47BC` |
| stream | `#FF9800` | `#FFA726` |
| transformation | `#607D8B` | `#78909C` |
| validation | `#E91E63` | `#EC407A` |
| model | `#00BCD4` | `#26C6DA` |
| report | `#795548` | `#8D6E63` |
| external | `#9E9E9E` | `#BDBDBD` |
| virtual | `#CDDC39` | `#D4E157` |

사용자 정의 색상은 `RenderConfig`을 통해 프로그래밍 방식으로 구성 할 수 있습니다.

### 테마 지원 Renderer

| 렌더러 | 테마 지원 | 참고 |
|----------|---------------|-------|
| d3 | 가득 찬 | 어두운 배경, 텍스트, 도구 설명과 HTML 출력 |
| cytoscape | 가득 찬 | 어두운 패널, 컨트롤을 사용하는 HTML 출력 |
| graphviz | 가득 찬 | 어두운 배경, 글꼴 색상 SVG/PNG |
| mermaid | HTML만 | 테마 무시 (관찰자에 의해 렌더링됨) |

!!! warning "인어 테마 제한"
    `--theme` 옵션은 Mermaid가 `.html` 형식으로 출력 할 때만 작동합니다.
    `.md` 또는 `.mmd`로 출력 할 때 다이어그램으로 인해 테마가 무시됩니다.
    뷰잉 플랫폼(GitHub, GitLab 등)에 의해 렌더링되며, Truthound에 의해 렌더링되지 않는다.

    ```bash
    # Theme applies (HTML output)
    truthound lineage visualize lineage.json -o graph.html --renderer mermaid --theme dark

    # Theme ignored (Markdown output - viewer decides theme)
    truthound lineage visualize lineage.json -o graph.md --renderer mermaid --theme dark
    ```

## Renderer의 출력 형식

| 렌더러 | 지원되는 출력 |
|----------|-------------------|
| d3 | `.html` |
| cytoscape | `.html` |
| graphviz | `.svg`, `.png`, `.pdf` |
| mermaid | `.md`, `.mmd` |

## 사용 사례

### 1. 문서

```bash
# Generate for data catalog
truthound lineage visualize lineage.json -o docs/lineage.html --renderer cytoscape --theme light
```

### 2. 발표

```bash
# High-quality static diagram
truthound lineage visualize lineage.json -o slides/lineage.svg --renderer graphviz
```

### 3. README 파일

```bash
# Embed in GitHub README
truthound lineage visualize lineage.json -o README_LINEAGE.md --renderer mermaid
```

### 4. 디버깅

```bash
# Focus on problematic node
truthound lineage visualize lineage.json -o debug.html --focus broken_table --renderer d3
```

### 5. CI/CD 아티팩트

```yaml
# GitHub Actions
- name: Generate Lineage Diagram
  run: |
    truthound lineage visualize lineage.json -o lineage.html --renderer cytoscape

- name: Upload Artifact
  uses: actions/upload-artifact@v4
  with:
    name: lineage-diagram
    path: lineage.html
```

### 6. 다중 형식

```bash
# Generate all formats
truthound lineage visualize lineage.json -o lineage.html --renderer d3
truthound lineage visualize lineage.json -o lineage.svg --renderer graphviz
truthound lineage visualize lineage.json -o lineage.md --renderer mermaid
```

## 사용자 정의

### 노드 색상 (유형별)

| 유형 | 색상 | 육각 코드 |
|------|-------|----------|
| source | 녹색 | `#4CAF50` |
| table | 파란색 | `#2196F3` |
| file | 보라색 | `#9C27B0` |
| stream | 주황색 | `#FF9800` |
| transformation | 파란 회색 | `#607D8B` |
| validation | 분홍색 | `#E91E63` |
| model | 청록색 | `#00BCD4` |
| report | 브라운 | `#795548` |
| external | 회색 | `#9E9E9E` |
| virtual | 라임 | `#CDDC39` |

### 가장자리 색상 (타입별)

| 유형 | 색상 | 육각 코드 |
|------|-------|----------|
| derived_from | 파란색 | `#2196F3` |
| validated_by | 분홍색 | `#E91E63` |
| used_by | 녹색 | `#4CAF50` |
| transformed_to | 주황색 | `#FF9800` |
| joined_with | 보라색 | `#9C27B0` |
| aggregated_to | 청록색 | `#00BCD4` |
| filtered_to | 파란 회색 | `#607D8B` |
| depends_on | 브라운 | `#795548` |

### 가장자리 스타일

- 솔리드 라인: 직접 데이터 흐름
- 돌진된 라인: 선택/조건적인 흐름
- 화살표 방향: 데이터 흐름 방향

## 성능 팁

큰 그래프 (100+ 노드):

```bash
# Use Cytoscape for best performance
truthound lineage visualize large_lineage.json -o graph.html --renderer cytoscape

# Or generate static SVG
truthound lineage visualize large_lineage.json -o graph.svg --renderer graphviz

# Focus on subset
truthound lineage visualize large_lineage.json -o focused.html --focus important_node
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류 (렌더러 오류, 유효하지 않은 파일 또는 기타 오류) |

## 관련 명령

- [`lineage show`](show.md) - 계보 정보 표시
- [`lineage impact`](impact.md) - 변경 영향 분석

## Python API

프로그래밍 방식으로 액세스하려면 `get_renderer` 팩토리 함수 또는 렌더러 클래스를 직접 사용하십시오.

```python
from truthound.lineage import LineageGraph
from truthound.lineage.visualization import (
    get_renderer,  # Factory function
    D3Renderer,
    CytoscapeRenderer,
    GraphvizRenderer,
    MermaidRenderer,
    RenderConfig,
)

# Load graph
graph = LineageGraph.load("lineage.json")

# Option 1: Use factory function with theme (recommended)
renderer = get_renderer("d3", theme="dark")

# render() returns JSON data for D3.js
json_data = renderer.render(graph)

# render_html() returns complete interactive HTML page with dark theme
html = renderer.render_html(graph)

# Option 2: Create renderer directly with theme
renderer = D3Renderer(theme="dark")
html = renderer.render_html(graph)

# Option 3: Use RenderConfig for fine-grained control
renderer = D3Renderer()
config = RenderConfig(
    theme="dark",
    highlight_nodes=["my_node"],
)
html = renderer.render_html(graph, config)

# Render subgraph focused on a specific node (returns JSON)
json_subgraph = renderer.render_subgraph(
    graph,
    root_node_id="my_table",
    direction="both",  # "upstream" or "downstream"
    max_depth=3,
)

# Save output
with open("graph.html", "w") as f:
    f.write(html)
```

### 사용 가능한 렌더러

| 렌더러 종류 | 클래스 | 출력 형식 |
|---------------|-------|---------------|
| `"d3"` | `D3Renderer` | HTML (대화형) |
| `"cytoscape"` | `CytoscapeRenderer` | HTML (대화형) |
| `"graphviz"` | `GraphvizRenderer` | SVG/PNG/PDF (정적) |
| `"mermaid"` | `MermaidRenderer` | 마크다운 (텍스트) |

## 관련 문서

- [데이터 계보 개요](index.md)
- [Data Docs 세대](../../guides/datadocs.md)
