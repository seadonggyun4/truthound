# 계보 명령

데이터 계보 추적 및 시각화 명령.

## 개요

| 명령 | 설명 | 주요 사용 사례 |
|---------|-------------|------------------|
| [`show`](show.md) | 계보 정보 표시 | 의존성 탐색 |
| [`impact`](impact.md) | 변경 영향 분석 | 변경 관리 |
| [`visualize`](visualize.md) | 계보 시각화 생성 | 문서 |

## 데이터 계보(Data Lineage)란 무엇인가?

데이터 계보가 시스템을 통해 데이터의 흐름을 추적합니다.

- **업스트림**: 데이터가 어디에서 오는지
- **다운스트림**: 데이터가 이동하는 곳(소비자)
- **변환**: 데이터 수정 방법

## 계보 파일 형식

계보 정보는 JSON 형식으로 저장됩니다.

```json
{
  "version": "1.0",
  "nodes": [
    {
      "id": "raw_data",
      "type": "source",
      "name": "Raw Data",
      "metadata": {
        "path": "s3://bucket/raw/",
        "format": "parquet"
      }
    },
    {
      "id": "cleaned_data",
      "type": "transformation",
      "name": "Cleaned Data",
      "metadata": {
        "path": "s3://bucket/cleaned/",
        "transformation": "data_cleaning_job"
      }
    },
    {
      "id": "analytics_table",
      "type": "table",
      "name": "Analytics Table",
      "metadata": {
        "database": "analytics",
        "table": "user_metrics"
      }
    }
  ],
  "edges": [
    {
      "source": "raw_data",
      "target": "cleaned_data"
    },
    {
      "source": "cleaned_data",
      "target": "analytics_table"
    }
  ]
}
```

## 워크플로우

```mermaid
graph LR
    A[Lineage File] --> B{Task?}
    B -->|Explore| C[lineage show]
    B -->|Impact| D[lineage impact]
    B -->|Document| E[lineage visualize]
    C --> F[Console/JSON/DOT]
    D --> G[Impact Report]
    E --> H[HTML/SVG/Mermaid]
```

## 간단한 예제

### 데이터 계보 표시

```bash
# Show all lineage
truthound lineage show lineage.json

# Show upstream of a specific node
truthound lineage show lineage.json --node analytics_table --direction upstream

# Export as DOT format
truthound lineage show lineage.json --format dot > lineage.dot
```

### 영향 분석

```bash
# Analyze impact of changing raw_data
truthound lineage impact lineage.json raw_data

# Limit analysis depth
truthound lineage impact lineage.json raw_data --max-depth 2
```

### 시각화

```bash
# Generate interactive D3 visualization
truthound lineage visualize lineage.json -o graph.html

# Generate Graphviz diagram
truthound lineage visualize lineage.json -o graph.svg --renderer graphviz

# Generate Mermaid diagram
truthound lineage visualize lineage.json -o graph.md --renderer mermaid
```

## 시각화 렌더러

| 렌더러 | 출력 | 주요 기능 |
|----------|--------|----------|
| `d3` | HTML | 상호 작용하는, 팬/급상승, 공구 끝 |
| `cytoscape` | HTML | 인터랙티브, 레이아웃, 검색 |
| `graphviz` | SVG/PNG 이미지 | 정적, 출판 품질 |
| `mermaid` | Markdown | 문서에 삽입 가능 |

## 노드 종류

| 유형 | 설명 | 아이콘 |
|------|-------------|------|
| `source` | 원시 데이터 소스 | 📥 |
| `table` | 데이터베이스 테이블 | 🗃️ |
| `file` | 파일 기반 데이터 | 📄 |
| `stream` | 스트리밍 소스 | 🌊 |
| `transformation` | 데이터 변환 | ⚙️ |
| `validation` | 검증 체크포인트 | ✅ |
| `model` | ML 모델 | 🤖 |
| `report` | 출력 보고서 | 📊 |
| `external` | 외부 시스템 | 🔗 |
| `virtual` | 가상/계산된 데이터 집합 | 💭 |

## 사용 사례

### 1. 데이터 검색

```bash
# Explore what feeds into a table
truthound lineage show lineage.json --node my_table --direction upstream
```

### 2. 영향 분석 변경

```bash
# Before changing a source, check what's affected
truthound lineage impact lineage.json source_table -o impact_report.json
```

### 3. 문서

```bash
# Generate documentation for data catalog
truthound lineage visualize lineage.json -o docs/lineage.html --renderer d3 --theme light
```

### 4. 디버깅

```bash
# Trace data flow to find issues
truthound lineage show lineage.json --node failed_table --direction both
```

## OpenLineage과의 통합

Truthound은 Python API를 통해 상호 운용성에 대한 OpenLineage 표준을 지원합니다.

```python
from truthound.lineage.integrations.openlineage import OpenLineageEmitter

# Create emitter
emitter = OpenLineageEmitter()

# Start a run
run = emitter.start_run("my-job")

# Emit completion
emitter.emit_complete(run, outputs=[...])
```

!!! note "OpenLineage API"
    OpenLineage 통합은 Python API를 통해 사용할 수 있습니다.
    CLI 명령으로 가져오기/내보내기 기능은 향후 릴리스에 사용할 예정입니다.

## 다음 단계

- [show](show.md) - 계보 정보 표시
- [impact](impact.md) - 변경 영향 분석
- [visualize](visualize.md) - 시각화 생성

## 관련 문서

- [고급 기능](../../concepts/advanced.md)
- [OpenLineage 연동](../../concepts/openlineage.md)
