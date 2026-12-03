# truthound lineage show

데이터 계보 정보를 표시합니다. 이 명령은 업스트림 소스와 다운스트림 소비자를 포함한 데이터 자산 간의 관계를 보여줍니다.

## 명령 구문

```bash
truthound lineage show <lineage_file> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `lineage_file` | 예 | 계보 파일 경로 (JSON) |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--node` | `-n` | None | 특정 노드에 집중 |
| `--direction` | `-d` | `both` | 횡단 방향 (상류, 하류, 모두) |
| `--format` | `-f` | `console` | 출력 형식 (현재 `console` 만 구현됨) |

!!! warning "포맷 옵션 제한"
    `--format` 옵션은 **현재 콘솔 출력만 구현되어 있습니다.**이지만 정의되어 있습니다.
    JSON 또는 DOT 내보내기의 경우 대신 `lineage visualize` 명령을 사용하십시오.

## 설명

`lineage show` 명령은 계보 정보를 표시합니다.

1. **표시 내용** 노드 관계 및 의존성
2. **필터** 특정 노드 및 방향

## 예제

### 기본 사용법

```bash
truthound lineage show lineage.json
```

출력:
```
Lineage Graph Summary
========================================
Nodes: 8
Edges: 10

Root nodes (2):
  raw_data (source)
  external_api (source)

Leaf nodes (2):
  analytics_table (table)
  data_warehouse (table)
```

### 특정 노드에 집중

```bash
truthound lineage show lineage.json --node analytics_table
```

출력:
```
Lineage for: analytics_table
Type: table

Upstream (2 nodes):
  <- aggregated_data (transformation)
  <- api_processed (transformation)

Downstream (0 nodes):
```

### 업스트림만

데이터가 어디에서 오는지만 보이기:

```bash
truthound lineage show lineage.json --node analytics_table --direction upstream
```

출력:
```
Lineage for: analytics_table
Type: table

Upstream (2 nodes):
  <- aggregated_data (transformation)
  <- api_processed (transformation)
```

### 다운스트림 전용

데이터가 어디로 가는지 보기:

```bash
truthound lineage show lineage.json --node raw_data --direction downstream
```

출력:
```
Lineage for: raw_data
Type: source

Downstream (1 nodes):
  -> cleaned_data (transformation)
```

### 시각적 내보내기 (대안)

JSON, DOT(Graphviz) 또는 기타 내보내기 형식의 경우 `lineage visualize` 명령을 사용합니다.

```bash
# Generate interactive HTML visualization
truthound lineage visualize lineage.json -o graph.html

# Generate Graphviz DOT file
truthound lineage visualize lineage.json -o graph.dot --renderer graphviz

# Generate Mermaid diagram
truthound lineage visualize lineage.json -o graph.md --renderer mermaid
```

[`lineage visualize`](visualize.md) 더 자세한 내용 보기

## 방향 설정

| 오시는길 | 설명 |
|-----------|-------------|
| `upstream` | 데이터 원본만 표시(데이터가 나오는 위치) |
| `downstream` | 데이터 소비자만 표시(데이터가 이동하는 곳) |
| `both` | 업스트림과 다운스트림 모두 보기 (기본값) |

## 사용 사례

### 1. 데이터 검색

```bash
# What feeds into my table?
truthound lineage show lineage.json --node my_table --direction upstream
```

### 2. 데이터 디버깅 문제

```bash
# Trace data flow both ways
truthound lineage show lineage.json --node problematic_table --direction both
```

### 3. 의존성 문서

문서 내보내기는 `lineage visualize`을 사용하십시오.

```bash
# Generate DOT file for documentation
truthound lineage visualize lineage.json -o docs/lineage.dot --renderer graphviz
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류 (노드를 찾을 수 없습니다, 잘못된 파일, 또는 다른 오류) |

## 관련 명령

- [`lineage impact`](impact.md) - 변경 영향 분석
- [`lineage visualize`](visualize.md) - 시각화 생성

## 관련 문서

- [데이터 계보 개요](index.md)
- [고급 기능](../../concepts/advanced.md)
