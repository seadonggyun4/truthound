# truthound lineage impact

변경 사항이 데이터 자산에 미치는 영향을 분석합니다. 이 명령은 특정 노드를 수정하여 영향을 받는 모든 하위 종속성을 식별합니다.

## 명령 구문

```bash
truthound lineage impact <lineage_file> <node> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `lineage_file` | 예 | 계보 파일 경로 (JSON) |
| `node` | 예 | 영향을 분석하는 노드 ID |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--max-depth` | | `-1` | 최대 분석 깊이 (-1 무제한) |
| `--output` | `-o` | None | 출력 파일 경로 |

## 설명

`lineage impact` 명령은 충격 분석을 수행합니다.

1. **식별** 노드의 모든 다운스트림 종속성
2. **계산** 충격 레벨은 거리에 따라
3. **보고서** 세부 사항과 영향을 자산
4. **도움말** 계획 변경

## 예제

### 기본 영향 분석

```bash
truthound lineage impact lineage.json raw_data
```

출력:
```
Impact Analysis: raw_data
=========================

Change to 'raw_data' affects 5 downstream nodes:

Impact Analysis for: Raw Data
Total affected nodes: 5
Maximum depth: 3
  critical: 1
  high: 1
  medium: 3

Affected nodes:
  [!!] cleaned_data (depth=1)
  [!] aggregated_data (depth=2)
  [!!] data_warehouse (depth=2)
  [!] analytics_table (depth=3)
  [!!!] dashboard_model (depth=3)
```

### 제한 심도 분석

직접 영향과 두 단계까지의 간접 영향만 분석합니다.

```bash
truthound lineage impact lineage.json raw_data --max-depth 2
```

출력:
```
Impact Analysis for: Raw Data
Total affected nodes: 3
Maximum depth: 2
  high: 1
  medium: 2

Affected nodes:
  [!!] cleaned_data (depth=1)
  [!] aggregated_data (depth=2)
  [!!] data_warehouse (depth=2)
```

### 파일로 저장

```bash
truthound lineage impact lineage.json raw_data -o impact_report.json
```

출력 파일(`impact_report.json`):
```json
{
  "source_node": "raw_data",
  "analysis_timestamp": "2024-01-15T10:30:00Z",
  "max_depth": -1,
  "summary": {
    "total_affected": 5,
    "critical_nodes": 3,
    "max_impact_level": 3
  },
  "impact_levels": {
    "1": [
      {
        "id": "cleaned_data",
        "type": "transformation",
        "name": "Cleaned Data",
        "critical": false,
        "path": ["raw_data", "cleaned_data"]
      }
    ],
    "2": [
      {
        "id": "aggregated_data",
        "type": "transformation",
        "name": "Aggregated Data",
        "critical": false,
        "path": ["raw_data", "cleaned_data", "aggregated_data"]
      },
      {
        "id": "data_warehouse",
        "type": "table",
        "name": "Data Warehouse",
        "critical": true,
        "path": ["raw_data", "cleaned_data", "data_warehouse"]
      }
    ],
    "3": [
      {
        "id": "analytics_table",
        "type": "table",
        "name": "Analytics Table",
        "critical": true,
        "path": ["raw_data", "cleaned_data", "aggregated_data", "analytics_table"]
      },
      {
        "id": "dashboard_report",
        "type": "report",
        "name": "Dashboard Report",
        "critical": true,
        "path": ["raw_data", "cleaned_data", "aggregated_data", "dashboard_report"]
      }
    ]
  },
  "recommendations": [
    "Review all 5 affected downstream nodes",
    "3 critical nodes require stakeholder notification",
    "Consider running validation after changes"
  ]
}
```

### 다중 노드 분석

순차적으로 실행하여 여러 노드에 대한 영향 분석:

```bash
# Analyze multiple sources
for node in raw_data external_api config_table; do
  truthound lineage impact lineage.json $node -o impact_${node}.json
done
```

## 영향 수준

| 수준 | 설명 | 위험 |
|-------|-------------|------|
| 1 | 직접 다운스트림(즉시 소비자) | 높음 |
| 2 | 두 단계 아래의 종속 항목 | 중간 |
| 3+ | 다운스트림 | 아래쪽 |

## 영향 수준 분류

영향 수준은 노드 유형과 거리를 기준으로 계산됩니다.

| 유형 | 기본 수준 | 이유 |
|------|---------------|--------|
| `model` | 중요 | ML 모델 종속성 |
| `source` | 높음 | 데이터 원본 |
| `table` | 높음 | 데이터베이스 테이블 |
| `external` | 높음 | 외부 시스템 통합 |
| `report` | 중간 | 출력 보고서 |
| `transformation` | 중간 | 중간 처리 |
| `validation` | 낮음 | 검증 체크포인트 |

**충격 레벨 마커:**

| 마커 | 수준 | 설명 |
|--------|-------|-------------|
| `[!!!]` | 중요 | 즉각적인 주의가 필요함 |
| `[!!]` | 높음 | 중요 한 영향 |
| `[!]` | 중간 | 보통 의 영향 |
| `[-]` | 낮음 | 작은 영향 |
| `[ ]` | None | 영향 없음 |

## 사용 사례

### 1. 사전 변경 분석

데이터 원본을 수정하기 전에:

```bash
# Check what will be affected
truthound lineage impact lineage.json source_to_change

# If impact is acceptable, proceed with changes
```

### 2. 사고 대응

데이터 원본에 문제가 있는 경우:

```bash
# Quickly identify affected downstream
truthound lineage impact lineage.json broken_source -o affected.json

# Notify stakeholders of affected critical nodes
```

### 3. 마이그레이션 계획

데이터 마이그레이션을 계획할 때:

```bash
# Analyze impact of each table to migrate
truthound lineage impact lineage.json legacy_table --max-depth 3
```

### 4. CI/CD 통합

```yaml
# GitHub Actions
- name: Analyze Change Impact
  run: |
    # Get changed files and analyze impact
    truthound lineage impact lineage.json $CHANGED_NODE -o impact.json

    # Check if critical nodes are affected
    CRITICAL=$(jq '.summary.critical_nodes' impact.json)
    if [ "$CRITICAL" -gt 0 ]; then
      echo "⚠️ $CRITICAL critical nodes affected"
      echo "Requires manual approval"
      exit 1
    fi
```

### 5. 문서

```bash
# Generate impact analysis for documentation
truthound lineage impact lineage.json core_data_source -o docs/impact_analysis.json
```

## 결과 해석 가이드

### 낮은 충격 (0-2의 마디)
- 표준 검토를 통해 안전하게 진행
- 다운스트림 효과 최소화

### 중간 충격 (3-5의 마디)
- 신중한 검토 필요
- 영향을 받는 팀에 대해 알아보기

### 높은 임팩트 (6+ 노드 또는 중요한 노드)
- 이해관계자 승인 필요
- 롤백 전략 계획
- 단계별 롤아웃을 고려

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류 (노드를 찾을 수 없습니다, 잘못된 파일, 또는 다른 오류) |

## 관련 명령

- [`lineage show`](show.md) - 계보 정보 표시
- [`lineage visualize`](visualize.md) - 시각화 생성

## 관련 문서

- [데이터 계보 개요](index.md)
- [CI/CD 연동](../../guides/ci-cd.md)
