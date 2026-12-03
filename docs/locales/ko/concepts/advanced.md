# 고급 기능(Phase 10)

이 문서는 Truthound의 10단계에 도입된 고급 기능(**ML 단위**, **데이터 계보 모듈** 및 **실시간 모듈**)을 설명합니다.

---

## 목차

1. [개요](#overview)
2. [ML 모듈](#ml-module)
   - [이상 탐지](#anomaly-detection)
   - [드리프트 감지](#drift-detection)
   - [규칙 학습](#rule-learning)
   - [모델 레지스트리](#model-registry)
3. [데이터 계보 모듈](#lineage-module)
   - [데이터 계보 그래프](#lineage-graph)
   - [데이터 계보 추적기](#lineage-tracker)
   - [영향 분석](#impact-analysis)
4. [실시간 모듈](#realtime-module)
   - [스트리밍 소스](#streaming-sources)
   - [증분 검증](#incremental-validation)
   - [상태 관리](#state-management)
   - [체크포인트](#checkpointing)
5. [CLI 명령](#cli-commands)
6. [API 레퍼런스](#api-reference)

---

## 개요 <span id="overview"></span>

Phase 10은 Truthound의 기능을 고급 데이터 품질 시나리오로 확장하는 세 가지 주요 모듈을 소개합니다.

| 모듈 | 목적 | 주요 특징 |
|--------|---------|--------------|
| **ML** | 머신 학습 기반 데이터 품질 | 변칙 탐지, 드리프트 감지, 규칙 학습 |
| **데이터 계보** | 데이터 흐름 추적 | 그래프 기반 계보, 영향 분석 |
| **실시간** | 스트리밍 검증 | 증분 유효성 검사, 체크포인트 |

---

## ML 모듈 <span id="ml-module"></span>

ML 모듈은 데이터 품질 검증을 위한 기계 학습 기능을 제공합니다.

### 이상 탐지 <span id="anomaly-detection"></span>

다양한 통계 및 ML 기반 방법을 사용하여 데이터의 이상 현상을 감지합니다.

> **참고**: 모든 ML 검출기는 훈련을 위해 `LazyFrame` 입력과 최소 10개의 샘플이 필요합니다.

```python
from truthound.ml import ZScoreAnomalyDetector, IsolationForestDetector, EnsembleAnomalyDetector
import polars as pl

# Sample data - use LazyFrame with at least 10 samples
df = pl.DataFrame({
    "value": [1.0, 2.0, 3.0, 2.5, 1.5, 2.8, 1.8, 2.2, 3.1, 2.9, 100.0],  # 100.0 is an anomaly
}).lazy()

# Import specific configs
from truthound.ml.anomaly_models.statistical import StatisticalConfig
from truthound.ml.anomaly_models.isolation_forest import IsolationForestConfig
from truthound.ml.anomaly_models.ensemble import EnsembleConfig, EnsembleStrategy

# Z-Score based detection (use StatisticalConfig)
zscore_detector = ZScoreAnomalyDetector(
    config=StatisticalConfig(z_threshold=3.0)
)
zscore_detector.fit(df)
result = zscore_detector.predict(df)
print(f"Anomalies found: {result.anomaly_count}")

# Isolation Forest (ML-based, use IsolationForestConfig)
iso_detector = IsolationForestDetector(
    config=IsolationForestConfig(contamination=0.1)
)
iso_detector.fit(df)
result = iso_detector.predict(df)

# Ensemble approach (use EnsembleConfig with EnsembleStrategy)
ensemble = EnsembleAnomalyDetector(
    detectors=[zscore_detector, iso_detector],
    config=EnsembleConfig(strategy=EnsembleStrategy.AVERAGE)
)
ensemble.fit(df)
result = ensemble.predict(df)
```

#### 사용 가능한 감지기

| 감지기 | 방법 | 권장 용도 |
|----------|--------|----------|
| `ZScoreAnomalyDetector` | Z 점수 | 정상적으로 분산된 데이터 |
| `IQRAnomalyDetector` | 사분위수 범위 | 치우친 분포 |
| `MADAnomalyDetector` | 중앙값 절대 편차 | 외부인에 강함 |
| `IsolationForestDetector` | 고립 숲 | 높은 차원의 데이터 |
| `EnsembleAnomalyDetector` | 투표 기반 앙상블 | 여러 개의 검출기 결합 |

### 드리프트 감지 <span id="drift-detection"></span>

기준선과 현재 데이터 세트 간의 분포 드리프트를 검색합니다.

> **참고**: 드리프트 감지기는 `LazyFrame` 입력과 최소 10개 샘플이 필요합니다.

```python
from truthound.ml import DistributionDriftDetector, FeatureDriftDetector
import polars as pl

# Baseline and current data - use LazyFrame
baseline = pl.DataFrame({"value": [1, 2, 3, 4, 5] * 20}).lazy()
current = pl.DataFrame({"value": [10, 11, 12, 13, 14] * 20}).lazy()  # Drifted!

# Import specific configs for drift detectors
from truthound.ml.drift_detection.distribution import DistributionDriftConfig
from truthound.ml.drift_detection.feature import FeatureDriftConfig

# Distribution drift detection (use DistributionDriftConfig)
detector = DistributionDriftDetector(
    config=DistributionDriftConfig(method="psi", threshold=0.05)
)
detector.fit(baseline)
result = detector.detect(baseline, current)  # Both reference and current required

if result.is_drifted:
    print(f"Drift detected! Score: {result.drift_score}")
    # Get drifted columns from column_scores
    drifted = [col for col, score in result.column_scores if score >= 0.5]
    print(f"Drifted columns: {drifted}")

# Feature-level drift detection (use FeatureDriftConfig)
feature_detector = FeatureDriftDetector(
    config=FeatureDriftConfig(threshold=0.05)
)
feature_detector.fit(baseline)
result = feature_detector.detect(baseline, current)
```

### 규칙 학습 <span id="rule-learning"></span>

데이터에서 유효성 검사 규칙을 자동으로 학습합니다.

```python
from truthound.ml import PatternRuleLearner, DataProfileRuleLearner, ConstraintMiner
from truthound.ml.rule_learning.profile_learner import ProfileLearnerConfig
from truthound.ml.rule_learning.pattern_learner import PatternLearnerConfig
from truthound.ml.rule_learning.constraint_miner import ConstraintMinerConfig
import polars as pl

df = pl.DataFrame({
    "email": ["user@example.com", "admin@test.org", "info@company.io"],
    "age": [25, 30, 35, 40, 45],
    "status": ["active", "active", "inactive", "active", "pending"],
})

# Pattern-based rule learning (use PatternLearnerConfig)
pattern_learner = PatternRuleLearner(
    config=PatternLearnerConfig(min_pattern_ratio=0.9)
)
pattern_learner.fit(df.lazy())
result = pattern_learner.predict(df.lazy())
for rule in result.rules:
    print(f"Rule: {rule.name}, Column: {rule.column}")

# Profile-based rule learning (use ProfileLearnerConfig)
profile_learner = DataProfileRuleLearner(
    config=ProfileLearnerConfig(strictness="medium")
)
profile_learner.fit(df.lazy())
result = profile_learner.predict(df.lazy())

# Constraint mining (use ConstraintMinerConfig)
miner = ConstraintMiner(
    config=ConstraintMinerConfig(discover_functional_deps=True)
)
miner.fit(df.lazy())
result = miner.predict(df.lazy())
```

### 모델 레지스트리 <span id="model-registry"></span>

ML 모델 수명주기 관리.

```python
from truthound.ml import ModelRegistry, ZScoreAnomalyDetector, ModelState

# Create registry
registry = ModelRegistry()

# Register a model
detector = ZScoreAnomalyDetector()
registry.register(detector)

# List all models
models = registry.list_all()
print(f"Registered models: {models}")

# Model lifecycle: CREATED -> TRAINED -> DEPLOYED
detector.fit(df)  # State changes to TRAINED
print(f"Model state: {detector.state}")  # ModelState.TRAINED
```

---

## 데이터 계보 모듈 <span id="lineage-module"></span>

계보 모듈은 데이터 계보 트래킹 및 영향 분석을 제공합니다.

### 데이터 계보 그래프 <span id="lineage-graph"></span>

데이터 흐름 그래프를 빌드하고 쿼리합니다.

```python
from truthound.lineage import LineageGraph, LineageNode, LineageEdge, NodeType, EdgeType

# Create a lineage graph
graph = LineageGraph()

# Add nodes
source = LineageNode(id="raw_data", name="Raw Data", node_type=NodeType.SOURCE)
transform = LineageNode(id="cleaned_data", name="Cleaned Data", node_type=NodeType.TRANSFORMATION)
target = LineageNode(id="analytics", name="Analytics Table", node_type=NodeType.TABLE)

graph.add_node(source)
graph.add_node(transform)
graph.add_node(target)

# Add edges (data flow) - no 'id' field required
graph.add_edge(LineageEdge(
    source="raw_data",
    target="cleaned_data",
    edge_type=EdgeType.TRANSFORMED_TO
))
graph.add_edge(LineageEdge(
    source="cleaned_data",
    target="analytics",
    edge_type=EdgeType.DERIVED_FROM
))

# Query lineage
upstream = graph.get_upstream("analytics")  # Returns list of LineageNode
downstream = graph.get_downstream("raw_data")
print(f"Upstream: {[n.id for n in upstream]}")
print(f"Downstream: {[n.id for n in downstream]}")

# Save and load graphs
graph.save("lineage.json")
loaded_graph = LineageGraph.load("lineage.json")

# Error handling for load()
# - Raises FileNotFoundError if file doesn't exist
# - Raises LineageError if file is empty or contains invalid JSON
```

#### 있음 NodeTypes

| NodeType | 설명 |
|----------|-------------|
| `SOURCE` | 원시 데이터 소스 |
| `TABLE` | 데이터베이스 테이블 |
| `FILE` | 파일 기반 데이터 |
| `STREAM` | 스트리밍 소스 |
| `TRANSFORMATION` | 데이터 변환 |
| `VALIDATION` | 검증 체크포인트 |
| `MODEL` | ML 모델 |
| `REPORT` | 출력 보고서 |
| `EXTERNAL` | 외부 시스템 |
| `VIRTUAL` | 가상/계산된 데이터 집합 |

#### 있음 EdgeTypes

| EdgeType | 설명 |
|----------|-------------|
| `DERIVED_FROM` | 데이터 파생 |
| `TRANSFORMED_TO` | 변환 |
| `VALIDATED_BY` | 검증 관계 |
| `USED_BY` | 사용 관계 |
| `JOINED_WITH` | 작업 참여 |
| `AGGREGATED_TO` | 집합 |
| `FILTERED_TO` | 필터 작동 |
| `DEPENDS_ON` | 일반적인 의존성 |

### 데이터 계보 추적기 <span id="lineage-tracker"></span>

각 작업 유형에 대한 전용 방법으로 데이터 작업을 추적합니다.

```python
from truthound.lineage import LineageTracker, OperationType
import polars as pl

# Create tracker
tracker = LineageTracker()

# Track a source
source_id = tracker.track_source(
    "sales_data.csv",
    source_type="file",  # file, table, stream, external
    location="/data/sales_data.csv",
    format="csv"
)

# Track transformations using dedicated methods
transform_id = tracker.track_transformation(
    "filtered_sales",
    sources=["sales_data.csv"],
    operation="filter",
)

# Track validation
validation_id = tracker.track_validation(
    "sales_validation",
    sources=["filtered_sales"],
    validators=["null", "range"],
)

# Track output
output_id = tracker.track_output(
    "sales_report",
    sources=["filtered_sales"],
    output_type="report",
)

# Get the lineage graph (use property, not method)
graph = tracker.graph
print(f"Nodes: {graph.node_count}, Edges: {graph.edge_count}")
```

#### 대안: 복잡한 작업을 위한 Context Manager

```python
with tracker.track("my_operation", OperationType.TRANSFORM) as ctx:
    # TrackingContext has sources and targets as lists
    # Use append() to add items (not add_source/add_target methods)
    ctx.sources.append("input_data")
    ctx.targets.append("output_data")
    # ... your transformation code ...
    print(f"Operation ID: {ctx.operation_id}")
    print(f"Sources: {ctx.sources}")
    print(f"Targets: {ctx.targets}")
```

### 영향 분석 <span id="impact-analysis"></span>

데이터 파이프라인의 변경 사항 영향을 분석합니다.

```python
from truthound.lineage import ImpactAnalyzer, LineageGraph

# Create analyzer with a lineage graph
graph = LineageGraph()
# ... add nodes and edges ...

analyzer = ImpactAnalyzer(graph)

# Analyze upstream impact (what feeds into this node?)
upstream_impact = analyzer.analyze_upstream("target_table")
print(f"Upstream nodes: {[n.id for n in upstream_impact.affected_nodes]}")

# Analyze downstream impact (what depends on this node?)
downstream_impact = analyzer.analyze_downstream("source_table")
print(f"Downstream nodes: {[n.id for n in downstream_impact.affected_nodes]}")

# Get impact severity
for node in downstream_impact.affected_nodes:
    print(f"Node: {node.id}, Severity: {node.impact_level}")
```

---

## 실시간 모듈 <span id="realtime-module"></span>

Realtime 모듈은 스트리밍 데이터 검증 기능을 제공합니다.

### 스트리밍 소스 <span id="streaming-sources"></span>

다양한 스트리밍 소스에 연결.

```python
from truthound.realtime import MockStreamingSource, StreamingConfig

# Create a mock source for testing
source = MockStreamingSource(n_records=1000)

# Connect and read batches
with source as s:
    batch = s.read_batch(max_records=100)
    print(f"Read {len(batch)} records")
```

#### 사용 가능한 소스

Truthound은 두 가지 스트리밍 아키텍처를 제공합니다.

**프로토콜 기반 어댑터** (비동기, `IStreamAdapter`) 구현:

| 어댑터 | 도서관 | 설정 |
|---------|---------|---------------|
| `KafkaAdapter` | aiokafka | `bootstrap_servers`, `topic`, `consumer_group` |
| `KinesisAdapter` | aiobotocore | `stream_name`, `region` |

**StreamingSource 본** (동기화, `StreamingSource` 기본 클래스 확장):

| 소스 | 설명 | 설정 |
|--------|-------------|---------------|
| `MockStreamingSource` | 생성된 데이터를 이용한 테스트 소스 | `n_records` |
| `ParquetSource` | Parquet 파일 스트리밍 | `path`, `batch_size` |
| `CSVSource` | CSV 파일 스트리밍 | `path`, `batch_size` |
| `PubSubSource` | 구글 클라우드 펍/서브 | `project_id`, `subscription_id` |

참고: Kafka와 Kinesis는 비동기 작업에서 프로토콜 기반 어댑터 아키텍처를 사용합니다. Pub/Sub는 동기 작업에서 StreamingSource 패턴을 사용합니다.

### 증분 검증 <span id="incremental-validation"></span>

상태 관리를 통해 데이터를 점진적으로 검증합니다.

```python
from truthound.realtime import IncrementalValidator, MemoryStateStore, StreamingConfig
import polars as pl

# Create state store
state_store = MemoryStateStore()

# Create incremental validator
validator = IncrementalValidator(
    state_store=state_store,
    track_duplicates=True,
    duplicate_columns=["id"],
)

# Validate batches
batch1 = pl.DataFrame({"id": [1, 2, 3], "value": [10, 20, 30]})
batch2 = pl.DataFrame({"id": [4, 5, 1], "value": [40, 50, 60]})  # id=1 is duplicate

result1 = validator.validate_batch(batch1)
print(f"Batch 1: {result1.record_count} records, {result1.issue_count} issues")

result2 = validator.validate_batch(batch2)
print(f"Batch 2: {result2.record_count} records, {result2.issue_count} issues")
```

### 상태 관리 <span id="state-management"></span>

일괄 처리에 걸쳐 유효성 검사를 유지합니다.

```python
from truthound.realtime import MemoryStateStore

# Create in-memory state store
store = MemoryStateStore()

# Save state
store.set("validation_stats", {"total_records": 1000, "total_issues": 5})

# Load state
stats = store.get("validation_stats")
print(f"Total records: {stats['total_records']}")

# List all keys
keys = store.keys()

# Delete state
store.delete("validation_stats")

# Clear all state
store.clear()
```

### 체크포인트 <span id="checkpointing"></span>

오류 허용오차를 위한 체크포인트을 만들고 복원합니다.

```python
from truthound.realtime import CheckpointManager, MemoryStateStore
import tempfile

# Create checkpoint manager
with tempfile.TemporaryDirectory() as tmpdir:
    manager = CheckpointManager(checkpoint_dir=tmpdir)
    state_store = MemoryStateStore()

    # Create a checkpoint
    checkpoint = manager.create_checkpoint(
        state=state_store,
        batch_count=10,
        total_records=1000,
        total_issues=5,
    )
    print(f"Created checkpoint: {checkpoint.checkpoint_id}")

    # List checkpoints
    checkpoints = manager.list_checkpoints()

    # Get latest checkpoint (method is get_latest, not get_latest_checkpoint)
    latest = manager.get_latest()

    # Get checkpoint by ID
    restored = manager.get_checkpoint(checkpoint.checkpoint_id)
    print(f"Restored batch_count: {restored.batch_count}")

    # Restore state from checkpoint
    new_state = MemoryStateStore()
    manager.restore(checkpoint.checkpoint_id, new_state)
```

---

## CLI 명령 <span id="cli-commands"></span>

### ML 명령

```bash
# Anomaly detection
truthound ml anomaly data.csv --method zscore
truthound ml anomaly data.csv --method isolation_forest --contamination 0.1
truthound ml anomaly data.csv --method iqr --columns "amount,price"
truthound ml anomaly data.csv --method mad --output anomalies.json --format json

# Drift detection
truthound ml drift baseline.csv current.csv --method distribution --threshold 0.1
truthound ml drift train.parquet prod.parquet --method feature --threshold 0.2
truthound ml drift old.csv new.csv --method multivariate --output drift_report.json

# Rule learning
truthound ml learn-rules data.csv --output rules.json
truthound ml learn-rules data.csv --strictness strict --min-confidence 0.95
```

### 계보 명령

```bash
# Show lineage graph
truthound lineage show lineage.json
truthound lineage show lineage.json --node my_table --direction upstream
truthound lineage show lineage.json --format dot > lineage.dot

# Impact analysis
truthound lineage impact lineage.json raw_data
truthound lineage impact lineage.json my_table --max-depth 3 --output impact.json

# Visualize lineage
truthound lineage visualize lineage.json -o graph.html
truthound lineage visualize lineage.json -o graph.html --renderer cytoscape --theme dark
truthound lineage visualize lineage.json -o graph.svg --renderer graphviz
truthound lineage visualize lineage.json -o graph.md --renderer mermaid
```

!!! note "지원 렌더러"
    - `d3`: 대화형 D3.js (HTML)
    - `cytoscape`: 사이토스케이프.js (HTML)
    - `graphviz`: 정적 그래프비즈 (SVG/PNG)
    - `mermaid`: 인어 다이어그램 (Markdown)

### 실시간 명령

!!! warning "체크포인트 vs 실시간 체크포인트"
    Truthound에는 두 가지 체크포인트 시스템이 있습니다.

    - **`truthound checkpoint`**: CI/CD 파이프라인용(YAML 구성 파일 기반)
    - **`truthound realtime checkpoint`**: 스트리밍 유효성 검사용(디렉토리 기반 상태 관리)

    이 두 명령은 완전히 다른 목적을 가지고 있으며 다른 옵션을 가지고 있습니다.

```bash
# Start streaming validation
truthound realtime validate mock --max-batches 10
truthound realtime validate mock --validators null,range --batch-size 500
truthound realtime validate kafka:my_topic --max-batches 100
truthound realtime validate kinesis:my_stream --batch-size 1000

# Monitor streaming metrics
truthound realtime monitor mock --interval 5 --duration 60
truthound realtime monitor kafka:my_topic --interval 10

# Manage streaming checkpoints (for fault tolerance in realtime validation)
# NOTE: This is different from `truthound checkpoint` which is for CI/CD!
truthound realtime checkpoint list --dir ./checkpoints
truthound realtime checkpoint show <checkpoint-id> --dir ./checkpoints
truthound realtime checkpoint delete <checkpoint-id> --dir ./checkpoints --force
```

!!! note "스트리밍 소스 형식"
    - `mock`: 테스트를 위한 모의 데이터 소스
    - `kafka:topic_name`: Kafka 주제 (아이오카프카 필요)
    - `kinesis:stream_name`: 운동성 스트림 (아이오보토코어 필요)

### 체크포인트 시스템 비교

| 명령 | 목적 | 키 옵션 | 설명 |
|---------|---------|-------------|-------------|
| `truthound checkpoint run` | CI/CD 파이프라인 | `--config` | YAML 설정 파일을 기반으로 유효성 검사 실행 |
| `truthound checkpoint list` | CI/CD 파이프라인 | `--config` | 설정 파일에서 체크포인트 목록 |
| `truthound checkpoint validate` | CI/CD 파이프라인 | `<config-file>` | 설정 파일 검사 |
| `truthound realtime checkpoint list` | 스트리밍 검증 | `--dir` | 스트리밍 상태 체크포인트 목록 |
| `truthound realtime checkpoint show` | 스트리밍 검증 | `--dir` | 특정 체크포인트 상세 정보 보기 |
| `truthound realtime checkpoint delete` | 스트리밍 검증 | `--dir`, `--force` | 체크포인트 삭제 |

**CI/CD 체크포인트 예제** ([문서/가이드/ci-cd.md](../guides/ci-cd.md))을 참조하십시오 :
```bash
# Run checkpoint with YAML config file
truthound checkpoint run daily_data_validation --config truthound.yaml
truthound checkpoint list --config truthound.yaml
```

**실시간 체크포인트 예제**:
```bash
# Manage streaming validation state
truthound realtime checkpoint list --dir ./streaming_checkpoints
```

---

## API 레퍼런스 <span id="api-reference"></span>

### ML 모듈

```python
from truthound.ml import (
    # Anomaly Detection
    AnomalyDetector,
    ZScoreAnomalyDetector,
    IQRAnomalyDetector,
    MADAnomalyDetector,
    IsolationForestDetector,
    EnsembleAnomalyDetector,

    # Drift Detection
    MLDriftDetector,
    DistributionDriftDetector,
    FeatureDriftDetector,

    # Rule Learning
    RuleLearner,
    PatternRuleLearner,
    DataProfileRuleLearner,
    ConstraintMiner,

    # Registry
    ModelRegistry,
    ModelType,
    ModelState,
)
```

### 데이터 계보 모듈

```python
from truthound.lineage import (
    # Core
    LineageGraph,
    LineageNode,
    LineageEdge,

    # Tracking
    LineageTracker,

    # Analysis
    ImpactAnalyzer,

    # Enums
    NodeType,
    EdgeType,
    OperationType,
)
```

### 실시간 모듈

```python
from truthound.realtime import (
    # Protocol-based Adapters (async)
    # from truthound.realtime.adapters import KafkaAdapter, KinesisAdapter

    # StreamingSource Pattern (sync)
    StreamingSource,
    MockStreamingSource,
    PubSubSource,  # Uses StreamingSource pattern

    # Validation
    StreamingValidator,
    IncrementalValidator,
    BatchResult,

    # State
    StateStore,
    MemoryStateStore,

    # Checkpointing
    CheckpointManager,

    # Configuration
    StreamingConfig,
    StreamingMode,
    WindowConfig,
    WindowType,
)
```

---

## 예제

### ML 파이프라인 완성

```python
import polars as pl
from truthound.ml import (
    ZScoreAnomalyDetector,
    DistributionDriftDetector,
    DataProfileRuleLearner,
    ModelRegistry,
)

# Load data as LazyFrame
train_df = pl.scan_csv("train.csv")
prod_df = pl.scan_csv("production.csv")

# 1. Train anomaly detector
detector = ZScoreAnomalyDetector(threshold=3.0)
detector.fit(train_df)

# 2. Check for drift
drift_detector = DistributionDriftDetector(method="psi")
drift_detector.fit(train_df)
drift_result = drift_detector.detect(train_df, prod_df)

if drift_result.is_drifted:
    print("Warning: Data drift detected!")

# 3. Learn rules (can use DataFrame)
learner = DataProfileRuleLearner()
rules = learner.learn(train_df.collect())

# 4. Detect anomalies in production
anomaly_result = detector.predict(prod_df)
print(f"Found {anomaly_result.anomaly_count} anomalies")
```

### 전체 계보 추적

```python
from truthound.lineage import LineageTracker, ImpactAnalyzer, OperationType
import polars as pl

# Initialize tracker
tracker = LineageTracker()

# Track ETL pipeline
source_id = tracker.track_source("raw_sales.csv", source_type="file")

# Track cleaning transformation
clean_id = tracker.track_transformation(
    "cleaned_sales",
    sources=["raw_sales.csv"],
    operation="filter",
)

# Track aggregation
agg_id = tracker.track_transformation(
    "sales_by_region",
    sources=["cleaned_sales"],
    operation="aggregate",
)

# Analyze impact
graph = tracker.graph
analyzer = ImpactAnalyzer(graph)

impact = analyzer.analyze_downstream("raw_sales.csv")
print(f"Changing raw_sales.csv affects {len(impact.affected_nodes)} downstream nodes")
```

### 완벽한 스트리밍 검증

```python
from truthound.realtime import (
    MockStreamingSource,
    IncrementalValidator,
    MemoryStateStore,
    CheckpointManager,
)
import tempfile

# Setup
state_store = MemoryStateStore()
validator = IncrementalValidator(
    state_store=state_store,
    track_duplicates=True,
    duplicate_columns=["id"],
)

with tempfile.TemporaryDirectory() as tmpdir:
    checkpoint_manager = CheckpointManager(checkpoint_dir=tmpdir)
    source = MockStreamingSource(n_records=1000)

    total_records = 0
    total_issues = 0
    batch_count = 0

    with source as s:
        while True:
            batch = s.read_batch(max_records=100)
            if len(batch) == 0:
                break

            result = validator.validate_batch(batch)
            total_records += result.record_count
            total_issues += result.issue_count
            batch_count += 1

            # Checkpoint every 5 batches
            if batch_count % 5 == 0:
                checkpoint_manager.create_checkpoint(
                    state=state_store,
                    batch_count=batch_count,
                    total_records=total_records,
                    total_issues=total_issues,
                )

    print(f"Processed {total_records} records with {total_issues} issues")
```

---

## 권장 사항

### ML 모듈

1. **항상 훈련 데이터에 적합**: 깔끔하고 대표적인 데이터에 대한 맞춤 탐지기
2. **견고성을 위해 앙상블 사용**: 정확도 향상을 위해 여러 개의 검출기를 결합
3. **모니터 드리프트를 지속적으로**: 운영에서 정기적인 드리프트 점검 설정
4. **모델 버전**: 레지스트리를 사용하여 모델 버전 추적

### 데이터 계보 모듈

1. **적절한 입도에서 추적**: 상세 수준과 처리 비용 간 균형
2. **의미있는 노드 ID 사용**: 계보 그래프를 읽을 수 있게 만들기
3. **정기적인 영향 분석**: 주요 변경 사항 전에, 영향 확인
4. **문서 변환**: 작업에 메타데이터 추가

### 실시간 모듈

1. **적절한 배치 크기 선택**: 지연 시간과 처리량 간 균형
2. **체크포인트를 자주 저장**: 실패로부터의 복구 활성화
3. **상태 저장소 크기 모니터링**: 큰 상태의 메모리 문제 방지
4. **역압을 취급하십시오**: 적절한 흐름 제어 구현
