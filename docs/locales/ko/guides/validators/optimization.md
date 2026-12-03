# 검증자 최적화

Truthound의 최적화 모듈은 대규모 데이터 세트에서 검증자 실행 성능을 극대화하는 도구를 제공합니다.

## 개요

최적화 모듈은 다음 영역을 다룹니다.

| 영역 | 모듈 | 주요 특징 |
|------|--------|--------------|
| **DAG 실행** | `orchestrator` | 의존성 기반 실행 순서, 병렬 실행 |
| **그래프 알고리즘** | `graph` | 사이클 감지, 위상 정렬, DFS |
| **지표 중복 제거** | `metrics` (VE-3)의 명세 | `SharedMetricStore`을 통한 교차 검증자 메트릭 캐싱 |
| **조건부 실행** | `base` (VE-4)에 대하여 | `SkipCondition`, 의존성 기반 스킵 로직 |
| **3단계 대체 경로** | `base` (VE-5)에 대하여 | 배치 → 검증기별 → 표현별 우아한 분해 |
| **공분산 계산** | `covariance` | 증분 공분산, 우드버리 갱신 |
| **지리학** | `geo` | 벡터화된 하베르신, 공간 색인 |
| **통합 최적화** | `aggregation` | 지연 집계, 스트리밍 조인 |
| **프로파일링** | `profiling` | 실행 시간, 메모리, 처리량 측정 |

## DAG 기반 실행 오케스트레이션

`ValidatorDAG`은 검증자 간의 종속성을 관리하고 최적의 실행 순서를 결정합니다.

### 기본 사용법

```python
from truthound.validators.optimization import (
    ValidatorDAG,
    ExecutionPlan,
    ParallelExecutionStrategy,
)

# Create DAG
dag = ValidatorDAG()

# Add validators
dag.add_validators([
    NullValidator(),
    DuplicateValidator(),
    RangeValidator(),
])

# Build execution plan
plan = dag.build_execution_plan()

# Execute with parallel strategy
strategy = ParallelExecutionStrategy(max_workers=4)
results = plan.execute(lf, strategy)
```

### 실행 단계 (ValidatorPhase)

검증기는 자동으로 실행 단계에 할당됩니다.

| 단계 | 설명 | 중요도 |
|-------|-------------|----------|
| `SCHEMA` | 스키마 유효성 검사(열 존재, 유형) | 1 |
| `COMPLETENESS` | null 검사, 누락된 값 | 2 |
| `UNIQUENESS` | 중복 감지, 키 검증 | 3 |
| `FORMAT` | 패턴 매칭, 형식 검증 | 4 |
| `RANGE` | 값 범위, 분포 검사 | 5 |
| `STATISTICAL` | 통계, 이상치 | 6 |
| `CROSS_TABLE` | 다중 테이블 검증 | 7 |
| `CUSTOM` | 사용자 정의 | 8 |

### ValidatorNode

DAG에 검증기를 추가할 때 메타데이터를 지정할 수 있습니다.

```python
from truthound.validators.optimization import ValidatorNode, ValidatorPhase

node = dag.add_validator(
    validator=MyValidator(),
    dependencies={"null_validator"},  # Explicit dependencies
    provides={"completeness"},         # Provided capabilities
    phase=ValidatorPhase.STATISTICAL,  # Execution phase
    priority=50,                       # Priority within phase (lower = earlier)
    estimated_cost=2.5,                # Estimated cost (for adaptive scheduling)
)
```

### 실행 전략

#### SequentialExecutionStrategy

검증자를 순차적으로 실행:

```python
from truthound.validators.optimization import SequentialExecutionStrategy

strategy = SequentialExecutionStrategy()
result = plan.execute(lf, strategy)
```

#### ParallelExecutionStrategy

`ThreadPoolExecutor`을 사용한 병렬 실행:

```python
from truthound.validators.optimization import ParallelExecutionStrategy

strategy = ParallelExecutionStrategy(max_workers=8)
result = plan.execute(lf, strategy)
```

**매개 변수:**

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `max_workers` | `int \| None` | `None` | 최대 작업자 수. None이면 `min(32, cpu_count + 4)`를 사용합니다. |

#### AdaptiveExecutionStrategy

레벨당 검증자 수를 기준으로 순차/평행 전략을 동적으로 선택합니다.

```python
from truthound.validators.optimization import AdaptiveExecutionStrategy

strategy = AdaptiveExecutionStrategy(
    parallel_threshold=3,  # Use parallel when 3 or more validators
    max_workers=4,
)
result = plan.execute(lf, strategy)
```

### ExecutionResult

실행 결과는 다양한 메트릭을 제공합니다:

```python
result = plan.execute(lf, strategy)

# Basic metrics
print(f"Total duration: {result.total_duration_ms}ms")
print(f"Total validators: {result.total_validators}")
print(f"Success: {result.success_count}")
print(f"Failure: {result.failure_count}")
print(f"Total issues: {len(result.all_issues)}")

# Detailed metrics
metrics = result.get_metrics()
# {
#     "total_duration_ms": 150.5,
#     "total_validators": 10,
#     "total_issues": 25,
#     "success_count": 8,
#     "failure_count": 2,
#     "levels": 4,
#     "strategy": "parallel",
#     "parallelism_factor": 2.5,  # Sequential time / actual time
# }
```

### 편의 함수

```python
from truthound.validators.optimization import (
    create_execution_plan,
    execute_validators,
)

# Create execution plan
plan = create_execution_plan(
    validators=[v1, v2, v3],
    dependencies={"v2": {"v1"}},  # v2 depends on v1
)

# Execute at once
result = execute_validators(
    validators=[v1, v2, v3],
    lf=df.lazy(),
    strategy=ParallelExecutionStrategy(max_workers=4),
)
```

## 지표 중복 제거 (VE-3)

여러 검증자가 동일한 계산 메트릭(e.g., `null_count`(`email`))을 요구하는 경우, `SharedMetricStore`은 각 메트릭이 세션당 정확히 한 번 계산되도록 합니다.

### 아키텍처

```
ExpressionBatchExecutor._precompute_shared_metrics()
├── Collects MetricKey lists from all validators via get_required_metrics()
├── Deduplicates into unique MetricKey set
├── Builds single lf.select([expr1, expr2, ...]).collect()
└── Stores results in SharedMetricStore
```

### 지표 간 의존성 선언

```python
from truthound.validators.base import Validator
from truthound.validators.metrics import MetricKey, CommonMetrics

class MyValidator(Validator):
    def get_required_metrics(self, columns: list[str]) -> list[MetricKey]:
        keys = []
        for col in columns:
            key, _ = CommonMetrics.null_count(col)
            keys.append(key)
            key, _ = CommonMetrics.row_count()
            keys.append(key)
        return keys

    def validate_with_metrics(self, lf, metric_store):
        for col in self._get_target_columns(lf):
            key, _ = CommonMetrics.null_count(col)
            null_count = metric_store.get(key)
            # Use cached value instead of recomputing
```

### 사용 가능한 공통 메트릭

| 지표 | 범위 | 표현 |
|--------|-------|------------|
| `row_count()` | 표 | `pl.len()` |
| `null_count(col)` | 열 | `pl.col(col).is_null().sum()` |
| `non_null_count(col)` | 열 | `pl.col(col).is_not_null().sum()` |
| `n_unique(col)` | 열 | `pl.col(col).n_unique()` |
| `mean(col)` | 열 | `pl.col(col).mean()` |
| `std(col)` | 열 | `pl.col(col).std()` |
| `min(col)` | 열 | `pl.col(col).min()` |
| `max(col)` | 열 | `pl.col(col).max()` |
| `sum(col)` | 열 | `pl.col(col).sum()` |
| `quantile(col, q)` | 열 | `pl.col(col).quantile(q)` |
| `median(col)` | 열 | `pl.col(col).median()` |

### SharedMetricStore API

```python
from truthound.validators.metrics import SharedMetricStore, MetricKey

store = SharedMetricStore()

# Basic operations
store.put(key, value)
value = store.get(key)             # Returns None if missing
value = store.get_or_compute(key, compute_fn)

# Bulk operations
store.put_many({key1: val1, key2: val2})
results = store.get_many([key1, key2])
missing = store.missing_keys([key1, key2, key3])

# Statistics
stats = store.stats  # MetricStoreStats(hits, misses, size)
```

## SkipCondition을 통한 조건부 실행 (VE-4)

Validator는 이전 validator 결과를 기반으로 건너뛸 조건을 선언할 수 있습니다. 이는 업스트림 validator가 이미 치명적인 문제를 감지한 경우 중복 작업을 제거합니다.

### 우선 순위 계층

검증기는 실행 주문의 우선 순위 수준으로 그룹화됩니다.

| 우선 순위 범위 | 분류 | 예제 |
|----------------|----------|----------|
| 10–30 | 스키마 | ColumnExistsValidator, ColumnTypeValidator |
| 50 | 완전성 | NullValidator, NotNullValidator |
| 60 | 고유성 | UniqueValidator, DuplicateValidator |
| 70–80 | 분포 | RangeValidator, BetweenValidator |
| 90 | 참조 | ForeignKeyValidator |

### Skip 조건 선언

```python
from truthound.validators.base import Validator, SkipCondition

class DistributionValidator(Validator):
    dependencies = {"schema_check", "null_check"}
    priority = 75

    def get_skip_conditions(self) -> list[SkipCondition]:
        return [
            # Skip if schema validation failed entirely
            SkipCondition(depends_on="schema_check", skip_when="failed"),
            # Skip if null check found critical-level nulls
            SkipCondition(depends_on="null_check", skip_when="critical"),
        ]
```

### 3단계 의존성 해결

1. **의존성 상태 확인**: 어떤 `dependencies` 검증기가 실패/TIMEOUT/SKIPPED → 스킵을 종료한 경우.
2. **SkipCondition 평가**: 각 조건은 이전 `ValidatorExecutionResult`에 대해 평가됩니다.
3. **열 컨텍스트 필터링**: `_filter_columns_by_context()`은 업스트림 결과를 기준으로 대상 열을 좁힙니다.

## 3- 계층 표현식 폴백 (VE-5)

`ExpressionBatchExecutor`은 결과 수집을 극대화하기 위해 점진적인 폴백을 구현합니다.

```
Tier 1: Batch all validators → single lf.select([...]).collect()
        │ ComputeError / SchemaError
        ▼
Tier 2: Per-validator execution → individual collect() per validator
        │ failure on specific validator
        ▼
Tier 3: Per-expression execution → individual collect() per expression
        partial_failure_mode controls behavior:
          "collect" → gather partial results, continue
          "skip"    → discard failing expressions
          "raise"   → re-raise the exception
```

---

## 그래프 횡단 알고리즘

계층 및 관계 데이터 유효성 검사를 위한 최적화된 그래프 알고리즘.

### IterativeDFS

반복 제한을 피하기 위해 반복적 깊이 우선 탐색:

```python
from truthound.validators.optimization import IterativeDFS

adjacency = {
    "A": ["B", "C"],
    "B": ["D"],
    "C": ["D"],
    "D": [],
}

dfs = IterativeDFS(adjacency)

# Preorder traversal
for node in dfs.traverse(start="A", order="preorder"):
    print(node)  # A, B, D, C

# Find path
path = dfs.find_path("A", "D")  # ["A", "B", "D"]

# Compute depths
depths = dfs.compute_depths(roots=["A"])  # {"A": 0, "B": 1, "C": 1, "D": 2}
```

### TarjanSCC

O(V+E) 사이클 감지를 위한 Tarjan의 강력한 연결 구성 요소 알고리즘:

```python
from truthound.validators.optimization import TarjanSCC, CycleInfo

adjacency = {
    "A": ["B"],
    "B": ["C"],
    "C": ["A", "D"],  # A-B-C cycle
    "D": ["D"],       # Self-loop
}

tarjan = TarjanSCC(adjacency)

# Find all SCCs
sccs = tarjan.find_sccs()
# [["A", "C", "B"], ["D"]]  # SCCs with size > 1 are cycles

# Get cycle info
cycles = tarjan.find_cycles()
for cycle in cycles:
    print(f"Cycle: {cycle.nodes}")
    print(f"Length: {cycle.length}")
    print(f"Self-loop: {cycle.is_self_loop}")
```

### TopologicalSort

Kahn 알고리즘을 사용한 위상 정렬:

```python
from truthound.validators.optimization import TopologicalSort

dependencies = {
    "task_a": ["task_b", "task_c"],  # a before b, c
    "task_b": ["task_d"],
    "task_c": ["task_d"],
    "task_d": [],
}

sorter = TopologicalSort(dependencies)

# Perform sort
try:
    order = sorter.sort()  # ["task_a", "task_b", "task_c", "task_d"]
except ValueError:
    print("Cycle exists")

# Check for cycles
if sorter.has_cycles():
    print("Cycle detected")
```

### GraphTraversalMixin

검증기의 그래프 연산용 믹스인:

```python
from truthound.validators.optimization import GraphTraversalMixin

class HierarchyValidator(BaseValidator, GraphTraversalMixin):
    def validate(self, df):
        # Build adjacency list
        adj = self.build_adjacency_list(
            df,
            id_column="id",
            parent_column="parent_id",
            cache_key="my_hierarchy",  # Caching key
        )

        # Find all cycles
        cycles = self.find_all_cycles(adj)

        # Find hierarchy cycles (parent-child relationships)
        child_to_parent = self.build_child_to_parent(df, "id", "parent_id")
        hierarchy_cycles = self.find_hierarchy_cycles(
            child_to_parent,
            max_depth=1000,
        )

        # Compute node depths
        depths = self.compute_node_depths(adj, roots=["root"])

        # Topological sort
        sorted_nodes = self.topological_sort(adj)

        # Clear cache
        self.clear_adjacency_cache()
```

## 공분산 계산 최적화

Mahalanobis distance와 같은 다변량 방법에 대한 효율적인 공분산 계산

### IncrementalCovariance

Welford의 온라인 알고리즘을 사용한 증분 공분 :

```python
from truthound.validators.optimization import IncrementalCovariance

# Incremental covariance for 10 features
cov = IncrementalCovariance(n_features=10)

# Update with streaming data
for batch in data_stream:
    cov.update_batch(batch)  # Batch update

# Single sample update
cov.update(sample)

# Get results
result = cov.get_result(regularization=1e-6)
print(result.mean)       # Mean vector
print(result.covariance) # Covariance matrix
print(result.n_samples)  # Sample count
```

### WoodburyCovariance

효율적인 계수 k 갱신을 위한 우드버리 행렬 항등식

```python
from truthound.validators.optimization import WoodburyCovariance

# Create from data
cov = WoodburyCovariance.from_data(
    training_data,
    regularization=1e-6,
)

# Efficient sample add/remove
cov.add_sample(new_sample)
cov.remove_sample(old_sample)

# Compute Mahalanobis distance
distance = cov.mahalanobis(query_point)
distances = cov.mahalanobis_batch(query_points)
```

### RobustCovarianceEstimator

이상값에 대한 MCD(Minimum Covariance Determinant) 추정:

```python
from truthound.validators.optimization import RobustCovarianceEstimator

estimator = RobustCovarianceEstimator(
    contamination=0.1,    # Expected outlier ratio
    n_subsamples=10,      # Number of subsamples
    subsample_size=500,   # Each subsample size
    random_state=42,
)

result = estimator.fit(large_data)
# result.is_robust = True
```

### BatchCovarianceMixin

검증자의 배치 공분산 계산용 믹스인:

```python
from truthound.validators.optimization import BatchCovarianceMixin

class MahalanobisValidator(BaseValidator, BatchCovarianceMixin):
    def validate(self, data):
        # Automatically select optimal method
        result = self.compute_covariance_auto(
            data,
            use_robust=True,
        )

        # Compute Mahalanobis distances
        distances = self.compute_mahalanobis_distances(data, result)

        # Create Woodbury covariance (for efficient updates)
        woodbury = self.create_woodbury_covariance(data)
```

**설정 속성:**

| 속성 | 기본값 | 설명 |
|-----------|---------|-------------|
| `_batch_size` | 10000 | 증분 처리를 위한 배치 크기 |
| `_robust_threshold` | 5000 | 위의 서브샘플링된 강력한 추정값 사용 |
| `_regularization` | 1e-6 | 정규화 매개 변수 |

## 지리적 운영 최적화

거리 및 다각형 검증 성능 향상을 위한 벡터화된 지리 공간 계산.

### VectorizedGeoMixin

```python
from truthound.validators.optimization import (
    VectorizedGeoMixin,
    DistanceUnit,
    BoundingBox,
)

class GeoValidator(BaseValidator, VectorizedGeoMixin):
    def validate(self, coords):
        lats = coords[:, 0]
        lons = coords[:, 1]

        # Vectorized Haversine distance
        distances = self.haversine_vectorized(
            lat1=lats,
            lon1=lons,
            lat2=target_lat,
            lon2=target_lon,
            unit=DistanceUnit.KILOMETERS,
        )

        # Pairwise distance matrix
        dist_matrix = self.pairwise_distances(
            lats1, lons1, lats2, lons2,
            unit=DistanceUnit.METERS,
        )

        # Memory-efficient chunked computation
        for start, end, chunk in self.pairwise_distances_chunked(
            lats1, lons1, lats2, lons2,
            chunk_size=50000,
        ):
            process_chunk(chunk)

        # Find nearest point
        idx, dist = self.nearest_point(
            query_lat, query_lon, lats, lons,
        )

        # k-nearest neighbors
        indices, distances = self.k_nearest_points(
            query_lat, query_lon, lats, lons, k=5,
        )

        # Find points within radius
        indices, distances = self.points_within_radius(
            center_lat, center_lon, lats, lons,
            radius=100,
            unit=DistanceUnit.KILOMETERS,
        )

        # Bearing calculation
        bearings = self.bearing_vectorized(lat1, lon1, lat2, lon2)

        # Destination point calculation
        dest_lat, dest_lon = self.destination_point(
            lat, lon,
            bearing=45,
            distance=100,
            unit=DistanceUnit.KILOMETERS,
        )

        # Create bounding box
        bbox = self.create_bounding_box(
            center_lat, center_lon,
            radius=50,
            unit=DistanceUnit.KILOMETERS,
        )

        # Filter by bounding box
        mask, filtered_lats, filtered_lons = self.filter_by_bounding_box(
            lats, lons, bbox,
        )

        # Coordinate validation
        valid_mask = self.validate_coordinates(lats, lons)
```

### DistanceUnit

지원된 거리 단위:

| 단위 | 지구 반경 |
|------|--------------|
| `METERS` | 6,371,000 m |
| `KILOMETERS` | 6,371km 떨어짐 |
| `MILES` | 3,958.8마일 |
| `NAUTICAL_MILES` | 3,440.1 나노미터 |

### SpatialIndexMixin

BallTree을 사용한 효율적인 공간 쿼리:

```python
from truthound.validators.optimization import SpatialIndexMixin

class IndexedGeoValidator(BaseValidator, SpatialIndexMixin):
    def setup(self, reference_coords):
        # Build spatial index
        self.build_spatial_index(
            lats=reference_coords[:, 0],
            lons=reference_coords[:, 1],
            leaf_size=40,
        )

    def validate(self, query_coords):
        # Query within radius
        results = self.query_radius(
            query_lats=query_coords[:, 0],
            query_lons=query_coords[:, 1],
            radius_km=10,
        )

        # k-nearest neighbor query
        distances_km, indices = self.query_nearest(
            query_lats=query_coords[:, 0],
            query_lons=query_coords[:, 1],
            k=5,
        )

        # Clear index
        self.clear_spatial_index()
```

## 통합 최적화

메모리 효율적인 집계 작업에 대한 Polars' 게으른 평가를 활용합니다.

### LazyAggregationMixin

```python
from truthound.validators.optimization import LazyAggregationMixin
import polars as pl

class CrossTableValidator(BaseValidator, LazyAggregationMixin):
    def validate(self, orders, order_items):
        # Lazy aggregation
        result = self.aggregate_lazy(
            lf=order_items.lazy(),
            group_by=["order_id"],
            agg_exprs=[
                pl.col("quantity").sum().alias("total_qty"),
                pl.col("price").sum().alias("total_price"),
            ],
            cache_key="order_totals",  # Caching
        )

        # Join and aggregate in one operation
        result = self.aggregate_with_join(
            left=orders.lazy(),
            right=order_items.lazy(),
            left_on="order_id",
            right_on="order_id",
            agg_exprs=[pl.col("quantity").sum()],
            how="left",
        )

        # Streaming join for large tables
        result = self.streaming_aggregate_join(
            left=orders.lazy(),
            right=order_items.lazy(),
            join_key="order_id",
            agg_exprs=[pl.col("quantity").sum()],
            slice_size=100000,
        )

        # Compare aggregate values
        mismatches = self.compare_aggregates(
            source=orders,
            aggregated=result,
            key_column="order_id",
            source_column="expected_total",
            agg_column="total_qty",
            tolerance=0.01,
        )

        # Incremental aggregation
        updated = self.incremental_aggregate(
            existing=previous_result,
            new_data=new_items.lazy(),
            group_by="order_id",
            sum_columns=["quantity", "price"],
            count_column="item_count",
        )

        # Window aggregation
        with_windows = self.window_aggregate(
            lf=order_items.lazy(),
            partition_by=["order_id"],
            agg_exprs=[
                pl.col("quantity").sum().alias("order_total"),
                pl.col("price").mean().alias("order_avg_price"),
            ],
        )

        # Semi-join filter
        filtered = self.semi_join_filter(
            main=orders.lazy(),
            filter_by=active_orders.lazy(),
            on="order_id",
            anti=False,  # True for anti-join
        )

        # Multi-table aggregation
        result = self.multi_table_aggregate(
            tables={
                "orders": orders.lazy(),
                "items": order_items.lazy(),
                "products": products.lazy(),
            },
            joins=[
                ("orders", "items", ["order_id"]),
                ("items", "products", ["product_id"]),
            ],
            final_agg=[
                pl.col("quantity").sum(),
                pl.col("unit_price").mean(),
            ],
            final_group_by="category",
        )

        # Clear cache
        self.clear_aggregation_cache()
```

### AggregationExpressionBuilder

집합 표현식을 만들기 위한 유창한 인터페이스:

```python
from truthound.validators.optimization import AggregationExpressionBuilder

builder = AggregationExpressionBuilder()

exprs = (
    builder
    .sum("quantity", alias="total_qty")
    .mean("price", alias="avg_price")
    .min("created_at", alias="first_order")
    .max("created_at", alias="last_order")
    .std("price", alias="price_std")
    .count(alias="order_count")
    .n_unique("customer_id", alias="unique_customers")
    .first("status")
    .last("updated_at")
    .custom(pl.col("discount").filter(pl.col("discount") > 0).mean())
    .build()
)

# Usage
result = lf.group_by("category").agg(exprs)
```

## 검증기 프로파일링

검증자 실행 성과를 측정하고 분석합니다.

### ProfilerConfig

프로파일러 설정:

```python
from truthound.validators.optimization import (
    ProfilerConfig,
    ProfilerMode,
)

# Basic configuration (timing only)
config = ProfilerConfig.basic()

# Standard configuration (timing + memory)
config = ProfilerConfig()  # Default

# Detailed configuration (with snapshots)
config = ProfilerConfig.detailed()

# Diagnostic configuration (maximum detail)
config = ProfilerConfig.diagnostic()

# Custom configuration
config = ProfilerConfig(
    mode=ProfilerMode.STANDARD,
    track_memory=True,
    track_gc=True,
    track_throughput=True,
    record_snapshots=False,
    max_snapshots=1000,
    memory_warning_mb=100,
    memory_critical_mb=500,
)
```

### ValidatorProfiler

```python
from truthound.validators.optimization import (
    ValidatorProfiler,
    ProfilerConfig,
)

# Create profiler
profiler = ValidatorProfiler(config=ProfilerConfig.detailed())

# Start session
profiler.start_session("validation_run_1", attributes={"env": "prod"})

# Profile validators
for validator in validators:
    with profiler.profile(validator, rows_processed=100000) as ctx:
        issues = validator.validate(lf)
        ctx.set_issue_count(len(issues))
        ctx.add_attribute("columns", ["a", "b", "c"])

# End session
session = profiler.end_session()

# Analyze results
print(session.summary())
print(session.to_json())

# Slowest validators
slowest = profiler.get_slowest_validators(n=10)
# [("SlowValidator", 150.5), ("AnotherValidator", 100.2), ...]

# Memory-intensive validators
memory_heavy = profiler.get_memory_intensive_validators(n=10)

# Overall summary
summary = profiler.summary()
# {
#     "total_validators": 15,
#     "total_executions": 150,
#     "total_issues": 2500,
#     "total_time_ms": 5000.5,
#     "completed_sessions": 3,
#     "current_session_active": False,
#     "memory_tracking_available": True,
# }
```

### 편의 함수

```python
from truthound.validators.optimization import (
    profile_validator,
    profiled,
    get_default_profiler,
)

# Context manager
with profile_validator(my_validator, rows_processed=10000) as ctx:
    issues = my_validator.validate(lf)
    ctx.set_issue_count(len(issues))

print(ctx.metrics.timing.mean_ms)

# Decorator
class MyValidator(Validator):
    @profiled(track_issues=True)
    def validate(self, lf):
        return [issue1, issue2]

# Global profiler
profiler = get_default_profiler()
```

### ValidatorMetrics

수집된 메트릭:

```python
metrics = profiler.get_metrics("MyValidator")

# Timing metrics
print(metrics.timing.mean_ms)    # Mean execution time
print(metrics.timing.median_ms)  # Median
print(metrics.timing.p95_ms)     # 95th percentile
print(metrics.timing.p99_ms)     # 99th percentile
print(metrics.timing.std_ms)     # Standard deviation

# Memory metrics
print(metrics.memory.mean_peak_mb)       # Mean peak memory
print(metrics.memory.max_peak_mb)        # Maximum peak memory
print(metrics.memory.total_gc_collections)  # GC collection count

# Throughput metrics
print(metrics.throughput.mean_rows_per_sec)  # Rows per second
print(metrics.throughput.total_rows)         # Total rows processed

# Issue metrics
print(metrics.total_issues)  # Total issues found
print(metrics.mean_issues)   # Mean issues
print(metrics.error_counts)  # Error counts
```

### ProfilingReport

보고서 생성:

```python
from truthound.validators.optimization import ProfilingReport

report = ProfilingReport(profiler)

# Text summary
print(report.text_summary())
# ============================================================
# VALIDATOR PROFILING REPORT
# ============================================================
# Total Validators: 15
# Total Executions: 150
# Total Issues Found: 2500
# Total Time: 5000.50ms
#
# ------------------------------------------------------------
# TOP 10 SLOWEST VALIDATORS (by mean execution time)
# ------------------------------------------------------------
#  1. SlowValidator: 150.50ms
#  2. AnotherValidator: 100.20ms
# ...

# HTML report
html = report.html_report()
with open("profile_report.html", "w") as f:
    f.write(html)

# Prometheus format export
prometheus_metrics = profiler.to_prometheus()
# # HELP validator_execution_duration_ms Validator execution duration
# # TYPE validator_execution_duration_ms gauge
# validator_execution_duration_ms_mean{validator="MyValidator",category="completeness"} 150.500
# ...
```

## 통합 예제

모든 최적화 기능을 함께 사용하는 예:

```python
import polars as pl
from truthound.validators.optimization import (
    # DAG orchestration
    ValidatorDAG,
    ParallelExecutionStrategy,
    # Profiling
    ValidatorProfiler,
    ProfilerConfig,
    # Mixins
    GraphTraversalMixin,
    BatchCovarianceMixin,
    VectorizedGeoMixin,
    LazyAggregationMixin,
)
from truthound.validators import NullValidator, RangeValidator


# Define custom validator
class OptimizedHierarchyValidator(
    BaseValidator,
    GraphTraversalMixin,
    BatchCovarianceMixin,
):
    def validate(self, df):
        # Graph cycle detection
        adj = self.build_adjacency_list(df, "id", "parent_id")
        cycles = self.find_all_cycles(adj)

        # Covariance for outlier detection
        numeric_data = df.select(pl.col(pl.Float64)).to_numpy()
        cov_result = self.compute_covariance_auto(numeric_data, use_robust=True)
        distances = self.compute_mahalanobis_distances(numeric_data, cov_result)

        return []


# Configure profiler
profiler = ValidatorProfiler(config=ProfilerConfig.detailed())
profiler.start_session("optimized_validation")

# Build DAG
dag = ValidatorDAG()
dag.add_validators([
    NullValidator(),
    RangeValidator(min_value=0),
    OptimizedHierarchyValidator(),
])

# Create and execute plan
plan = dag.build_execution_plan()
print(plan.get_summary())

# Parallel execution
strategy = ParallelExecutionStrategy(max_workers=4)

df = pl.DataFrame({"id": [1, 2, 3], "parent_id": [None, 1, 2], "value": [10, 20, 30]})

with profiler.profile(plan, rows_processed=len(df)) as ctx:
    result = plan.execute(df.lazy(), strategy)
    ctx.set_issue_count(len(result.all_issues))

# End session and report
session = profiler.end_session()
print(session.to_json())
```

## API 레퍼런스

### Orchestrator 모듈입니다

| 수업/기능 | 설명 |
|----------------|-------------|
| `ValidatorDAG` | 검증기 종속성 DAG |
| `ValidatorNode` | 검증기 노드 래퍼 |
| `ValidatorPhase` | 실행 단계 enum |
| `ExecutionPlan` | 실행 계획 |
| `ExecutionLevel` | 병렬로 실행할 수 있는 검증기 그룹 |
| `ExecutionResult` | 실행 결과 |
| `ExecutionStrategy` | 실행 전략 추상 클래스 |
| `SequentialExecutionStrategy` | 순차 실행 전략 |
| `ParallelExecutionStrategy` | 병렬 실행 전략 |
| `AdaptiveExecutionStrategy` | 적응형 실행 전략 |
| `create_execution_plan()` | 실행계획 작성을 위한 편의기능 |
| `execute_validators()` | 검증기 실행을 위한 편의 기능 |

### graph 모듈

| 수업/기능 | 설명 |
|----------------|-------------|
| `IterativeDFS` | 반복 방식의 깊이 우선 탐색 |
| `TarjanSCC` | 타잔 SCC 알고리즘 |
| `TopologicalSort` | 토폴로지 정렬 |
| `GraphTraversalMixin` | 그래프 트래버설 믹스인 |
| `CycleInfo` | 사이클 정보 dataclass |
| `NodeState` | 노드 상태 enum |

### covariance 모듈

| 수업/기능 | 설명 |
|----------------|-------------|
| `IncrementalCovariance` | 웰포드의 증가 공분산 |
| `WoodburyCovariance` | Woodbury 업데이트 공분산 |
| `RobustCovarianceEstimator` | MCD 기반 강력한 추정 |
| `BatchCovarianceMixin` | 배치 공분산 믹스인 |
| `CovarianceResult` | 공분산 결과 데이터 클래스 |

### Geo 단위

| 수업/기능 | 설명 |
|----------------|-------------|
| `VectorizedGeoMixin` | 벡터화된 지리적 작업 믹스인 |
| `SpatialIndexMixin` | 공간 색인 mixin |
| `DistanceUnit` | 거리 단위 열거 |
| `BoundingBox` | 경계 상자 데이터 클래스 |

### 통합 모듈

| 수업/기능 | 설명 |
|----------------|-------------|
| `LazyAggregationMixin` | 게으른 집합 mixin |
| `AggregationExpressionBuilder` | 집합 표현식 빌더 |
| `AggregationResult` | 집계 결과 데이터 클래스 |
| `JoinStrategy` | 전략 구성 참여 |

### 프로파일링 모듈

| 수업/기능 | 설명 |
|----------------|-------------|
| `ValidatorProfiler` | 주 프로파일러 클래스 |
| `ProfilerConfig` | 프로파일러 구성 |
| `ProfilerMode` | 프로파일러 모드 열거 |
| `ValidatorMetrics` | 검증기 측정 항목 |
| `TimingMetrics` | 타이밍 측정 |
| `MemoryMetrics` | 메모리 측정 항목 |
| `ThroughputMetrics` | 처리량 측정 |
| `ProfilingSession` | 프로파일링 세션 |
| `ExecutionSnapshot` | 실행 스냅샷 |
| `ProfilingReport` | 보고서 생성기 |
| `profile_validator()` | 컨텍스트 관리자 프로파일링 |
| `profiled()` | 프로파일링 데코레이터 |
