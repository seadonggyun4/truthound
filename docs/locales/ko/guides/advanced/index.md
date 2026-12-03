# 고급 기능 가이드

이 가이드에서는 Truthound의 Python API를 사용하여 엔터프라이즈급 기능을 다룹니다. 여기에는 ML 이상 감지, 데이터 계보 추적, 실시간 스트리밍 검증 및 플러그인 개발을위한 실용적인 워크플로가 포함됩니다.

---

## 빠른 시작

```python
# ML Anomaly Detection
from truthound.ml import IsolationForestDetector
detector = IsolationForestDetector(contamination=0.05)
detector.fit(training_data)
anomalies = detector.predict(new_data)

# Data Lineage
from truthound.lineage import LineageTracker
tracker = LineageTracker()
tracker.track_source("raw_data")
tracker.track_transformation("cleaned", sources=["raw_data"])
```

---

## 주요 워크플로우

### 워크 플로우 1 : ML 기반 이상 감지 파이프 라인

```python
import polars as pl
from truthound.ml import IsolationForestDetector, EnsembleDetector, ZScoreDetector

# Load training data (known good data)
train_df = pl.read_csv("baseline_data.csv")

# Create ensemble detector (combines multiple algorithms)
detector = EnsembleDetector(
    detectors=[
        IsolationForestDetector(contamination=0.05),
        ZScoreDetector(threshold=3.0),
    ],
    strategy="voting",  # or "average"
)

# Train on baseline data
detector.fit(train_df)

# Detect anomalies in new data
new_df = pl.read_csv("new_data.csv")
result = detector.predict(new_df)

# Get anomaly scores and labels
print(f"Anomalies found: {result.anomaly_count}")
print(f"Anomaly ratio: {result.anomaly_ratio:.2%}")

# Get anomalous rows for investigation
anomalous_rows = new_df.filter(pl.Series(result.labels) == -1)
```

### 워크플로 2: 분포 드리프트 감지

```python
from truthound.drift import compare

# Reference data (baseline)
baseline = "january_data.csv"
current = "february_data.csv"

# Quick drift detection with truthound.drift.compare() - 14 methods available
# Statistical: auto, ks, psi, chi2, cvm, anderson
# Divergence: js, kl
# Distance: wasserstein, hellinger, bhattacharyya, tv, energy, mmd

# Auto-select method based on column type (recommended)
drift = compare(baseline, current, method="auto")

# Kolmogorov-Smirnov test (numeric columns)
drift = compare(baseline, current, method="ks")

# Population Stability Index (ML monitoring)
drift = compare(baseline, current, method="psi")

# Wasserstein distance (Earth Mover's Distance)
drift = compare(baseline, current, method="wasserstein")

# KL divergence (information theory)
drift = compare(baseline, current, method="kl")

# Cramér-von Mises (tail sensitivity)
drift = compare(baseline, current, method="cvm")

# Anderson-Darling (most sensitive to tails)
drift = compare(baseline, current, method="anderson")

# Hellinger distance (bounded metric)
drift = compare(baseline, current, method="hellinger")

# Bhattacharyya distance (classification bounds)
drift = compare(baseline, current, method="bhattacharyya")

# Total Variation distance (max probability diff)
drift = compare(baseline, current, method="tv")

# Energy distance (location/scale sensitivity)
drift = compare(baseline, current, method="energy")

# Maximum Mean Discrepancy (high-dimensional)
drift = compare(baseline, current, method="mmd")

# Check results
if drift.has_drift:
    for col_drift in drift.columns:
        if col_drift.result.drifted:
            print(f"DRIFT: {col_drift.column} - {col_drift.result.method} = {col_drift.result.statistic:.4f}")
```

**대안: ML 기반 드리프트 감지**

```python
from truthound.ml import DistributionDriftDetector
import polars as pl

reference_df = pl.read_csv("january_data.csv")
current_df = pl.read_csv("february_data.csv")

# Detect drift using PSI (Population Stability Index)
detector = DistributionDriftDetector(method="psi", threshold=0.1)
detector.fit(reference_df)
result = detector.detect(reference_df, current_df)

# Check for significant drift
for column, drift_info in result.column_drift.items():
    if drift_info.is_drifted:
        print(f"DRIFT: {column} - PSI: {drift_info.score:.3f}")
```

### 워크 플로우 3 : 데이터 계보 추적 및 시각화

```python
from truthound.lineage import LineageTracker, LineageGraph
from truthound.lineage.visualization import MermaidRenderer

# Initialize tracker
tracker = LineageTracker()

# Track data flow
tracker.track_source("raw_orders", source_type="s3", path="s3://bucket/orders/")
tracker.track_source("raw_customers", source_type="postgres", table="customers")

tracker.track_transformation(
    "cleaned_orders",
    sources=["raw_orders"],
    operation="filter_nulls",
)

tracker.track_transformation(
    "enriched_orders",
    sources=["cleaned_orders", "raw_customers"],
    operation="join",
)

tracker.track_validation(
    "validated_orders",
    sources=["enriched_orders"],
    checkpoint="order_quality",
)

# Visualize lineage
graph = tracker.build_graph()
renderer = MermaidRenderer()
mermaid_code = renderer.render(graph)
print(mermaid_code)

# Save as HTML
from truthound.lineage.visualization import D3Renderer
d3_renderer = D3Renderer()
html = d3_renderer.render(graph, output_path="lineage.html")
```

### 워크 플로우 4 : 실시간 스트리밍 검증 (Kafka)

```python
import asyncio
from truthound.realtime.adapters import KafkaAdapter
from truthound.realtime import StreamingValidator
import truthound as th

async def validate_stream():
    # Configure Kafka adapter
    adapter = KafkaAdapter(
        bootstrap_servers="localhost:9092",
        topic="user-events",
        group_id="truthound-validator",
    )

    # Create streaming validator
    validator = StreamingValidator(
        adapter=adapter,
        validators=["null", "email", "range"],
        batch_size=1000,
        batch_timeout_ms=5000,
    )

    # Process stream
    async for batch_result in validator.validate_stream():
        if batch_result.issues:
            print(f"Batch {batch_result.batch_id}: {len(batch_result.issues)} issues")
            # Send alerts, store results, etc.

asyncio.run(validate_stream())
```

### 워크플로 5: 사용자 지정 플러그인 개발

```python
from truthound.plugins import PluginBase, PluginConfig, plugin_registry
from truthound.validators import Validator

class MyCustomPlugin(PluginBase):
    name = "my-custom-plugin"
    version = "1.0.0"

    def __init__(self, config: PluginConfig):
        super().__init__(config)
        self.threshold = config.get("threshold", 0.9)

    def on_load(self):
        # Register custom validator
        @plugin_registry.register_validator
        class CustomValidator(Validator):
            name = "custom_check"

            def validate(self, lf):
                # Custom validation logic
                pass

    def on_unload(self):
        # Cleanup
        pass

# Load plugin
from truthound.plugins import EnterprisePluginManager

manager = EnterprisePluginManager()
await manager.load_plugin("my-custom-plugin", config={"threshold": 0.95})
```

---

## 전체 문서

이 섹션에서는 엔터프라이즈급 데이터 품질 검증을 위한 Truthound의 고급 기능을 다룹니다.

---

## 개요

Truthound은 기본적인 검증을 넘어 정교한 기능을 제공합니다.

| 기능 | 설명 | 사용 사례 |
|---------|-------------|----------|
| [ML 이상 검출](ml-anomaly.md) | 통계 및 ML 기반 이상/drift 감지 | 자동으로 데이터 품질 문제 감지 |
| [데이터 계보](lineage.md) | 데이터 변환 및 종속성 추적 | 영향 분석, 규정 준수 |
| [플러그인 아키텍처](plugins.md) | 사용자 지정 플러그인으로 Truthound 확장 | 사용자 정의 검증자, 통합 |
| [성능 튜닝](performance.md) | 대규모 데이터 세트를 위한 최적화 전략 | 엔터프라이즈 규모 처리 |

---

## 관련 링크

### ML 이상 검출

- **6개의 이상 발견자**: Z-점수, IQR, MAD, 격리 숲, 앙상블
- **14 드리프트 방법**: 자동, KS, PSI, chi2, JS, KL, wasserstein, CVM, 앤더슨, hellinger, 바트 타차리 야, TV, 에너지, mmd
- **모델 모니터링**: 성능, 드리프트, 품질 메트릭 및 알림

```python
from truthound.drift import compare

# Quick drift detection with truthound.drift.compare()
drift = compare("baseline.csv", "current.csv", method="auto")         # Auto-select
drift = compare("baseline.csv", "current.csv", method="wasserstein")  # Earth Mover's
drift = compare("baseline.csv", "current.csv", method="anderson")     # Tail-sensitive
drift = compare("baseline.csv", "current.csv", method="hellinger")    # Bounded metric
drift = compare("baseline.csv", "current.csv", method="mmd")          # High-dimensional

# ML-based anomaly detection
from truthound import ml
detector = ml.IsolationForestDetector(contamination=0.1)
detector.fit(train_data)
result = detector.predict(test_data)
```

### 데이터 계보

- **10 노드 유형**: 소스, 테이블, 파일, 스트림, 변환, 유효성 검사, 모델, 보고서, 외부, 가상
- **8개의 가장자리 유형**: 파생, 검증, 사용, 변환, 결합, 집계, 필터링, 의존
- **4 시각화 렌더러**: D3, Cytoscape, 그라비즈, 인어
- **OpenLineage 연동**: 업계 표준 계보 이벤트

```python
from truthound.lineage import LineageTracker

tracker = LineageTracker()
tracker.track_source("raw_data", source_type="file")
tracker.track_transformation("cleaned", sources=["raw_data"])
tracker.track_validation("validated", sources=["cleaned"])
```

### 플러그인 아키텍처

- **보안 샌드박스**: NoOp, 프로세스, 컨테이너 격리 수준
- **플러그인 서명**: HMAC, RSA, Ed25519 알고리즘
- **버전 제약**: 셈버 지원 (^, ~, >=, <, 범위)
- **핫 리로드**: 파일 재장전 및 롤백

```python
from truthound.plugins import EnterprisePluginManager

manager = EnterprisePluginManager()
await manager.discover_plugins()
await manager.load_plugin("my-plugin")
```

### 성능 튜닝

- **표현 일괄 처리**: 자격 있는 검증기에 대한 선택적 유틸리티; 기본 로컬 `th.check()` 경로가 모든 제품군에 자동으로 사용되지는 않습니다.
- **지연 로딩**: 266개의 이름이 `Validator`로 끝나는 302개의 게으른 로드 가능 기호, 런타임 레지스트리에 263개의 등록된 내장 검증기
- **xxhash 캐싱**: ~10x 더 빠른 지문 인식
- **엔터프라이즈 샘플링**: 100M+ 행 데이터 세트 처리

```python
from truthound.validators.base import ExpressionBatchExecutor

executor = ExpressionBatchExecutor()
executor.add_validator(NullValidator())
executor.add_validator(RangeValidator(min_value=0))
issues = executor.execute(lf)  # Single collect() for eligible expression validators
```

---

## 기능 비교표

| 기능 | 오픈 소스 | 엔터프라이즈 |
|---------|-------------|------------|
| 통계적 이상 감지 | 예 | 예 |
| 고립 숲 | 예 | 예 |
| 앙상블 변칙 탐지 | 예 | 예 |
| 분포 표류 (14 가지 방법) | 예 | 예 |
| 통계: KS, PSI, Chi2, CvM 앤더슨 | 예 | 예 |
| 분기 / 거리: JS, KL, Wasserstein, Hellinger, Bhattacharyya, TV, 에너지, MMD | 예 | 예 |
| 컨셉 드리프트 (DDM, ADWIN) | 예 | 예 |
| 모델 모니터링 | 예 | 예 |
| 데이터 계보 추적 | 예 | 예 |
| 계보 시각화 | 예 | 예 |
| OpenLineage 연동 | 예 | 예 |
| 플러그인 보안 샌드박스 | 예 | 예 |
| 플러그인 서명/확인 | 예 | 예 |
| 핫 리로드 | 예 | 예 |
| 표현 일괄 처리 | 예 | 예 |
| 엔터프라이즈 샘플링 | 예 | 예 |

---

## 다음 단계

- [ML 이상 검출](ml-anomaly.md) - ML 기반 데이터 품질 모니터링에 대해 알아보기
- [데이터 계보](lineage.md) - 데이터 변환 추적
- [플러그인 아키텍처](plugins.md) - Truthound 확장
- [성능 튜닝](performance.md) - 스케일 최적화
