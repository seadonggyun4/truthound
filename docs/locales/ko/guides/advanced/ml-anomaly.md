# ML 이상 검출

Truthound은 포괄적인 ML 기반 이상 감지, 드리프트 감지 및 모델 모니터링 기능을 제공합니다.

---

## 목차

1. [개요](#overview)
2. [이상 탐지](#anomaly-detection)
3. [드리프트 감지](#drift-detection)
4. [모델 모니터링](#model-monitoring)
5. [규칙 학습](#rule-learning)
6. [설정 레퍼런스](#configuration-reference)

---

## 개요 <span id="overview"></span>

ML 모듈(`truthound.ml`)은 다음을 제공합니다.

- **6개의 이상 발견자**: 통계 및 트리 기반 알고리즘
- **4개의 드리프트 발견자**: 분포, 특징, 개념 및 다변량 드리프트
- **모델 모니터링**: 성능, 드리프트 및 품질 메트릭
- **규칙 학습**: 데이터 프로파일로부터 자동 검증 규칙 생성

**위치**: `src/truthound/ml/`

```
ml/
├── __init__.py              # Public API exports
├── base.py                  # Core abstractions (1,183 lines)
├── anomaly_models/          # Anomaly detection algorithms
├── drift_detection/         # Drift detection methods
├── monitoring/              # ML model monitoring
└── rule_learning/           # Automatic rule generation
```

---

## 이상 탐지 <span id="anomaly-detection"></span>

### 지원하는 알고리즘

| 감지기 | 분류 | 알고리즘 | 사용 사례 |
|----------|----------|-----------|----------|
| `ZScoreAnomalyDetector` | 통계 | Z-score (평균에서 std 개발) | 정상적으로 분산된 데이터 |
| `IQRAnomalyDetector` | 통계 | 교차하는 범위 | 가벼운 이상치에 견고함 |
| `MADAnomalyDetector` | 통계 | 중앙값 절대 편차 | 외부값에 대한 매우 견고한 |
| `IsolationForestDetector` | 트리 기반 | 고립 숲 | 비선형, 높은 치수 |
| `EnsembleAnomalyDetector` | 메타 | 다양한 전략 투표 | 최고의 커버리지 |

### 기본 사용법

```python
from truthound import ml
import polars as pl

# Load data
train_data = pl.scan_parquet("train.parquet")
test_data = pl.scan_parquet("test.parquet")

# Statistical anomaly detection
detector = ml.ZScoreAnomalyDetector(z_threshold=3.0)
detector.fit(train_data)
result = detector.predict(test_data)

print(f"Found {result.anomaly_count} anomalies ({result.anomaly_ratio:.1%})")
```

### 통계 감지기

**Z-점수 검출기**

```python
from truthound.ml.anomaly_models.statistical import (
    StatisticalAnomalyDetector,
    StatisticalConfig,
)

config = StatisticalConfig(
    z_threshold=3.0,           # Standard deviations from mean
    iqr_multiplier=1.5,        # IQR multiplier for bounds
    use_robust_stats=False,    # Use median/MAD instead of mean/std
    per_column=True,           # Compute per-column statistics
    columns=None,              # Specific columns (None = all numeric)
)

detector = StatisticalAnomalyDetector(config)
detector.fit(train_data)

# Get computed statistics
stats = detector.get_statistics()
# {'column1': {'mean': 100.5, 'std': 15.2, ...}, ...}

# Score data (0-1 normalized)
scores = detector.score(test_data)
```

**Z 점수 계산:**
```
z_score = |value - mean| / std
normalized_score = min(1.0, z_score / threshold)
```

**IQR 계산:**
```
bounds = [Q1 - k*IQR, Q3 + k*IQR]  where k=1.5 (default)
normalized_score = min(1.0, distance_from_bounds / IQR)
```

**MAD 계산:**
```
MAD = median(|Xi - median(X)|)
modified_z = 0.6745 * |value - median| / MAD
normalized_score = min(1.0, modified_z / threshold)
```

### Isolation Forest 탐지기

Isolation Forest 알고리즘의 순수한 Python 구현.

```python
from truthound.ml.anomaly_models.isolation_forest import (
    IsolationForestDetector,
    IsolationForestConfig,
)

config = IsolationForestConfig(
    n_estimators=100,          # Number of trees
    max_samples=256,           # Samples per tree
    max_depth=None,            # Tree depth (auto if None)
    bootstrap=True,            # Use bootstrap sampling
    columns=None,              # Specific columns
)

detector = IsolationForestDetector(config)
detector.fit(train_data)

# Get anomaly scores (0-1 where 1 = most anomalous)
scores = detector.score(test_data)

# Get feature importance
importance = detector.get_feature_importance()
# {'column1': 0.25, 'column2': 0.35, ...}
```

**점수 계산:**
```
score = 2^(-E(h(x)) / c(n))

Where:
- E(h(x)) = average path length to isolate sample
- c(n) = average path length for unsuccessful search
- c(n) = 2 * (ln(n-1) + 0.5772) - (2 * (n-1) / n)
```

### 앙상블 디텍터

여러 가지 전략을 가진 여러 탐지기를 결합하십시오.

```python
from truthound.ml.anomaly_models.ensemble import (
    EnsembleAnomalyDetector,
    EnsembleConfig,
    EnsembleStrategy,
)

config = EnsembleConfig(
    strategy=EnsembleStrategy.WEIGHTED_AVERAGE,
    weights=[0.3, 0.3, 0.4],   # Detector weights
    vote_threshold=0.5,         # For VOTE strategy
)

ensemble = EnsembleAnomalyDetector(config)

# Add detectors
ensemble.add_detector(ml.ZScoreAnomalyDetector(), weight=0.3)
ensemble.add_detector(ml.IQRAnomalyDetector(), weight=0.3)
ensemble.add_detector(ml.IsolationForestDetector(), weight=0.4)

ensemble.fit(train_data)
result = ensemble.predict(test_data)
```

**앙상블 전략:**

| 전략 | 설명 |
|----------|-------------|
| `AVERAGE` | 점수의 간단한 산술 평균 |
| `WEIGHTED_AVERAGE` | 검출기 신뢰성에 의해 가중 |
| `MAX` | 보수적 - 검출기에서 최대 점수 |
| `MIN` | 매우 보수적 - 최소 점수 |
| `VOTE` | 임계값이 있는 다수결 |
| `UNANIMOUS` | 모든 탐정이 동의해야 합니다. |

### 결과 유형

```python
from truthound.ml.base import AnomalyResult, AnomalyScore, AnomalyType

# AnomalyResult contains detection results
result = detector.predict(test_data)

print(f"Anomaly count: {result.anomaly_count}")
print(f"Anomaly ratio: {result.anomaly_ratio:.1%}")
print(f"Total points: {result.total_points}")
print(f"Threshold used: {result.threshold_used}")
print(f"Detection time: {result.detection_time_ms:.2f}ms")

# Get only anomalous points
anomalies = result.get_anomalies()

# Iterate through scores
for score in result:
    if score.is_anomaly:
        print(f"Index {score.index}: score={score.score:.3f}, type={score.anomaly_type}")
        print(f"  Contributing features: {score.contributing_features}")
```

**이상 유형:**

| 유형 | 설명 |
|------|-------------|
| `POINT` | 단일 지점 이상 |
| `CONTEXTUAL` | 문맥에서의 이상(정상값, 잘못된 시간) |
| `COLLECTIVE` | 관련된 변칙의 그룹 |
| `PATTERN` | 패턴 위반 |
| `TREND` | 트렌드 편차 |
| `SEASONAL` | 시즌 위반 |

---

## 드리프트 감지 <span id="drift-detection"></span>

### `truthound.drift.compare()`을 통한 빠른 드리프트 감지

두 데이터 세트 사이의 간단한 드리프트 감지를 위해 `truthound.drift`에서 `compare()`을 사용하여 14 가지 방법을 사용할 수 있습니다.

```python
from truthound.drift import compare

# Auto-select best method based on column type
drift = compare("baseline.csv", "current.csv", method="auto")

# Statistical tests (numeric columns)
drift = compare("baseline.csv", "current.csv", method="ks")          # Kolmogorov-Smirnov
drift = compare("baseline.csv", "current.csv", method="psi")         # Population Stability Index
drift = compare("baseline.csv", "current.csv", method="cvm")         # Cramér-von Mises
drift = compare("baseline.csv", "current.csv", method="anderson")    # Anderson-Darling

# Divergence metrics
drift = compare("baseline.csv", "current.csv", method="kl")          # Kullback-Leibler divergence
drift = compare("baseline.csv", "current.csv", method="js")          # Jensen-Shannon divergence

# Distance metrics (any column type)
drift = compare("baseline.csv", "current.csv", method="wasserstein")   # Earth Mover's Distance
drift = compare("baseline.csv", "current.csv", method="hellinger")     # Hellinger distance (bounded)
drift = compare("baseline.csv", "current.csv", method="bhattacharyya") # Bhattacharyya distance
drift = compare("baseline.csv", "current.csv", method="tv")            # Total Variation distance

# Distance metrics (numeric only)
drift = compare("baseline.csv", "current.csv", method="energy")      # Energy distance
drift = compare("baseline.csv", "current.csv", method="mmd")         # Maximum Mean Discrepancy

# For categorical columns
drift = compare("baseline.csv", "current.csv", method="chi2")        # Chi-squared

# Check results
if drift.has_drift:
    for col in drift.columns:
        if col.result.drifted:
            print(f"{col.column}: {col.result.method} = {col.result.statistic:.4f}")
```

[파이썬 API: `compare()`에서 `truthound.drift`](../../python-api/core-functions.md#compare-in-truthounddrift) 전체 문서

### ML 기반 드리프트 감지

모델 모니터링 기능을 갖춘 고급 ML 기반 드리프트 감지용:

| 감지기 | 유형 | 메서드 | 사용 사례 |
|----------|------|---------|----------|
| `DistributionDriftDetector` | 대학 | PSI, KS, 젠슨 - 샤논, Wasserstein | 입력 분포 변경 |
| `FeatureDriftDetector` | 기능 수준 | 기능별 통계 | 개별 기능 모니터링 |
| `ConceptDriftDetector` | 개념 | DDM, ADWIN, Page-Hinkley | 모델 결정 경계 이동 |
| `MultivariateDriftDetector` | 다변량 | PCA, 상관 관계, 마할라노비스 | 공동 배포 변경 |

### 분포 표류 감지

univariate distributions의 변화를 감지합니다.

```python
from truthound.ml.drift_detection.distribution import (
    DistributionDriftDetector,
    DistributionDriftConfig,
)

config = DistributionDriftConfig(
    method="psi",              # psi, ks, jensen_shannon, wasserstein
    n_bins=10,                 # Histogram bins
    min_samples=30,            # Minimum required samples
)

detector = DistributionDriftDetector(config)
detector.fit(reference_data)

result = detector.detect(reference_data, current_data)

print(f"Drift detected: {result.is_drifted}")
print(f"Drift score: {result.drift_score:.3f}")
print(f"Drift type: {result.drift_type}")  # gradual, sudden, none

# Per-column scores
for col, score in result.column_scores:
    if score > 0.1:
        print(f"  {col}: {score:.3f}")

# Get drifted columns
drifted = result.get_drifted_columns(threshold=0.1)
```

**배급 방법:**

| 방법 | 설명 | 통역 |
|--------|-------------|----------------|
| `psi` | 모집단 안정성 지수 | 0.1 미만은 안정, 0.1~0.25는 작은 드리프트, 0.25 초과는 큰 변화 |
| `ks` | Kolmogorov-Smirnov 테스트 결과 | p-value 의 의미 |
| `jensen_shannon` | 대칭 KL 발산 | 범위는 0-1이며 0이면 두 값이 같습니다 |
| `wasserstein` | 지구-이동 거리 | 최소 운송 비용 |
| `kl` | 쿨백-리블리어의 분산 | 정보 손실 측정 |
| `cvm` | 크레이머 본 미제스 테스트 | KS보다 꼬리에 더 민감함 |
| `anderson` | 앤더슨-달링 테스트 | 꼬리 차이에 가장 민감함 |
| `hellinger` | 헬린저 거리 | 경계 [0,1]의 진실한 미터 |
| `bhattacharyya` | Bhattacharyya에서 가까운 거리에 | 분류 오류 범위 |
| `tv` | 총 변이 거리 | 최대 확률 차이 |
| `energy` | 에너지 거리 | 위치/규모 감도 |
| `mmd` | 최대 평균 차이 | 고차원 커널 기반 |

> **참고 :** 빠른 드리프트 검사의 경우 `truthound.drift`에서 `compare()`을 사용하십시오.
> 대신. ML 모듈은 지속적인 모니터링 및 모델에 더 적합합니다.
> 훈련 워크플로우

### 기능 드리프트 감지

표류에 대한 기능별 통계를 모니터링합니다.

```python
from truthound.ml.drift_detection.feature import (
    FeatureDriftDetector,
    FeatureDriftConfig,
)

config = FeatureDriftConfig(
    track_stats=["mean", "std", "min", "max", "null_ratio"],
    relative_threshold=True,   # Use relative vs absolute thresholds
    alert_on_new_values=True,  # Flag new categorical values
    categorical_threshold=0.2,
)

detector = FeatureDriftDetector(config)
detector.fit(reference_data)

result = detector.detect(reference_data, current_data)

# Access feature-level drift scores
for score in result.feature_scores:
    print(f"{score.feature}: {score.drift_score:.3f}")
    print(f"  Reference: {score.reference_stats}")
    print(f"  Current: {score.current_stats}")
```

**추적 통계:**

- **숫자**: 평균, std, 분, 최대, Q1, Q2, Q3, null_ratio의 꼬임, kurtosis
- **범주형**: 값 분포, 새로운 고유 값, 카테고리 이동

### 컨셉 드리프트 감지

특징-표적 관계의 변화를 감지한다.

```python
from truthound.ml.drift_detection.concept import (
    ConceptDriftDetector,
    ConceptDriftConfig,
)

config = ConceptDriftConfig(
    target_column="label",
    method="ddm",              # ddm, adwin, page_hinkley
    warning_threshold=2.0,     # Std devs for warning
    drift_threshold=3.0,       # Std devs for drift
    min_window=30,             # Minimum samples before check
    feature_columns=None,      # Specific features
)

detector = ConceptDriftDetector(config)
detector.fit(reference_data)

result = detector.detect(reference_data, current_data)
```

**개념 드리프트 방법:**

| 방법 | 설명 |
|--------|-------------|
| `ddm` | Drift Detection Method - 모니터 오류율 |
| `adwin` | 적응형 윈도우 - 창 크기를 자동 조정합니다. |
| `page_hinkley` | 누적 합계 - 작은 점진적 변화를 감지합니다. |

### 다변량 드리프트 감지

joint distribution 변경을 감지합니다.

```python
from truthound.ml.drift_detection.multivariate import (
    MultivariateDriftDetector,
    MultivariateDriftConfig,
)

config = MultivariateDriftConfig(
    method="correlation",      # pca, correlation, mahalanobis
    n_components=None,         # For PCA
    correlation_threshold=0.3,
    columns=None,              # Specific columns
)

detector = MultivariateDriftDetector(config)
detector.fit(reference_data)

result = detector.detect(reference_data, current_data)
```

**다변량 방법:**

| 방법 | 설명 |
|--------|-------------|
| `correlation` | Frobenius 상관 행렬 차이의 규범 |
| `pca` | 설명 된 분산 비율의 변화 |
| `mahalanobis` | 공분산 인식 거리 측정법 |

---

## 모델 모니터링 <span id="model-monitoring"></span>

### ModelMonitor

운영에서 ML 모델에 대한 통합 모니터링 인터페이스.

```python
from truthound.ml.monitoring import (
    ModelMonitor,
    MonitorConfig,
)

config = MonitorConfig(
    batch_size=100,
    collect_interval_seconds=60,
    alert_evaluation_interval_seconds=30,
    retention_hours=24,
    enable_drift_detection=True,
    enable_quality_metrics=True,
)

monitor = ModelMonitor(config)

# Register models
monitor.register_model("fraud-detector", config)

# Start monitoring (background tasks)
await monitor.start()

# Record predictions
await monitor.record_prediction(
    model_id="fraud-detector",
    features={"amount": 150.0, "merchant_type": "online"},
    prediction=0.85,
    actual=1,                  # Optional: for quality metrics
    latency_ms=5.2,
)

# Get dashboard data (includes metrics history)
dashboard = await monitor.get_dashboard_data("fraud-detector")

# Access historical metrics from dashboard
metrics_history = dashboard.metrics_history
active_alerts = dashboard.active_alerts
health_score = dashboard.health_score

# Stop monitoring
await monitor.stop()
```

### 지표 수집기

```python
from truthound.ml.monitoring.collectors import (
    PerformanceCollector,
    DriftCollector,
    QualityCollector,
    CompositeCollector,
)

# Performance metrics (latency, throughput, error rate)
perf = PerformanceCollector(
    window_size=1000,
    percentiles=[0.5, 0.95, 0.99],
    throughput_window_seconds=60,
)

# Drift metrics
drift = DriftCollector()

# Quality metrics (accuracy, precision, recall, F1)
quality = QualityCollector()

# Combine collectors
composite = CompositeCollector([perf, drift, quality])
```

### 경고 규칙

```python
from truthound.ml.monitoring.alerting import (
    ThresholdRule,
    AnomalyRule,
    TrendRule,
    AlertSeverity,
)

# Threshold-based alerting
latency_rule = ThresholdRule(
    name="high-latency",
    metric_name="latency_ms",
    threshold=100.0,
    comparison="gt",
    severity=AlertSeverity.WARNING,
    for_duration_seconds=60,
)

# Anomaly-based alerting
anomaly_rule = AnomalyRule(
    name="latency-anomaly",
    metric_name="latency_ms",
    window_size=100,
    std_threshold=3.0,
    severity=AlertSeverity.ERROR,
)

# Trend-based alerting
trend_rule = TrendRule(
    name="degrading-accuracy",
    metric_name="accuracy",
    direction="decreasing",
    slope_threshold=0.01,
    lookback_minutes=60,
    severity=AlertSeverity.CRITICAL,
)

# Add rules to monitor
monitor.add_rule(latency_rule)
monitor.add_rule(anomaly_rule)
monitor.add_rule(trend_rule)
```

### 알림 처리기

```python
from truthound.ml.monitoring.alerting import (
    SlackAlertHandler,
    PagerDutyAlertHandler,
    WebhookAlertHandler,
)

# Slack notifications
slack = SlackAlertHandler(
    webhook_url="https://hooks.slack.com/...",
    channel="#ml-alerts",
    mention_users=["@oncall"],
)

# PagerDuty incidents
pagerduty = PagerDutyAlertHandler(
    routing_key="...",
    severity_mapping={
        AlertSeverity.CRITICAL: "critical",
        AlertSeverity.ERROR: "error",
    },
)

# Custom webhook
webhook = WebhookAlertHandler(url="https://my-service/alerts")
```

---

## 규칙 학습 <span id="rule-learning"></span>

### DataProfileRuleLearner

데이터 프로필에서 자동으로 유효성 검사 규칙을 생성합니다.

```python
from truthound.ml.rule_learning import (
    DataProfileRuleLearner,
    ProfileLearnerConfig,
)

config = ProfileLearnerConfig(
    strictness="medium",           # loose, medium, strict
    include_range_rules=True,
    include_uniqueness_rules=True,
    include_format_rules=True,
    include_null_rules=True,
    include_type_rules=True,
    null_threshold=0.01,           # Gen rule if < 1% nulls
    uniqueness_threshold=0.99,     # Gen rule if > 99% unique
)

learner = DataProfileRuleLearner(config)
result = learner.learn_rules(data)

print(f"Learned {result.total_rules} rules in {result.learning_time_ms:.0f}ms")

for rule in result.rules:
    print(f"{rule.name}: {rule.condition}")
    print(f"  Support: {rule.support:.1%}, Confidence: {rule.confidence:.1%}")
    print(f"  Validator: {rule.validator_config}")

# Convert to validation suite
suite_config = result.to_validation_suite()
```

**생성 된 규칙 유형 :**

| 규칙 유형 | 설명 |
|-----------|-------------|
| 범위 | 숫자 열의 최소/최대 경계 |
| 결측값 | 완전 요구 사항 |
| 고유성 | 키 감지 |
| 유형 | 데이터 형식 유효성 검사 |
| 형식 | 정규식 패턴, 길이 제약 |

---

## 설정 레퍼런스 <span id="configuration-reference"></span>

### AnomalyConfig

```python
from truthound.ml.base import AnomalyConfig

config = AnomalyConfig(
    # Core settings
    contamination=0.1,         # Expected outlier ratio
    sensitivity=0.5,           # Detection sensitivity
    min_samples=100,           # Minimum training samples
    window_size=None,          # Temporal window size
    score_threshold=None,      # Override auto threshold
    columns=None,              # Specific columns

    # Common ML settings
    sample_size=None,          # Max training samples
    random_seed=42,            # Reproducibility
    n_jobs=1,                  # Parallel jobs
    cache_predictions=True,    # Cache results
    verbose=0,                 # 0=silent, 1=progress, 2=debug
)
```

### DriftConfig

```python
from truthound.ml.base import DriftConfig

config = DriftConfig(
    reference_window=1000,     # Reference data size
    detection_window=100,      # Detection data size
    threshold=0.05,            # Drift threshold
    min_samples_per_window=30, # Minimum samples
    n_bins=10,                 # Histogram bins
    detect_gradual=True,       # Detect gradual drift
    detect_sudden=True,        # Detect sudden drift
)
```

### RuleLearningConfig

```python
from truthound.ml.base import RuleLearningConfig

config = RuleLearningConfig(
    min_support=0.1,           # Rule support
    min_confidence=0.8,        # Rule confidence
    max_rules=100,             # Max rules
    max_antecedent_length=3,   # Max conditions
    include_negations=False,   # Include negations
)
```

---

## 모델 레지스트리

```python
from truthound.ml.base import model_registry, register_model

# List available models
print(model_registry.list_all())

# Get model by name
detector_class = model_registry.get("IsolationForestDetector")

# Register custom model
@register_model("my_detector")
class MyDetector(AnomalyDetector):
    ...
```

---

## 모델 지속성

```python
# Save trained model
detector.save("my_detector.json")

# Load into a new instance of the same algorithm (load returns None)
loaded = IsolationForestDetector()
loaded.load("my_detector.json")

# Use loaded model
result = loaded.predict(new_data)
```

개발 소스는 버전 2의 `truthound-ml` JSON 형식으로 설정과 학습 상태를 저장합니다.
Isolation Forest 트리, 앙상블 하위 모델·가중치, 드리프트 기준 프레임과 학습 규칙을
포함합니다. 특수 값은 데이터 전용 태그로 표현하며 pickle이나 파일이 지정한
모듈 임포트를 지원하지 않습니다. 다른 알고리즘, 모호한 JSON, 불완전한 이전 학습
상태를 읽으면 `ModelLoadError`가 발생하고 준비 완료 상태로 표시하지 않습니다.
완전한 이전 통계 모델 상태는 읽을 수 있습니다. 수치 결과 비교에는 원래 런타임과
의존성 버전을 유지하세요. 임의의 버전 간 호환성을 보장하지 않습니다. 사용자 정의
앙상블 하위 모델은 복원 전에 애플리케이션에서 직접 구성해야 합니다. 드리프트 저장
파일에는 기준 데이터가 포함되므로 민감 데이터로 보호해야 합니다. 이 저장·복원
수정은 이미 게시된 3.2.0에는 포함되지 않습니다.

---

## 성능 특성

| 작동 | 복잡성 | 참고 |
|-----------|------------|-------|
| 통계적 적합성 | O(n) | 단일 패스 |
| 통계 점수 | O(m) | m = 테스트 행 |
| 격리 숲 적합 | O (n 로그 n * k) | k = n_estimators |
| 고립 숲 점수 | O(m * k * d) | d = 나무 깊이 |
| 분포 드리프트 | O(n + m) | 두 데이터 세트 |
| 특성 드리프트 | O (n + m) *의 콜 | 열당 |

---

## 스레드 안전

- 모든 모델은 동시 액세스를 위해 `threading.RLock()`을 사용합니다.
- 모델의 상태 머신은 다음 순서로 수명주기를 추적합니다: `UNTRAINED → TRAINING → TRAINED → READY`
- 글로벌 추적기는 스레드 안전 잠금 장치로 설정 / 검색 할 수 있습니다.

---

## 관련 문서

- [드리프트 감지](../validators/index.md) - 검증자 기반 드리프트 감지
- [모델 모니터링](../ci-cd/index.md) - CI/CD 통합
- [성능 튜닝](performance.md) - 최적화 전략
