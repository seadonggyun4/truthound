# truthound ml drift

기계 학습 방법을 사용하여 두 데이터 세트 간의 데이터 드리프트를 검색합니다.

## 명령 구문

```bash
truthound ml drift <baseline> <current> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `baseline` | 예 | 기준선 (참조) 데이터 파일 경로 (CSV, JSON, Parquet, NDJSON, JSONL) |
| `current` | 예 | 비교할 현재 데이터 파일 경로(CSV, JSON, Parquet, NDJSON, JSONL) |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--method` | `-m` | `feature` | 검출 방법 (배포, 특징, 다변량) |
| `--threshold` | `-t` | `0.1` | 드리프트 임계 값 (0.0-1.0) |
| `--columns` | | 전체 | 비교할 열(쉼표로 구분) |
| `--output` | `-o` | None | 출력 파일 경로 |

## 설명

`ml drift` 명령은 ML 방법을 사용하여 데이터 배포의 변경 사항을 감지합니다.

1. **비교** 데이터 세트 간의 통계적 속성
2. **감지**의 뜻깊은 배급 교대
3. 란 당 **보고서**의 드리프트 점수
4. **식별** 가장 영향을받는 기능

## 검출 방법

### 배포 (`distribution`)

개별 열 분포를 비교합니다.

- **테스트**: KS-테스트 (숫자), Chi-제곱(카테고리)
- **권장 용도**: 기능 수준 드리프트 감지
- **속도**: 빠른
- **해석**: 높은

```bash
truthound ml drift baseline.csv current.csv --method distribution
```

### 기능 (`feature`)

여러 테스트와 통계적 기능 비교.

- **테스트**: 평균/표준 시프트, 분포 테스트, 상관 관계 변경
- **권장 용도**: ML 기능 모니터링
- **속도**: 빠른
- **해석**: 높은

```bash
truthound ml drift baseline.csv current.csv --method feature
```

### 다변량 (`multivariate`)

조인트 분포에서 드리프트를 감지합니다.

- **알고리즘**: 다변량 분포 비교
- **권장 용도**: 상관 특징, 복잡한 드리프트 패턴
- **속도**: 느리게
- **장점**: 단일 열 테스트가 누락된 것을 잡아냅니다

```bash
truthound ml drift baseline.csv current.csv --method multivariate
```

## 예제

### 기본 드리프트 감지

```bash
truthound ml drift baseline.csv current.csv
```

출력:
```
ML Drift Detection Report
=========================
Baseline: baseline.csv (10,000 rows)
Current: current.csv (12,000 rows)
Method: distribution
Threshold: 0.1

Overall Drift Score: 0.23 (DRIFT DETECTED)

Column Results
──────────────────────────────────────────────────────────────────
Column          Score     Threshold   Drift Detected    Details
──────────────────────────────────────────────────────────────────
age             0.05      0.10        No                -
income          0.34      0.10        Yes ⚠️            Mean shift: +15%
category        0.08      0.10        No                -
region          0.42      0.10        Yes ⚠️            New values: 3
score           0.12      0.10        Yes ⚠️            Std shift: +22%
──────────────────────────────────────────────────────────────────

Drift Summary:
  Total Columns: 5
  Drifted Columns: 3 (60%)
  Status: DRIFT DETECTED

Recommendations:
  - Review 'income' for mean shift (+15%)
  - Check 'region' for new category values
  - Investigate 'score' distribution change
```

### 특정 열

선택한 열만 비교:

```bash
truthound ml drift baseline.csv current.csv --columns age,income,score
```

### 사용자 지정 임계값

드리프트 탐지 민감도 조정:

```bash
# More sensitive (lower threshold)
truthound ml drift baseline.csv current.csv --threshold 0.05

# Less sensitive (higher threshold)
truthound ml drift baseline.csv current.csv --threshold 0.2
```

### 다변량 탐지

복잡한 드리프트 패턴 감지:

```bash
truthound ml drift train_data.csv production_data.csv --method multivariate
```

출력:
```
ML Drift Detection Report
=========================
Method: multivariate

Multivariate Drift Analysis
──────────────────────────────────────────────────────────────────
Metric                    Value       Threshold   Status
──────────────────────────────────────────────────────────────────
Overall Drift Score       0.28        0.10        DRIFT DETECTED
Correlation Change        0.15        0.10        Changed
Covariance Shift          0.22        0.10        Shifted
Principal Component Drift 0.18        0.10        Drifted
──────────────────────────────────────────────────────────────────

Most Affected Feature Combinations:
  1. income × tenure: correlation changed from 0.72 to 0.45
  2. age × salary: distribution shift detected
  3. region × category: joint distribution changed
```

### JSON 출력

```bash
truthound ml drift baseline.csv current.csv --output drift_report.json
```

출력 파일(`drift_report.json`):
```json
{
  "baseline": {
    "file": "baseline.csv",
    "rows": 10000
  },
  "current": {
    "file": "current.csv",
    "rows": 12000
  },
  "method": "distribution",
  "threshold": 0.1,
  "overall_drift_score": 0.23,
  "has_drift": true,
  "column_results": [
    {
      "column": "age",
      "score": 0.05,
      "has_drift": false,
      "details": null
    },
    {
      "column": "income",
      "score": 0.34,
      "has_drift": true,
      "details": {
        "type": "mean_shift",
        "baseline_mean": 50000,
        "current_mean": 57500,
        "percent_change": 15.0
      }
    },
    {
      "column": "region",
      "score": 0.42,
      "has_drift": true,
      "details": {
        "type": "new_categories",
        "new_values": ["west", "southwest", "northwest"],
        "count": 3
      }
    }
  ],
  "summary": {
    "total_columns": 5,
    "drifted_columns": 3,
    "drift_ratio": 0.6
  }
}
```

## 방법 비교

| 방법 | 속도 | 복잡성 | 관련 기능 | 권장 용도 |
|--------|-------|------------|---------------------|----------|
| 분포 | 빠른 | 낮음 | 아니요 | 빠른 검사 |
| feature | 빠른 | 중간 | 아니요 | ML 모니터링 |
| multivariate | 느리게 | 높음 | 예 | 복잡한 드리프트 |

## 비교: `ml drift` 대 `compare`

| 기능 | `ml drift` | `compare` |
|---------|------------|-----------|
| 초점 | ML 지향 드리프트 감지 | 통계적 테스트 |
| 메서드 | 배포, 기능, 다변량 | ks, psi, chi2, js |
| 다변량 | 예 | 아니요 |
| 속도 | 다양함 | 빠른 |
| 권장 용도 | ML 파이프라인 | 일반 용도 |

## 사용 사례

### 1. ML 모델 모니터링

```bash
# Check if production data has drifted from training
truthound ml drift training_data.csv production_data.csv --method multivariate --threshold 0.1
```

### 2. 특성 저장소 모니터링

```bash
# Monitor feature drift daily
truthound ml drift features_yesterday.parquet features_today.parquet --method feature
```

### 3. A/B 테스트 검증

```bash
# Ensure test groups are comparable
truthound ml drift control_group.csv treatment_group.csv --columns demographics
```

### 4. CI/CD 파이프라인

```yaml
# GitHub Actions
- name: Check Feature Drift
  run: |
    truthound ml drift baseline.csv current.csv --method multivariate --threshold 0.15 --output drift.json
    # Parse result and fail if drift detected
    python -c "
    import json
    with open('drift.json') as f:
        result = json.load(f)
    if result['has_drift']:
        print(f'Drift detected! Score: {result[\"overall_drift_score\"]}')
        for col in result['column_results']:
            if col['has_drift']:
                print(f'  - {col[\"column\"]}: {col[\"score\"]}')
        exit(1)
    "
```

### 5. 재교육 트리거

```bash
# Check drift and trigger retraining if needed
if truthound ml drift train.csv prod.csv --method multivariate --threshold 0.2; then
  echo "No significant drift"
else
  echo "Drift detected, triggering retraining"
  python retrain_model.py
fi
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류 (잘못된 인수, 파일을 찾을 수 없음, 또는 다른 오류) |

> **참고**: 드리프트 감지 결과가 출력에 보고되지만 종료 코드에는 영향을 미치지 않습니다. `--output result.json`을 사용하여 JSON 출력을 저장하고 CI/CD 결정을 위해 `has_drift` 필드를 구문 분석합니다.

## 관련 명령

- [`compare`](../core/compare.md) - 통계 드리프트 감지
- [`ml anomaly`](anomaly.md) - 이상 감지
- [`ml learn-rules`](learn-rules.md) - 검증 규칙 알아보기

## 관련 문서

- [통계 기법](../../concepts/statistical-methods.md)
- [고급 기능](../../concepts/advanced.md)
- [ML 모델 모니터링](../../guides/ml-monitoring.md)

## Python 개념 드리프트

`ConceptDriftDetector`의 기본값은 `method="correlation"`입니다. Python/MCP 모델의 `ddm`, `adwin`, `page_hinkley`는 `truthound[drift]`로 설치하는 실제 River 탐지기를 실행합니다. 이 옵션은 CLI `--method` 값이 아닙니다. 숫자 `stream_column` 또는 `prediction_column`과 `target_column`을 지정합니다. 후자는 분류 오류(정답 0, 오답 1)를 생성합니다. DDM은 이진 오류만 받습니다. 누락 열, null, 비유한 값, 최소 크기 미달 윈도는 명시적으로 실패합니다.

```python
from truthound.ml import ConceptDriftDetector

model = ConceptDriftDetector(method="ddm", stream_column="error",
                             reference_window=1000, detection_window=1000)
model.fit(reference.lazy())
result = model.predict(current.lazy())
```

스트림 비교는 입력 순서를 유지하며 마지막 `reference_window`, `detection_window`행을 사용합니다. 각 윈도는 `min_samples_per_window`행 이상이어야 합니다. 매 비교마다 새 탐지기에 기준 윈도를 재생하고 현재 윈도의 경보를 집계하므로 호출 간 온라인 세션을 누적하지 않습니다. 점수는 경보 여부(0 또는 1)이며 보정된 확률을 제공하지 않아 confidence는 0입니다. details에는 표본·경보 수와 선택된 현재 윈도 내 최초 경보의 0 기반 위치가 담깁니다. 스트림은 `sample_size` 대신 전용 윈도 크기를 사용하며, 일반 상관관계 임계값과 gradual/sudden 분류는 River 경보를 제어하지 않습니다.

DDM은 `min_window`, `warning_threshold`, `drift_threshold`를 사용합니다. ADWIN은 `min_window`를 유예 기간으로 사용하고 `adwin_delta`, `adwin_clock`, `adwin_max_buckets`, `adwin_min_window_length`를 적용합니다. Page-Hinkley는 `min_window`, `page_hinkley_delta`, `page_hinkley_threshold`, `page_hinkley_alpha`, `page_hinkley_mode`(`up`, `down`, `both`)를 적용합니다. 실제 [DDM](https://riverml.xyz/latest/api/drift/binary/DDM/), [ADWIN](https://riverml.xyz/latest/api/drift/ADWIN/), [Page-Hinkley](https://riverml.xyz/latest/api/drift/PageHinkley/) 계약을 참고하세요.

저장 모델에는 기준 윈도와 설정이 들어가며 River 객체의 pickle은 포함하지 않습니다. 재학습 실패 시 기존 학습 모델을 보존합니다. 버전 1 개념 모델은 method 표기와 무관하게 상관관계를 계산했으므로 복원 시 `correlation`으로 매핑하여 기존 동작을 유지합니다. 새 스트림 모델은 입력 열을 명시해야 합니다.
