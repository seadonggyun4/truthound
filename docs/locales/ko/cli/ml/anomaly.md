# truthound ml anomaly

통계 및 기계 학습 방법을 사용하여 데이터의 이상 현상을 감지합니다.

## 명령 구문

```bash
truthound ml anomaly <file> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `file` | 예 | 데이터 파일 경로(CSV, JSON, Parquet, NDJSON, JSONL) |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--method` | `-m` | `zscore` | 검출 방법 (zscore, iqr, mad, isolation_forest) |
| `--contamination` | `-c` | `0.1` | 예상 이상 비율 (0.0-0.5) |
| `--columns` | | 모든 숫자 | 분석할 열(comma-separated) |
| `--sample` | `-s` | 모든 행 | 대규모 데이터 집합의 샘플 크기 |
| `--output` | `-o` | None | 출력 파일 경로 |
| `--format` | `-f` | `console` | 출력 형식(console, json) |

## 설명

`ml anomaly` 명령은 이상값과 비정상적인 데이터 포인트를 감지합니다.

1. 이상현상에 대한 **분석** 숫자 열
2. **적용** 선택 검출 방법
3. **보고서** 점수와 변칙 행
4. **제공** 열 수준 통계

## 검출 방법

### Z-점수 (`zscore`)

평균에서 크게 벗어나는 값을 검색합니다.

- **공식**: `z = (x - μ) / σ`
- **임계값**: 일반적으로 |z| > 3
- **권장 용도**: 일반적으로 분산된 데이터
- **제한**: 평균/std 계산에서 이상값에 민감함

```bash
truthound ml anomaly data.csv --method zscore
```

### 사분위 범위 (`iqr`)

IQR 울타리 외부의 값을 감지합니다.

- **공식**: `outlier if x < Q1 - 1.5*IQR or x > Q3 + 1.5*IQR`
- **IQR**: Q3 - Q1 (상대적 범위)
- **권장 용도**: 스큐드 분포
- **장점**: 극한 이상값에 대한 견고성

```bash
truthound ml anomaly data.csv --method iqr
```

### 중간 절대 편차 (`mad`)

강력한 중앙값 기반 통계를 사용하여 값을 검색합니다.

- **공식**: `MAD = median(|x - median(x)|)`
- **임계값**: |x - median| / MAD > 3.5
- **권장 용도**: 극단적인 이상값을 가진 데이터
- **장점**: 이상값에 가장 강력한

```bash
truthound ml anomaly data.csv --method mad
```

### 격리 숲 (`isolation_forest`)

머신러닝 기반 변칙 탐지

- **알고리즘**: 변칙을 격리하는 무작위의 숲
- **장점**: 복잡하고 다양한 변칙을 감지
- **권장 용도**: 고차원 데이터, 복잡한 패턴
- **매개변수**: `contamination` 제어 감도

```bash
truthound ml anomaly data.csv --method isolation_forest --contamination 0.05
```

## 예제

### 기본 이상 감지

```bash
truthound ml anomaly data.csv
```

출력:
```
Anomaly Detection Results (zscore)
==================================================
Total points: 10000
Anomalies found: 847
Anomaly ratio: 8.47%
Threshold used: 3.0000

Top anomalies:
  Index 4521: score=0.9800, confidence=98.00%
  Index 1234: score=0.9500, confidence=95.00%
  Index 7890: score=0.9200, confidence=92.00%
  ...
```

### 특정 열

선택한 열만 분석:

```bash
truthound ml anomaly data.csv --columns age,salary,score
```

### 사용자 정의 오염

예상 이상 비율을 조정:

```bash
# Expect 5% anomalies (more selective)
truthound ml anomaly data.csv --contamination 0.05

# Expect 20% anomalies (more inclusive)
truthound ml anomaly data.csv --contamination 0.2
```

### 통계 기법

```bash
# Z-score for normal distributions
truthound ml anomaly data.csv --method zscore

# IQR for skewed distributions
truthound ml anomaly data.csv --method iqr

# MAD for robust detection
truthound ml anomaly data.csv --method mad
```

### JSON 출력

```bash
truthound ml anomaly data.csv --format json -o anomalies.json
```

출력 파일(`anomalies.json`):
```json
{
  "file": "data.csv",
  "row_count": 10000,
  "method": "isolation_forest",
  "contamination": 0.1,
  "summary": {
    "total_anomalies": 847,
    "anomaly_ratio": 0.0847
  },
  "column_statistics": [
    {
      "column": "age",
      "anomaly_count": 234,
      "anomaly_ratio": 0.0234,
      "max_score": 0.95
    },
    {
      "column": "salary",
      "anomaly_count": 456,
      "anomaly_ratio": 0.0456,
      "max_score": 0.98
    }
  ],
  "anomalies": [
    {
      "row_index": 4521,
      "score": 0.98,
      "anomalous_columns": ["salary"],
      "values": {"salary": 999999}
    },
    {
      "row_index": 1234,
      "score": 0.95,
      "anomalous_columns": ["age"],
      "values": {"age": -5}
    }
  ]
}
```

## 방법 비교

| 방법 | 속도 | 강건함 | 다변량 | 권장 용도 |
|--------|-------|------------|--------------|----------|
| zscore | 빠른 | 낮음 | 아니요 | 일반 분포 |
| iqr | 빠른 | 중간 | 아니요 | 데이터 크기 조정 |
| mad | 빠른 | 높음 | 아니요 | 이상값이 있는 데이터 |
| isolation_forest | 중간 | 높음 | 예 | 복잡한 패턴 |

## 사용 사례

### 1. 데이터 품질 확인

```bash
# Find data entry errors
truthound ml anomaly customer_data.csv --method mad --format json -o errors.json
```

### 2. 사기 탐지

```bash
# Detect suspicious transactions
truthound ml anomaly transactions.csv --method isolation_forest --contamination 0.01
```

### 3. 센서 데이터 모니터링

```bash
# Find sensor malfunctions
truthound ml anomaly sensor_readings.csv --columns temperature,pressure --method zscore
```

### 4. CI/CD 파이프라인

```yaml
# GitHub Actions
- name: Check for Data Anomalies
  run: |
    truthound ml anomaly data.csv --method isolation_forest --format json -o anomalies.json
    # Check if anomaly ratio is too high
    python -c "
    import json
    with open('anomalies.json') as f:
        data = json.load(f)
    if data['summary']['anomaly_ratio'] > 0.15:
        print('Too many anomalies detected!')
        exit(1)
    "
```

## 성능

큰 데이터 집합의 경우 `--sample` 옵션을 사용하여 임의의 하위 집합을 처리합니다.

```bash
# Sample 100,000 rows for faster processing
truthound ml anomaly large_data.parquet --method isolation_forest --sample 100000

# Isolation Forest may be slow for very large files
# Consider using statistical methods for speed
truthound ml anomaly large_data.parquet --method iqr

# Combine sampling with any method
truthound ml anomaly large_data.parquet --method mad --sample 50000
```

샘플링은 재현성을 위해 고정된 시드(42)를 사용한다.

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류 (잘못된 인수, 파일을 찾을 수 없음, 또는 다른 오류) |

## 관련 명령

- [`ml drift`](drift.md) - 데이터 드리프트 감지
- [`ml learn-rules`](learn-rules.md) - 검증 규칙 알아보기
- [`check`](../core/check.md) - 규칙 기반 유효성 검사

## 관련 문서

- [통계 기법](../../concepts/statistical-methods.md)
- [고급 기능](../../concepts/advanced.md)
