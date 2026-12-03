# truthound compare

두 데이터 세트를 비교하고 데이터 드리프트를 검색합니다. 이 명령은 기준선과 현재 데이터 세트 간의 분포 변경을 식별합니다.

## 입력 검증

Core `truthound.drift.compare`와 MCP 비교는 명시한 임계값 `0`을 유지하며
`None`인 경우에만 기본값을 선택합니다. 임계값은 유한한 비음수여야 하고 p-value
탐지기는 추가로 `1` 이하여야 합니다. 표본 크기는 양의 정수이며 소스를 읽기 전에
검증합니다. 지정한 열은 중복 없이 양쪽 데이터에 모두 있어야 하며 기본 열 순서는
기준 데이터 순서를 따릅니다. 네이티브 탐지기는 null을 제외하지만 숫자 NaN·무한대는
드리프트 없음으로 처리하지 않고 명시적으로 실패합니다.
히스토그램 구간 수는 양의 정수, Energy/MMD 표본 상한은 2 이상이어야 합니다.
MMD 커널은 `rbf`·`linear`·`polynomial`만 허용하고 지정한 bandwidth는 유한한
양수여야 합니다. 설정 변경 후 탐지할 때도 다시 검증합니다. KS는 값마다 전체 행을
재탐색하지 않고 정렬된 경험분포를 순회하며 기존 점근 p-value 근사는 유지합니다.

## 명령 구문

```bash
truthound compare <baseline> <current> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `baseline` | 예 | 기준선(참조) 데이터 파일의 경로 |
| `current` | 예 | 비교할 현재 데이터 파일의 경로 |

## 데이터 소스 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--source-config` | `--sc` | None | 듀얼 소스 비교를 위한 데이터 소스 설정 파일(JSON/YAML) 경로 |
| `--source-name` | | None | 데이터 소스에 사용할 레이블 |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--columns` | `-c` | 전체 | 비교할 콤마로 구분된 열 |
| `--method` | `-m` | `auto` | 검출 방법 ([검출 방법](#detection-methods) 참조) |
| `--threshold` | `-t` | 자동 | 사용자 정의 드리프트 임계값 |
| `--sample-size` | `--sample` | None | 대규모 데이터 세트의 샘플 크기(무작위 샘플링) |
| `--format` | `-f` | `console` | 출력 형식(console, json) |
| `--output` | `-o` | None | 출력 파일 경로 |
| `--strict` | | `false` | 드리프트가 감지되면 코드 1로 종료 |

**사용 가능한 방법**: `auto`, `ks`, `psi`, `chi2`, `js`, `kl`, `wasserstein`, `cvm`, `anderson`, `hellinger`, `bhattacharyya`, `tv`, `energy`, `mmd`

## 설명

`compare` 명령은 통계 분포를 비교하여 데이터 드리프트를 감지합니다.

1. **분포 비교**: 데이터 세트 간의 값 분포 비교
2. **통계 시험**: 데이터 유형에 따라 적절한 테스트 적용
3. **임계값 평가**: 변경이 중요한지 여부를 결정합니다
4. **컬럼별 분석**: 각 열에 대한 보고서 표류

자료 드리프트는 나타낼 수 있습니다:
- 파이프라인의 데이터 품질 문제
- 소스 시스템의 변화
- 성능 저하 위험 모델링
- 비즈니스 논리 또는 비즈니스 논리의 변화

## 예제

### 기본 비교

```bash
truthound compare baseline.csv current.csv
```

출력:
```
Drift Detection Report
======================
Baseline: baseline.csv (10,000 rows)
Current: current.csv (12,000 rows)

Column Results
──────────────────────────────────────────────────────────────────
Column          Method    Score     Threshold   Drift Detected
──────────────────────────────────────────────────────────────────
age             KS        0.045     0.05        No
income          KS        0.156     0.05        Yes ⚠️
category        Chi2      0.023     0.05        No
region          Chi2      0.234     0.05        Yes ⚠️
score           PSI       0.089     0.10        No
──────────────────────────────────────────────────────────────────

Summary:
  Total Columns: 5
  Drift Detected: 2
  Status: DRIFT DETECTED
```

### 특정 열

선택한 열만 비교:

```bash
truthound compare baseline.csv current.csv -c age,income,score
```

### 특정 방법

특정 감지 방법을 강제 적용:

```bash
# Kolmogorov-Smirnov test
truthound compare baseline.csv current.csv --method ks

# Population Stability Index
truthound compare baseline.csv current.csv --method psi

# Chi-squared test (for categorical)
truthound compare baseline.csv current.csv --method chi2

# Jensen-Shannon divergence
truthound compare baseline.csv current.csv --method js

# Kullback-Leibler divergence
truthound compare baseline.csv current.csv --method kl

# Wasserstein (Earth Mover's) distance
truthound compare baseline.csv current.csv --method wasserstein

# Cramér-von Mises test
truthound compare baseline.csv current.csv --method cvm

# Anderson-Darling test
truthound compare baseline.csv current.csv --method anderson

# Hellinger distance
truthound compare baseline.csv current.csv --method hellinger

# Bhattacharyya distance
truthound compare baseline.csv current.csv --method bhattacharyya

# Total Variation distance
truthound compare baseline.csv current.csv --method tv

# Energy distance
truthound compare baseline.csv current.csv --method energy

# Maximum Mean Discrepancy (MMD)
truthound compare baseline.csv current.csv --method mmd
```

### 대용량 데이터셋 샘플링

큰 데이터 세트의 경우 샘플링을 사용하여 더 빠른 비교를하십시오.

```bash
# Sample 10,000 rows from each dataset
truthound compare big_train.csv big_prod.csv --sample-size 10000

# Combine with method and threshold
truthound compare large_baseline.parquet large_current.parquet \
    --sample-size 50000 --method psi --threshold 0.15
```

### 사용자 지정 임계값

사용자 정의 드리프트 임계값 설정:

```bash
truthound compare baseline.csv current.csv --threshold 0.1
```

### 엄격한 모드 (CI/CD)

표류가 감지되면 코드 1을 종료하십시오.

```bash
truthound compare baseline.csv current.csv --strict
```

### JSON 출력

```bash
truthound compare baseline.csv current.csv --format json -o drift_report.json
```

출력 파일:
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
  "has_drift": true,
  "column_results": [
    {
      "column": "age",
      "method": "ks",
      "score": 0.045,
      "threshold": 0.05,
      "p_value": 0.23,
      "has_drift": false
    },
    {
      "column": "income",
      "method": "ks",
      "score": 0.156,
      "threshold": 0.05,
      "p_value": 0.001,
      "has_drift": true
    }
  ],
  "summary": {
    "total_columns": 5,
    "drift_columns": 2,
    "drift_ratio": 0.4
  }
}
```

## 검출 방법 <span id="detection-methods"></span>

### 자동 선택 (`auto`)

기본 `auto` 메서드는 데이터 형식에 따라 최상의 테스트를 선택합니다.

| 데이터 형식 | 메서드 선택됨 |
|-----------|-----------------|
| 연속 숫자 | 콜모고로프-스미르노프 (KS) |
| 범주형 (몇 가지 값) | 치 제곱 |
| 여러 값(Many Values) | 젠슨-샤논 |
| 이진 | 치 제곱 |

### 콜모고로프-스미르노프 (`ks`)

최적: 연속 숫자 데이터

- 두 샘플이 동일한 분포에서 왔는지 테스트
- D-통계량(CDF 사이의 최대 거리)과 p-값을 반환합니다.
- 기본 임계값: 0.05 (D 통계)

```bash
truthound compare data1.csv data2.csv --method ks
```

### 인구 안정 지수 (`psi`)

용도: 모델 모니터링, 운영 ML

- 빈 사이의 인구 이동 측정
- 모델 모니터링을 위한 산업 표준
- 통역:
  - PSI < 0.1: 큰 변화 없음
  - PSI 0.1-0.25: 보통의 변화
  - PSI > 0.25: 중요한 변화

```bash
truthound compare train.csv production.csv --method psi
```

### 치-스퀘어 (`chi2`)

가장 적합한: Categorical data

- categorical distribution의 독립성을 검증하는 방법
- χ² 통계량과 p값을 반환합니다.
- 카테고리당 충분한 샘플 크기 필요

```bash
truthound compare categories_old.csv categories_new.csv --method chi2
```

### 젠슨 - 샤논 발산 (`js`)

용도: 모든 유통, 작은 샘플에 견고함

- 분포 유사도의 대칭 측정
- 범위: 0 (동일한) 에 1 (완전히 다른)
- 숫자 및 범주형 데이터 모두에 대해 작동합니다.

```bash
truthound compare data1.csv data2.csv --method js
```

### 쿨백-리바이버 차이 (`kl`)

최적 용도: 분포 간의 정보 손실 측정

- 비대칭 측도(KL(P||Q) ≠ KL(Q||P))
- 숫자 열만
- 통역:
  - KL < 0.1: 아주 유사한
  - KL 0.1-0.2: 온건한 다름
  - KL > 0.2: 중요한 차이

```bash
truthound compare baseline.csv current.csv --method kl
```

### 바서스타인 거리 (`wasserstein`)

최적: 분포 간의 직관적인 "작업" 측정

- 지구 이복의 거리 Earth Mover's Distance
- 숫자 열만
- 기준 표준 편차에 따라 정규화됨
- 물리적인 거리로 해석 가능

```bash
truthound compare baseline.csv current.csv --method wasserstein
```

### 크레이머 본 미제스 (`cvm`)

용도: 분포의 꼬리 차이 감지

- KS보다 꼬리 차이에 더 민감함
- 숫자 열만
- 반환 통계 및 p-값
- 기본 임계값: p-값 < 0.05

```bash
truthound compare baseline.csv current.csv --method cvm
```

### 앤더슨 - 달링 (`anderson`)

용도: 분포 꼬리 차이 강조

- 꼬리 편차에 가장 민감함
- 숫자 열만
- 반환 통계 및 p-값
- 극단적인 값 변화를 감지하는 데 유용함

```bash
truthound compare baseline.csv current.csv --method anderson
```

### 헬린저 거리 (`hellinger`)

최적: 확률 분포와 경계 있는 메트릭 비교

- 대칭 및 경계 [0, 1]
- 삼각형 불평등을 만족시킨다 (true metric)
- 숫자 및 범주형 데이터 모두에 대해 작동합니다.
- 범위: 0 (동일한) 에 1 (완전히 다른)

```bash
truthound compare baseline.csv current.csv --method hellinger
```

수학 정의: `H(P,Q) = (1/√2) × √(Σ(√p_i - √q_i)²)`

### 바타차리야 거리 (`bhattacharyya`)

용도: 분포 중첩 및 분류 범위 측정

- Bayes classification error 베이즈 분류 오류
- 숫자 및 범주형 데이터 모두에 대해 작동합니다.
- 범위는 [0, +∞)이며 0은 두 분포가 동일하다는 뜻입니다.
- Bhattacharyya 계수에 대한 자세한 내용

```bash
truthound compare baseline.csv current.csv --method bhattacharyya
```

수학 정의: `D_B(P,Q) = -ln(Σ√(p_i × q_i))`

### 총 변이 거리 (`tv`)

최적: 최대 확률 차이 측정

- 간단한 해석: "가장 큰 확률 차이"
- 대칭 및 경계 [0, 1]
- 삼각형의 불평등을 만족시킨다
- 숫자 및 범주형 데이터 모두에 대해 작동합니다.

```bash
truthound compare baseline.csv current.csv --method tv
```

수학 정의: `TV(P,Q) = (1/2) × Σ|p_i - q_i|`

### 에너지 거리 (`energy`)

최적의 대상: 위치 및 규모 차이 감지

- 삼각불평등 (Triangle Inequality)
- 배포본을 완전히 특성화합니다
- 숫자 열만
- 일관된 통계 테스트

```bash
truthound compare baseline.csv current.csv --method energy
```

수학 정의: `E(P,Q) = 2×E[|X-Y|] - E[|X-X'|] - E[|Y-Y'|]`

### 최대 평균 불일치 (`mmd`)

최상의 대상: 고차원 데이터와 커널 기반 비교

- 비모수적(밀도 추정 필요 없음)
- 높은 차원에서 잘 작동합니다.
- 숫자 열만
- 다양한 커널 지원 (RBF, 선형, 다항식)

```bash
truthound compare baseline.csv current.csv --method mmd
```

수학 정의: `MMD²(P,Q) = E[k(X,X')] + E[k(Y,Y')] - 2×E[k(X,Y)]`

## 방법 비교

| 방법 | 숫자 | 범주형 | 감도 | 사용 사례 |
|--------|---------|-------------|-------------|----------|
| KS | 좋은 정보 | 가난한 | 높음 | 통계적 테스트 |
| PSI | 좋은 | 좋은 | 중간 | ML 모니터링 |
| 치2 | 가난한 | 좋은 정보 | 중간 | 분류 변경 |
| JS | 좋은 | 좋은 | 낮음 | 일반 목적 |
| KL | 좋은 | 가난한 | 중간 | 정보 이론 |
| 바세르슈타인은 | 좋은 정보 | 가난한 | 중간 | 직관적인 거리 |
| CvM | 좋은 정보 | 가난한 | 높음 | 꼬리 감도 |
| 앤더슨 | 좋은 정보 | 가난한 | 가장 높음 | 극한 값 |
| 헬린저 | 좋은 | 좋은 | 중간 | 범위가 정해진 지표 |
| 바타차리야 | 좋은 | 좋은 | 중간 | 분류 경계 |
| TV | 좋은 | 좋은 | 중간 | 최대 확률 diff |
| 에너지 | 좋은 정보 | 가난한 | 높음 | 위치/규모 |
| MMD | 좋은 정보 | 가난한 | 높음 | 높은 차원 |

## 사용 사례

### 1. ML 모델 모니터링

운영에서 기능 드리프트 감지:

```bash
# Compare training data to production
truthound compare training_data.csv production_data.csv --method psi --strict
```

### 2. 데이터 파이프라인 검증

기준선에 대한 일일 데이터 검증:

```bash
# In CI/CD pipeline
truthound compare baseline/data.csv daily/$(date +%Y%m%d).csv --strict
```

### 3. A/B 테스트 검증

테스트 그룹이 비교되도록 합니다:

```bash
truthound compare control_group.csv treatment_group.csv -c demographic_features
```

### 4. 스키마 진화 탐지

데이터 분포의 변경 사항 감지:

```bash
truthound compare last_week.parquet this_week.parquet --format json -o weekly_drift.json
```

## CI/CD 연동

### GitHub 액션

```yaml
- name: Check Data Drift
  run: |
    truthound compare baseline.csv production.csv --strict --format json -o drift.json

- name: Upload Drift Report
  if: failure()
  uses: actions/upload-artifact@v4
  with:
    name: drift-report
    path: drift.json
```

### 예약 모니터링

```yaml
# Run daily drift check
schedule:
  - cron: '0 6 * * *'

jobs:
  drift-check:
    steps:
      - name: Download baseline
        run: aws s3 cp s3://bucket/baseline.parquet baseline.parquet

      - name: Download latest data
        run: aws s3 cp s3://bucket/latest.parquet latest.parquet

      - name: Check drift
        run: truthound compare baseline.parquet latest.parquet --strict
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 ( `--strict` 없이 발견 되는 드리프트 또는 드리프트 없음) |
| 1 | `--strict` 플래그로 탐지된 드리프트 |
| 2 | 사용 오류 (잘못된 인자) |

## 관련 명령

- [`check`](check.md) - 데이터 품질 검증
- [`profile`](profile.md) - 데이터 프로필 생성
- [`ml drift`](../ml/drift.md) - 고급 ML 기반 드리프트 감지

## 관련 문서

- [파이썬 API: `compare()`에서 `truthound.drift`](../../python-api/core-functions.md#compare-in-truthounddrift)
- [통계 기법](../../concepts/statistical-methods.md)
- [ML 드리프트 감지](../ml/drift.md)
