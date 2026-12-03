# 통계 기법

이 문서는 드리프트 감지, 변칙 탐지 및 분포 분석을 위해 Truthound에 사용된 통계 방법에 대한 포괄적인 참조를 제공합니다.

---

## 목차

1. [개요](#1-overview)
2. [드리프트 감지 방법](#2-drift-detection-methods)
3. [이상 감지 방법](#3-anomaly-detection-methods)
4. [분포 분석](#4-distribution-analysis)
5. [통계적 임계값](#5-statistical-thresholds)
6. [방법 선택 가이드](#6-method-selection-guide)
7. [수학 기초](#7-mathematical-foundations)
8. [참고 자료](#8-references)

---

## 1. 개요 <span id="1-overview"></span>

Truthound은 데이터 품질 검증을 위한 통계적 방법 모음을 구현합니다.

| 분류 | 메서드 | 주요 사용 사례 |
|----------|---------|------------------|
| 드리프트 감지 | 14 가지 방법 (자동, ks, psi, chi2, js, kl, wasserstein, cvm, anderson, hellinger, bhattacharyya, TV, 에너지, mmd) | 데이터 세트 간의 분포 비교 |
| 이상 탐지 | 여러 방법 | 이상치 및 이상치 식별 |
| 분포 분석 | 다양한 방법 | 통계적 특성 |

모든 방법은 Polars LazyFrame 실행에 최적화되어 있어 대규모 데이터 세트를 효율적으로 처리할 수 있습니다.

달리 명시되지 않는 한, 아래의 드리프트 예는 다음과 같이 가정합니다 :

```python
from truthound.drift import compare
```

---

## 2. 드리프트 감지 방법 <span id="2-drift-detection-methods"></span>

### 2.1 콜모고로프-스미르노프 시험 (KS)

Kolmogorov-Smirnov 테스트는 두 경험적 누적 분포 함수 사이의 최대 거리를 측정합니다.

**수학 정의**:

```
D = max|F₁(x) - F₂(x)|
```

여기서 F₁과 F₂는 두 표본의 경험적 누적분포함수입니다.

**사용법**:

```python
# KS test requires numeric columns
drift = compare(baseline, current, method="ks", columns=["age", "salary", "score"])
```

> **참고 :** KS 테스트는 숫자 열에서만 작동합니다. 혼합 데이터 형식은 `method="auto"`을 사용합니다.

**특성**:

| 가로 | 설명 |
|--------|-------------|
| 열 종류 | **수치형만 지원** |
| 권장 용도 | 연속형 수치 분포 |
| 감도 | 모양과 위치 차이 |
| 출력 | D 통계량(0~1), p값 |
| 임계값 | p값이 0.05 미만이면 드리프트가 감지된 것으로 봅니다 |

**통역**:

| p값 | 통역 |
|---------|----------------|
| p < 0.05 | 통계적으로 유의한 차이(귀무가설 기각) |
| p >= 0.05 | 통계적으로 유의한 차이 없음 |

### 2.2 모집단 안정성 지수(PSI)

PSI는 변수의 분포가 두 샘플 사이에서 얼마나 변화했는지를 정량화합니다. 신용 점수 및 모델 모니터링에 널리 사용됩니다.

**수학 정의**:

```
PSI = Σ (Pᵢ - Qᵢ) × ln(Pᵢ / Qᵢ)
```

여기서 파이와 치(Qi)는 기준선과 현재 분포에 대한 빈 i의 비율입니다.

**사용법**:

```python
# PSI requires numeric columns
drift = compare(baseline, current, method="psi", columns=["age", "salary", "score"])
```

> **참고 :** PSI는 숫자 열에서만 작동합니다. 혼합 데이터 형식은 `method="auto"`을 사용합니다.

**통역**:

| PSI 값 | 통역 | 작업 |
|-----------|----------------|--------|
| < 0.1 | 유의한 변화 없음 | 필요 없음 |
| 0.1 - 0.25 | 중간 정도의 변화 | 모니터 Closer |
| > 0.25 | 뚜렷한 변화 | 조사 필요 |

**특성**:
- **숫자 열만**
- 자동적인 decile binning
- 0으로 나누지 않도록 평활화 적용
- 모델 모니터링을 위한 산업 표준

### 2.3 카이제곱 검정

카이-스퀘어 테스트는 관찰된 주파수와 예상되는 범주적 주파수 사이의 독립성을 평가합니다.

**수학 정의**:

```
χ² = Σ (Oᵢ - Eᵢ)² / Eᵢ
```

여기서 Oi 는 관측된 주파수이고 Ei 는 예상된 주파수이다.

**사용법**:

```python
drift = compare(baseline, current, method="chi2")
```

**특성**:

| 가로 | 설명 |
|--------|-------------|
| 권장 용도 | 범주형 변수 |
| 출력 | χ² 통계량과 p값 |
| 자유 의 정도 | k - 1 (k는 카테고리의 수) |

### 2.4 젠슨-샤논 분기 (JS)

Jensen-Shannon 발산은 KL 발산의 대칭적이고 부드럽게 된 버전입니다.

**수학 정의**:

```
JS(P||Q) = 0.5 × KL(P||M) + 0.5 × KL(Q||M)
```

여기서 M = 0.5 × (P + Q)입니다.

**사용법**:

```python
drift = compare(baseline, current, method="js")
```

**통역**:

| JS 값 | 통역 |
|----------|----------------|
| JS ≈ 0 | 분포는 동일합니다. |
| JS < 0.1 | 매우 유사한 분포 |
| 0.1 <= JS < 0.3 | 중간 정도의 차이 |
| JS >= 0.3 | 통계적으로 유의한 차이 |

**속성**:
- **대칭**: JS(P||Q) = JS(Q||P)
- **경계**: 0 <= JS <= 1 (로그 베이스 2 사용 시)
- **지표**: JS의 제곱근이 유효한 거리 메트릭

### 2.5 쿨백-리블러 분기 (KL)

KL 발산은 한 분포를 다른 분포와 근사할 때 정보 손실을 측정합니다.

**수학 정의**:

```
KL(P||Q) = Σ P(x) × log(P(x) / Q(x))
```

**사용법**:

```python
# KL divergence requires numeric columns
drift = compare(baseline, current, method="kl", columns=["age", "salary", "score"])
```

> **참고 :** KL 발산은 숫자 열에서만 작동합니다. 범주형 데이터 또는 대칭 발산의 경우 `method="js"`(Jensen-Shannon)을 사용합니다.

**통역**:

| KL 가치 | 통역 |
|----------|----------------|
| KL ≈ 0 | 분포는 동일합니다. |
| KL < 0.1 | 매우 유사한 분포 |
| 0.1 <= KL < 0.2 | 중간 정도의 차이 |
| KL >= 0.2 | 통계적으로 유의한 차이 |

**속성**:
- **비대칭**: KL(P||Q) ≠ KL(Q||P)
- **음이 아닌**: KL >= 0, KL = 0 iff P = Q 인 경우
- **무제한**: P(x) > 0인 지점에서 Q(x) = 0이면 무한대가 될 수 있습니다.
- **숫자 열만**

### 2.6 바서슈타인 거리 (흙 옮기기 거리(Earth Mover’s Distance))

Wasserstein 거리는 다른 한 분포로 변환하는 데 필요한 최소 "작업"을 측정합니다.

**수학 정의 (1D 케이스)**:

```
W(P, Q) = ∫|F_P(x) - F_Q(x)| dx
```

여기서 F_P 및 F_Q은 누적 분포 함수입니다.

**사용법**:

```python
# Wasserstein distance requires numeric columns
drift = compare(baseline, current, method="wasserstein", columns=["age", "salary", "score"])
```

> **참고 :** Wasserstein 거리는 숫자 열에서만 작동합니다. 통계는 비교를 위해 기준 표준 편차에 의해 정규화됩니다.

**통역**:

| 정상화된 바세르슈타인은 | 통역 |
|------------------------|----------------|
| W < 0.05 | 매우 유사한 분포 |
| 0.05 <= W < 0.1 | 작은 변화 |
| 0.1 <= W < 0.2 | 중간 정도의 변화 |
| W >= 0.2 | 뚜렷한 변화 |

**특성**:
- **숫자 열만**
- 삼각불평등 (Triangle Inequality)
- 두 분포의 지지집합이 겹치지 않아도 의미가 있음
- 확률 질량을 이동하기 위해 필요한 "작업"으로 해석 가능
- 스케일 독립성을 위한 기준 표준 편차에 의해 정규화됨

### 2.7 크레이머 본 시험

크레이머 본 미제스는 CDF 간의 제곱 차이를 통합하는 KS의 대안이다.

**수학 정의**:

```
ω² = ∫[Fₙ(x) - F(x)]² dF(x)
```

**사용법**:

```python
# Cramér-von Mises test requires numeric columns
drift = compare(baseline, current, method="cvm", columns=["age", "salary", "score"])
```

> **참고 :** Cramér-von Mises 테스트는 숫자 열에서만 작동하며 각 데이터 세트에 최소 2개의 샘플이 필요합니다.

**특성**:

| 가로 | 설명 |
|--------|-------------|
| 열 종류 | **수치형만 지원** |
| 권장 용도 | 전체 분포 모양에서 차이점 감지 |
| 감도 | KS보다 꼬리 차이에 더 민감함 |
| 출력 | ω² 통계량, p값 |
| 임계값 | p값이 0.05 미만이면 드리프트가 감지된 것으로 봅니다 |

### 2.8 앤더슨 달링 테스트

Anderson-Darling 테스트는 분포의 꼬리에 더 많은 무게를줍니다.

**수학 정의**:

```
A² = -n - (1/n) × Σ (2i-1) × [ln(F(xᵢ)) + ln(1-F(x_{n+1-i}))]
```

**사용법**:

```python
# Anderson-Darling test requires numeric columns
drift = compare(baseline, current, method="anderson", columns=["age", "salary", "score"])
```

> **참고 :** Anderson-Darling 검정은 숫자 열에만 적용되며, 각 데이터셋에 표본이 2개 이상 필요합니다.

**특성**:

| 가로 | 설명 |
|--------|-------------|
| 열 종류 | **수치형만 지원** |
| 권장 용도 | 분포 꼬리의 차이 감지 |
| 감도 | KS 또는 CvM보다 꼬리 편차에 더 민감합니다. |
| 출력 | A² 통계량, p값 |
| 임계값 | p값이 0.05 미만이면 드리프트가 감지된 것으로 봅니다 |

**통역** (임계 값 기준) :

| p값 | 통역 |
|---------|----------------|
| p > 0.25 | 통계적으로 유의한 차이 없음 |
| 0.05 < p <= 0.25 | 차이의 약한 증거 |
| 0.01 < p <= 0.05 | 차이의 적당한 증거 |
| p <= 0.01 | 차이의 강력한 증거 |

### 2.9 헬린저 거리

Hellinger 거리는 바람직한 메트릭 속성을 갖는 두 확률 분포 사이의 유사성을 측정합니다.

**수학 정의**:

```
H(P, Q) = (1/√2) × √(Σ(√pᵢ - √qᵢ)²)
```

여기서 pᵢ와 qᵢ는 각각 범주 또는 구간 i에 해당하는 확률입니다.

**사용법**:

```python
drift = compare(baseline, current, method="hellinger")
```

**통역**:

| 헬린저 | 통역 |
|-----------------|----------------|
| H = 0 | 분포는 동일합니다. |
| H < 0.1 | 매우 유사한 분포 |
| 0.1 <= H < 0.2 | 중간 정도의 차이 |
| H >= 0.2 | 통계적으로 유의한 차이 |
| H = 1 | 분포는 겹치지 않음 |

**특성**:

| 가로 | 설명 |
|--------|-------------|
| 열 종류 | **수치형 및 범주형** |
| 범위 | 경계 [0, 1] |
| 대칭 | 대칭: H (P, Q) = H (Q의 P) |
| 지표 | 삼각불평등 (Triangle Inequality) |
| 관계 | H(P,Q) = √(1 - BC(P,Q)). 여기서 BC는 바타차리야 계수입니다. |

### 2.10 바트타차리야 거리

바타차리야 거리는 두 확률분포의 겹침 정도를 측정하며, 분류 오차의 경계와 관련이 있습니다.

**수학 정의**:

```
D_B(P, Q) = -ln(BC(P, Q))
BC(P, Q) = Σ√(pᵢ × qᵢ)  (Bhattacharyya coefficient)
```

**사용법**:

```python
drift = compare(baseline, current, method="bhattacharyya")
```

**통역**:

| 바타차리야 거리 | 통역 |
|------------------------|----------------|
| D_B ≈ 0 | 분포는 동일합니다. |
| D_B < 0.1 | 매우 유사한 분포 |
| 0.1 <= D_B < 0.2 | 중간 정도의 차이 |
| D_B >= 0.2 | 통계적으로 유의한 차이 |

**특성**:

| 가로 | 설명 |
|--------|-------------|
| 열 종류 | **수치형 및 범주형** |
| 범위 | [0, +∞) |
| BC 계수 | 경계 [0, 1] (세부적으로보고) |
| 적용 | Bayes classification error 베이즈 분류 오류 |
| 관계 | 헬링거 거리와의 관계: H² = 1 - BC |

### 2.11 총 변이 거리

총 변동(TV) 거리는 두 분포 사이의 확률의 최대 차이를 측정합니다.

**수학 정의**:

```
TV(P, Q) = (1/2) × Σ|pᵢ - qᵢ| = max_A |P(A) - Q(A)|
```

**사용법**:

```python
drift = compare(baseline, current, method="tv")
# or
drift = compare(baseline, current, method="total_variation")
```

**통역**:

| TV 값 | 통역 |
|----------|----------------|
| TV = 0 | 분포는 동일합니다. |
| TV < 0.1 | 매우 유사한 분포 |
| 0.1 <= TV < 0.2 | 중간 정도의 차이 |
| TV >= 0.2 | 통계적으로 유의한 차이 |
| TV = 1 | 두 분포의 지지집합이 전혀 겹치지 않음 |

**특성**:

| 가로 | 설명 |
|--------|-------------|
| 열 종류 | **수치형 및 범주형** |
| 범위 | 경계 [0, 1] |
| 대칭 | 대칭: 텔레비젼 (P, Q) = 텔레비젼 (Q, P) |
| 지표 | 삼각불평등 (Triangle Inequality) |
| 통역 | "어떤 사건에서든 가능한 가장 큰 확률 차이" |

**헬린저와의 관계**:

```
H²(P,Q) ≤ TV(P,Q) ≤ √2 × H(P,Q)
```

### 2.12 에너지 거리

에너지 거리는 분포의 평등성을 특성화하고 바람직한 미터 특성을 갖는 통계적 거리입니다.

**수학 정의**:

```
E(P, Q) = 2×E[|X-Y|] - E[|X-X'|] - E[|Y-Y'|]
```

여기서 X, X' ~ P 및 Y' ~ Q는 독립적인 샘플이다.

**사용법**:

```python
# Energy distance requires numeric columns
drift = compare(baseline, current, method="energy", columns=["age", "salary"])
```

> **참고 :** 에너지 거리는 숫자 열에서만 작동합니다.

**통역**:

| 정상화된 에너지 | 통역 |
|-------------------|----------------|
| E ≈ 0 | 분포는 동일합니다. |
| E < 0.1 | 매우 유사한 분포 |
| 0.1 <= E < 0.2 | 중간 정도의 차이 |
| E >= 0.2 | 통계적으로 유의한 차이 |

**특성**:

| 가로 | 설명 |
|--------|-------------|
| 열 종류 | **수치형만 지원** |
| 범위 | [0, +∞), 합동 표준편차로 정규화 |
| 지표 | 삼각불평등 (Triangle Inequality) |
| 일관성 | E(P,Q) = 0 P = Q 인 경우에만 |
| 계산 | 정확한 계산은 O(n²)이며, 계산량을 줄이려면 부분 표본을 사용할 수 있습니다. |

### 2.13 최대 평균 차이(MMD)

최대 평균 차이(Maximum Mean Discrepancy)는 재현 커널 힐베르트 공간(RKHS)에서 분포를 비교하는 커널 기반 거리 측정값입니다.

**수학 정의**:

```
MMD²(P, Q) = E[k(X,X')] + E[k(Y,Y')] - 2×E[k(X,Y)]
```

여기서 k는 커널 함수이다(기본값: Gaussian RBF kernel).

**사용법**:

```python
# MMD requires numeric columns
drift = compare(baseline, current, method="mmd", columns=["feature1", "feature2"])
```

> **참고 :** MMD는 숫자 열에서만 작동합니다.

**커널 설정** (API를 통해 구성 가능):

| 커널 | 공식 | 권장 용도 |
|--------|---------|----------|
| RBF (기본값) | k(x,y) = exp(-γ‖x-y‖²) | 일반 목적 |
| 선형 | k(x,y) = x·y | 선형 차이 |
| 다항식 | k(x,y) = (1 + x·y)² | 비선형 패턴 |

**통역**:

| MMD 가치 | 통역 |
|-----------|----------------|
| MMD ≈ 0 | 분포는 동일합니다 (RKHS) |
| MMD < 0.1 | 매우 유사한 분포 |
| 0.1 <= MMD < 0.2 | 중간 정도의 차이 |
| MMD >= 0.2 | 통계적으로 유의한 차이 |

**특성**:

| 가로 | 설명 |
|--------|-------------|
| 열 종류 | **수치형만 지원** |
| 범위 | [0, +∞) |
| 비모수 | 밀도 추정이 필요 없음 |
| 높은 차원 | 밀도 추정이 실패하는 곳에서 잘 작동합니다. |
| 대역폭 | 중간 휴리스틱 또는 사용자 지정을 통해 자동 선택 |
| 계산 | O(n²). 부분 표본을 사용하면 계산량을 줄일 수 있습니다. |

### 현재 사용 가능한 방법 요약

| 방법 | `truthound.drift.compare()` | ML API에서 | 열 종류 |
|--------|:--------------:|:------:|-------------|
| `auto` | ✅ | - | 모든 (자동 선택) |
| `ks` | ✅ | - | 수치형만 지원 |
| `psi` | ✅ | ✅ | 수치형만 지원 |
| `chi2` | ✅ | - | 범주형 |
| `js` | ✅ | ✅ (`jensen_shannon`) | 모두 |
| `kl` | ✅ | - | 수치형만 지원 |
| `wasserstein` | ✅ | ✅ | 수치형만 지원 |
| `cvm` | ✅ | - | 수치형만 지원 |
| `anderson` | ✅ | - | 수치형만 지원 |
| `hellinger` | ✅ | - | 모두 |
| `bhattacharyya` | ✅ | - | 모두 |
| `tv` | ✅ | - | 모두 |
| `energy` | ✅ | - | 수치형만 지원 |
| `mmd` | ✅ | - | 수치형만 지원 |

---

## 3. 변칙 검출 방법 <span id="3-anomaly-detection-methods"></span>

### 3.1 Z 점수 방법

Z-score는 평균에서의 표준 편차를 기반으로 이상값을 식별합니다.

**수학 정의**:

```
z = (x - μ) / σ
```

**사용법**:

```python
from truthound.ml import ZScoreAnomalyDetector

detector = ZScoreAnomalyDetector(threshold=3.0)
detector.fit(df)
result = detector.detect(df)
```

**특성**:

| 가로 | 설명 |
|--------|-------------|
| 권장 용도 | 정상적으로 분산된 데이터 |
| 임계값 | 일반적으로 |z| 3 이상 (정상 데이터의 0.3 %) |
| 가정 | 데이터가 정규분포에 근사 |

### 3.2 사분위 범위 (IQR)

IQR 방법은 이상치 경계를 정의하기 위해 사분위수를 사용합니다.

**수학 정의**:

```
IQR = Q3 - Q1
Lower Bound = Q1 - k × IQR
Upper Bound = Q3 + k × IQR
```

**사용법**:

```python
from truthound.ml import IQRAnomalyDetector

detector = IQRAnomalyDetector(multiplier=1.5)
```

**매개변수**:

| k 값 | 설명 |
|---------|-------------|
| 1.5 | 표준 이상치 |
| 3.0 | 극단적 인 이상치 |

**특성**:
- 특정 분포를 가정하지 않으며 극단값에 강건함
- 대칭 또는 대략 대칭 분포에 가장 적합
- 극단적인 이상치에 대한 내성

### 3.3 수정 Z 점수 (MAD)

수정된 Z-점수는 견고성을 위해 중간 절대 편차를 사용합니다.

**수학 정의**:

```
MAD = median(|xᵢ - median(x)|)
M = 0.6745 × (xᵢ - median(x)) / MAD
```

**사용법**:

```python
from truthound.ml import MADAnomalyDetector

detector = MADAnomalyDetector(threshold=3.5)
```

**특성**:
- 이상치에 대한 내성이 높음
- 임계값: μMΩ > 3.5 전형적으로

### 3.4 격리 숲

격리 숲은 무작위 재귀 분할에 의해 이상을 분리합니다.

**원칙**: 이례적인 것들은 분리하기가 더 쉽고, 분할이 더 적게 필요하다.

**이례적인 점수**:

```
s(x, n) = 2^(-E(h(x)) / c(n))
```

위치:
- h(x)는 관측값 x의 경로 길이입니다.
- c(n)는 n개 샘플의 평균 경로 길이입니다.
- E(h(x))는 경로 길이의 기댓값입니다.

**사용법**:

```python
from truthound.ml import IsolationForestDetector

detector = IsolationForestDetector(
    contamination=0.1,
    n_estimators=100
)
detector.fit(df)
result = detector.detect(df)
```

**통역**:

| 점수 | 통역 |
|-------|----------------|
| s ≈ 1 | 이례적인 |
| s ≈ 0.5 | 보통 |
| s < 0.5 | 확실히 정상 |

**특성**:
- 선형 시간 복잡도 O(n)
- 고차원 데이터에 효과적

### 3.5 지역 이상 요소 (LOF)

LOF는 국소 밀도 편차에 따라 이상을 식별합니다.

**알고리즘**:
1. 각 점에 대한 k-최근접이웃 계산
2. 로컬 도달가능성 밀도(LRD) 계산
3. 점의 LRD를 이웃의 LRD와 비교

**공식**:

```
LOF(x) = (Σ LRD(neighbor) / LRD(x)) / k
```

**사용법**:

```python
from truthound.ml import LOFDetector

detector = LOFDetector(n_neighbors=20)
```

**통역**:

| LOF 가치 | 통역 |
|-----------|----------------|
| LOF ≈ 1 | Normal (이웃과 비슷한 밀도) |
| LOF > 1 | 이웃보다 낮은 밀도(잠재적 이상값) |
| LOF >> 1 | 뚜렷한 이상치 |

### 3.6 마할라노비스 거리

Mahalanobis 거리는 변수 간의 상관 관계를 설명합니다.

**수학 정의**:

```
D = √((x - μ)ᵀ × Σ⁻¹ × (x - μ))
```

위치:
- x는 관측 벡터
- μ는 평균 벡터입니다.
- Σ는 공분산 행렬입니다.

**사용법**:

```python
from truthound.ml import MahalanobisDetector

detector = MahalanobisDetector(threshold=3.0)
```

**특성**:
- 비활성
- 변수 간의 상관 관계 계산
- D²는 자유도 p인 카이제곱분포를 따릅니다.

### 3.7 추가적 이상법

| 방법 | 접근 | 권장 용도 |
|--------|----------|----------|
| `grubbs` | Grubbs 테스트 | 단일 변수 데이터의 단일 이상값 |
| `esd` | 일반화된 ESD | 단일 변수 데이터의 여러 이상값 |
| `dbscan` | 밀도 기반 클러스터링 | 임의 모양의 클러스터 |
| `svm` | 단일 클래스 SVM | 비선형 경계 |
| `autoencoder` | 재구성 오류 | 고차원, 복잡한 패턴 |
| `percentile` | 백분위수 범위 | 간단한 임계값 기반 감지 |
| `tukey` | Tukey 담은 | 강력한 통계적 범위 |

### 3.8 조합 방법

```python
from truthound.ml import EnsembleAnomalyDetector

ensemble = EnsembleAnomalyDetector(
    detectors=[zscore_detector, iqr_detector, iso_detector],
    voting_strategy="majority"  # or "unanimous", "any"
)
```

---

## 4. 분포 분석 <span id="4-distribution-analysis"></span>

### 4.1 정규성 검정

| 시험 | 방법 | 권장 용도 |
|------|--------|----------|
| 샤피로-윌크 | W 통계 | 작은 샘플 (n <5000) |
| 다고스티노-피어슨 | 왜도와 첨도 | 중간 샘플 |
| 콜모고로프-스미르노프 | CDF 비교 | 큰 샘플 |
| 앤더슨-달링 | 가중치 CDF | 일반 용도 |

### 4.2 기술 통계

```python
profile = th.profile(df)

# Available statistics per column:
# - count, null_count, null_ratio
# - mean, std, variance
# - min, max, range
# - q25, median (q50), q75
# - skewness, kurtosis
# - unique_count, unique_ratio
```

### 4.3 엔트로피 및 정보

**섀넌 엔트로피**:

```
H(X) = -Σ p(xᵢ) × log₂(p(xᵢ))
```

**사용법**:

```python
profile = th.profile(df)
# Entropy available in profile.columns[col].entropy
```

---

## 5. 통계적 임계값 <span id="5-statistical-thresholds"></span>

### 5.1 기본 임계값

| 방법 | 임계값 | 통역 |
|--------|-----------|----------------|
| Z 점수 | 3.0 | 표준편차의 3배 초과 |
| IQR | 1.5 | 외부 1.5 × IQR |
| MAD | 3.5 | 수정 Z점수가 3.5 초과 |
| LOF | 1.5 | LOF score > 1.5 |
| 고립 숲 | 0.1 | 상위 10% 이상 점수 |
| KS 시험 | 0.05 | p값 임계값 |
| PSI | 0.25 | 중요한 드리프트 임계값 |
| 카이제곱 | 0.05 | p값 임계값 |

### 5.2 임계값 구성

```python
# Drift detection with custom thresholds
drift = compare(
    baseline, current,
    method="psi",
    threshold=0.1  # More sensitive threshold
)

# Anomaly detection with custom thresholds
from truthound.ml import ZScoreAnomalyDetector

detector = ZScoreAnomalyDetector(threshold=2.5)  # More sensitive
```

---

## 6. 방법 선택 가이드 <span id="6-method-selection-guide"></span>

### 6.1 데이터 형식

| 데이터 형식 | 드리프트 방법 | 변칙적 방법 |
|-----------|--------------|----------------|
| 연속 | KS, Wasserstein, 에너지 | Z 점수, IQR의 고립 숲 |
| 범주형 | Chi-Square, JS, 헬린저, TV | 모드 편차, 범주 빈도 |
| 서수 | KS, 와서스타인 | IQR, 백분위 수 |
| 높은 차원 | MMD, 에너지 | 격리 숲, Autoencoder |
| 시계열 | 창과 KS | LOF, ARIMA 잔차 |
| 확률 분포 | Hellinger, 바트차리야, TV | - |

### 6.2 표본 크기에 의하여

| 표본 크기 | 추천 방법 |
|-------------|---------------------|
| n < 100 | 정확한 테스트, 부트 스트랩 |
| 100 < n < 10,000 | KS의 Chi 사각, Z 점수 |
| n > 10,000 | PSI, JS, 격리 숲 |
| n > 1,000,000 | 샘플링 방법, 스트리밍 |

### 6.3 민감성 요구 사항

| 요구 사항 | 메서드 |
|-------------|---------|
| 높은 감도 | 앤더슨-달링, MAD (낮은 임계값), 에너지 |
| 균형 | KS, PSI, IQR, 헬린저, TV |
| 낮은 오탐률 | 마할라노비스, 앙상블 투표, 바타차리야 |
| 진정한 metric이 필요하다. | 헬린저, TV, 에너지, MMD |

### 6.4 결정 트리

```
Is data continuous?
├─ Yes
│   ├─ Normally distributed? → Z-Score for anomaly, KS for drift
│   └─ Skewed/Unknown? → IQR for anomaly, PSI for drift
└─ No (Categorical)
    ├─ Few categories (< 20)? → Chi-Square, mode deviation
    └─ Many categories? → Frequency analysis, JS divergence

Is data high-dimensional?
├─ Yes (> 10 features) → Isolation Forest, MMD
└─ No → Standard univariate methods

Are there existing outliers?
├─ Yes → MAD, IQR (robust methods)
└─ No → Z-Score, Mahalanobis
```

---

## 7. 수학 기초 <span id="7-mathematical-foundations"></span>

### 7.1 경험적 분포 함수

경험적 CDF는 다음과 같이 정의됩니다.

```
F̂ₙ(x) = (1/n) × Σ 1_{Xᵢ ≤ x}
```

이것은 KS, CvM 및 Anderson-Darling 테스트의 기초를 형성합니다.

### 7.2 정보 이론의 기본

**엔트로피** 불확실성을 측정

```
H(X) = -Σ P(x) × log P(x)
```

**상대 엔트로피 (KL Divergence)**은 분포 차이를 측정합니다.

```
D_KL(P || Q) = Σ P(x) × log(P(x) / Q(x))
```

### 7.3 가설 검정 체계

통계적 테스트는 프레임워크를 따릅니다.

1. **귀무가설(H₀)**: 분포 사이에 차이가 없음
2. **대립가설(H₁)**: 분포가 다릅니다
3. **테스트 통계**: 데이터에서 계산
4. **p값**: 귀무가설 H₀에서 검정통계량을 관측할 확률
5. **결정 사항**: p값이 α(일반적으로 0.05)보다 작으면 H₀을 기각합니다.

### 7.4 다중 테스트 수정

여러 열을 테스트할 때:

| 방법 | 공식 | 사용 사례 |
|--------|---------|----------|
| 본페로니는 | α' = α / n | 보수적이고 독립적인 테스트 |
| 홀름 | 순차적 조정 | 덜 보수적 |
| 벤자민-호크버그 | FDR 통제 | 검사 수가 많으며 일부 오탐을 허용할 수 있는 경우 |

```python
# Truthound applies Benjamini-Hochberg by default for multiple columns
drift = compare(baseline, current, correction="bh")
```

---

## 8. 참조 <span id="8-references"></span>

1. Kolmogorov, A. N. (1933). "Sulla determinazione empirica di una legge di distribuzione". "그의 유산을 위해 만든 것"이라고 말했다.
2. Smirnov, N. (1948). "경험적 분포의 적합성을 추정하기위한 테이블"
3. 리우, F. T., 팅, KM, & 저우, ZH (2008). "절연 숲"
4. Breunig, M.M., et al. (2000). "LOF : 밀도 기반 로컬 이상치 식별"
5. Iglewicz, B., & Hoaglin, DC (1993). "이상자를 감지하고 처리하는 방법"
6. Kullback, S., & Leibler, RA (1951). "정보와 충분성에 관하여"
7. Lin, J. (1991). "섀넌 엔트로피에 기초한 다양성 측정"
8. Mahalanobis, P. C. (1936). "통계에서 일반화 된 거리에"
9. Vaserstein, L. N. (1969). "마코프는 공간의 수를 셀 수없는 제품을 처리합니다"
10. Tukey, JW (1977). "탐험 데이터 분석"
11. Pearson, K. (1900). "특정 편차의 기준에 ..."
12. Hellinger, E. (1909). "Neue Begründung der Theorie quadratischer Formen". 《빌보드》 (영어) (프로메테우스 글로벌 미디어).
13. Bhattacharyya, A. (1943). "두 통계 인구 간의 차이 측정"
14. Gretton, A., et al. (2012). "A Kernel Two-Sample Test" (MMD)
15. Székely, GJ, & Rizzo, ML (2004). "높은 차원의 동등한 분포 테스트"

---

## 관련 문서

- [검증기 가이드](../guides/validators.md) — 검증자 작성 및 마이그레이션 지침
- [고급 개념](advanced.md) — 레거시 고급 기능 참조
- [Python API 레퍼런스](../python-api/index.md) — 완벽한 API 문서
