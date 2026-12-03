# ML 명령

머신 러닝 기반 데이터 품질 감지 명령.

## 네이티브 모델 설정과 실패 처리

Python `truthound.ml` 모델 생성자는 전달된 설정과 변경 가능한 override를
독립 복사합니다. 키워드 override는 호출자의 설정을 바꾸지 않고 알 수 없는 설정
이름은 무시하지 않고 `ValueError`로 보고합니다. 모델 자체의 `config`는 명시적으로
변경할 수 있는 설정 표면으로 유지됩니다. Concept drift 학습은 누락된 지정 feature를
거부하고 상관관계 계산 실패를 `ModelTrainingError`로 보고합니다. 탐지에서도 target
또는 학습된 지정 feature의 누락을 거부하며 0 상관관계나 정상적인 드리프트 없음으로
바꾸지 않습니다. 선택된 MCP 모델 생성·탐지 연산에도 같은 계약이 적용됩니다.


모델 복구는 앙상블 하위 모델까지 포함한 네이티브 학습 상태의 별도 복사본에 먼저
적용한 뒤 사용 중인 객체에 반영합니다. 잘못된 파일은 기존 학습 모델과 설정을
보존합니다. 사용자 정의 모델 상태는 단계적 복구를 위해 복사를 지원해야 합니다.
저장은 임시 형제 파일의 원자적 게시를 사용하며 교체 전 실패는 기존 파일을 보존합니다.
교체 후 디렉터리 동기화 실패는 실제 게시 파일을 확인해야 합니다. 모델 객체별로
작성자는 하나만 사용합니다.


## 개요

| 명령 | 설명 | 주요 사용 사례 |
|---------|-------------|------------------|
| [`anomaly`](anomaly.md) | 데이터에서 이상 감지 | 이상치 감지 |
| [`drift`](drift.md) | 데이터 표류 감지 | 모델 모니터링 |
| [`learn-rules`](learn-rules.md) | 데이터에서 검증 규칙 배우기 | 규칙 자동화 |

## ML 기반 탐지란 무엇입니까?

ML 기반 탐지는 통계 및 기계 학습 알고리즘을 사용하여 다음을 수행합니다.

- **이상 을 탐지 함**: 이상값과 비정상적인 패턴 찾기
- **드리프트 감지**: 데이터 세트 간의 분포 변경 확인
- **규칙 학습**: 데이터에서 유효성 검사 규칙 자동 생성

## 워크플로우

```mermaid
graph LR
    A[Data] --> B{Task?}
    B -->|Outliers| C[ml anomaly]
    B -->|Changes| D[ml drift]
    B -->|Rules| E[ml learn-rules]
    C --> F[Anomaly Report]
    D --> G[Drift Report]
    E --> H[Validation Rules]
```

## 간단한 예제

### 이상 탐지

```bash
# Detect outliers using Isolation Forest
truthound ml anomaly data.csv --method isolation_forest

# Detect outliers in specific columns
truthound ml anomaly data.csv --columns age,salary --method zscore
```

### 드리프트 감지

```bash
# Detect distribution drift
truthound ml drift baseline.csv current.csv --method distribution

# Detect multivariate drift
truthound ml drift train.csv production.csv --method multivariate
```

### 규칙 학습

```bash
# Learn validation rules from data
truthound ml learn-rules data.csv -o rules.json --strictness medium
```

## 검출 방법

### 이상 감지 방법

| 방법 | 설명 | 권장 용도 |
|--------|-------------|----------|
| `zscore` | Z-Score 기반 검출 | 일반 분포 |
| `iqr` | 교차하는 범위 | 외부인에 강함 |
| `mad` | 중앙값 절대 편차 | 치우친 분포 |
| `isolation_forest` | ML 기반 격리 | 복잡한 패턴 |

### 드리프트 감지 방법

| 방법 | 설명 | 권장 용도 |
|--------|-------------|----------|
| `distribution` | 열당 분포 비교 | 특성 드리프트 |
| `feature` | Feature-wise 통계 테스트 | ML 기능 |
| `multivariate` | 다차원 드리프트 감지 | 관련 기능 |

## 사용 사례

### 1. 데이터 품질 모니터링

```bash
# Scheduled anomaly check
truthound ml anomaly daily_data.csv --method isolation_forest --format json -o anomalies.json
```

### 2. ML 모델 모니터링

```bash
# Check for feature drift before retraining
truthound ml drift training_data.csv production_data.csv --method multivariate --threshold 0.05
```

### 3. 자동 규칙 생성

```bash
# Bootstrap validation rules from reference data
truthound ml learn-rules reference_data.csv -o rules.json --strictness strict
```

### 4. CI/CD 통합

```yaml
# GitHub Actions
- name: Check for Data Drift
  run: |
    truthound ml drift baseline.csv current.csv --threshold 0.1
    if [ $? -ne 0 ]; then
      echo "Data drift detected!"
      exit 1
    fi
```

## 성능 고려 사항

| 방법 | 속도 | 메모리 | 확장 가능성 |
|--------|-------|--------|-------------|
| zscore | 빠른 | 낮음 | 좋은 정보 |
| iqr | 빠른 | 낮음 | 좋은 정보 |
| mad | 빠른 | 낮음 | 좋은 정보 |
| isolation_forest | 중간 | 중간 | 좋은 |
| 분포 드리프트 | 빠른 | 낮음 | 좋은 정보 |
| 다변량 드리프트 | 느리게 | 높음 | 제한 |

큰 데이터 세트의 경우 다음을 고려하십시오.

```bash
# Use sampling for large files
truthound ml anomaly large_data.parquet --method isolation_forest --sample 100000
```

## 다음 단계

- [anomaly](anomaly.md) - 이상 검출
- [drift](drift.md) - 데이터 드리프트 감지
- [학습 규칙](learn-rules.md) - 검증 규칙 알아보기

## 관련 문서

- [통계 기법](../../concepts/statistical-methods.md)
- [고급 기능](../../concepts/advanced.md)
- [비교 명령](../core/compare.md) - 통계 드리프트 감지

네이티브 모델의 `sample_size`는 입력 앞부분 대신 Core 샘플링의 시드 기반 행 해시 우선순위로 지정 개수 이하의 행을 선택합니다. `random_seed`는 부호 없는 64비트 정수, `sample_size`는 양의 정수 또는 `None`이어야 합니다. 재현에는 동일한 입력 순서와 Polars 버전이 필요합니다. 네이티브 실행 계획이 행 우선순위를 정렬하므로 엄격한 메모리 상한은 아닙니다. 개념 스트림 방식은 별도로 문서화한 끝부분 윈도를 사용합니다.

내장 이상 탐지·드리프트 모델은 독립 후보 상태에서 학습한 뒤 전체 성공 시에만 반영합니다. 재학습 실패는 기존 학습 모델을 보존합니다. 앙상블은 전달받은 하위 모델을 복사하여 소유하므로 호출자 원본 객체를 학습시키지 않습니다. 가중치는 하위 모델 수와 같고 유한한 비음수여야 하며 합은 유한한 양수여야 합니다. 전략과 투표 임계값도 검증합니다. 하위 모델 추가·제거 시 학습 상태가 무효화되므로 `fit()`을 다시 호출해야 합니다. 앙상블 학습 실패는 모든 기존 하위 모델을 보존합니다.
