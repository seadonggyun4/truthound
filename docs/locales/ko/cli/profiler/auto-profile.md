# truthound auto-profile

패턴 감지 및 상관 관계 분석을 통해 고급 통계 데이터 프로필을 생성합니다.

## 명령 구문

```bash
truthound auto-profile <file> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `file` | 예 | 데이터 파일 경로(CSV, JSON, Parquet, NDJSON, JSONL) |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--output` | `-o` | None | 출력 파일 경로 |
| `--format` | `-f` | `console` | 출력 형식 (콘솔, json, yaml) |
| `--patterns/--no-patterns` | | `true` | 패턴 감지 사용/사용 안 함 |
| `--correlations/--no-correlations` | | `false` | 상관 분석 사용/사용 안 함 |
| `--sample` | `-s` | None | 대규모 데이터 집합의 샘플 크기 |
| `--top-n` | | `10` | 표시할 상위 항목 수 |

## 설명

`auto-profile` 명령은 기본 통계를 넘어 고급 데이터 프로파일링을 제공합니다.

1. **통계 분석**: 평균, 표준, 백분위수, 꼬임, kurtosis
2. **패턴 감지**: 이메일, 전화, URL, 날짜 형식, 사용자 정의 패턴
3. **상관 분석**: 숫자 열 상관 관계
4. **분포 분석**: 값 주파수, 엔트로피, 카디널리티
5. **이상 탐지**: 이상값 식별

## 예제

### 기본 프로파일링

```bash
truthound auto-profile data.csv
```

출력:
```
Advanced Data Profile
=====================
File: data.csv
Rows: 10,000
Columns: 8

Column Analysis
───────────────────────────────────────────────────────────────────
Column        Type      Nulls    Unique    Patterns    Stats
───────────────────────────────────────────────────────────────────
id            Int64     0.0%     100.0%    -           μ=5000.5
email         String    1.0%     99.8%     email       -
phone         String    2.5%     95.0%     phone       -
age           Int64     5.0%     0.7%      -           μ=35.2 σ=12.8
salary        Float64   3.0%     45.0%     -           μ=65432 σ=15234
category      String    0.0%     0.05%     -           5 values
───────────────────────────────────────────────────────────────────

Top Patterns Detected:
  email: email (confidence: 98%)
  phone: phone_us (confidence: 95%)
```

### 상관 분석

```bash
truthound auto-profile data.csv --correlations
```

추가 출력:
```
Correlation Matrix (numeric columns)
────────────────────────────────────────
           age      salary    tenure
age        1.00     0.45      0.72
salary     0.45     1.00      0.38
tenure     0.72     0.38      1.00
────────────────────────────────────────
```

### 패턴 감지 비활성화

패턴 분석 없이 더 빠른 프로파일링을 위해:

```bash
truthound auto-profile data.csv --no-patterns
```

### 샘플 대용량 데이터 세트

큰 데이터 세트의 샘플을 프로파일링합니다.

```bash
truthound auto-profile large_data.parquet --sample 100000
```

### JSON 출력

```bash
truthound auto-profile data.csv --format json -o profile.json
```

출력 파일:
```json
{
  "file": "data.csv",
  "row_count": 10000,
  "column_count": 8,
  "columns": [
    {
      "name": "email",
      "dtype": "String",
      "null_ratio": 0.01,
      "unique_ratio": 0.998,
      "patterns": [
        {
          "type": "email",
          "confidence": 0.98,
          "match_ratio": 0.97
        }
      ],
      "top_values": [
        {"value": "john@example.com", "count": 5},
        {"value": "jane@test.org", "count": 3}
      ]
    },
    {
      "name": "age",
      "dtype": "Int64",
      "null_ratio": 0.05,
      "statistics": {
        "mean": 35.2,
        "std": 12.8,
        "min": 18,
        "max": 85,
        "q25": 26,
        "median": 34,
        "q75": 44,
        "skewness": 0.45,
        "kurtosis": -0.32
      }
    }
  ],
  "correlations": {
    "age_salary": 0.45,
    "age_tenure": 0.72
  }
}
```

### YAML 산출

```bash
truthound auto-profile data.csv --format yaml -o profile.yaml
```

### 사용자 정의 탑 N

열당 상위 20개 값 표시:

```bash
truthound auto-profile data.csv --top-n 20
```

## 프로필 내용

### 기본 지표

| 지표 | 설명 |
|--------|-------------|
| `row_count` | 행 수 |
| `column_count` | 열의 총 개수 |
| `memory_usage` | 예상 메모리 사용량 |

### 컬럼 메트릭

| 지표 | 설명 | 종류 |
|--------|-------------|-------|
| `dtype` | 데이터 형식 | 전체 |
| `null_count` | null 값의 수 | 전체 |
| `null_ratio` | null의 비율 | 전체 |
| `unique_count` | 고유 값 수 | 전체 |
| `unique_ratio` | 독특한 가치의 비율 | 전체 |
| `top_values` | 가장 빈번한 값 | 전체 |

### 숫자 통계

| 지표 | 설명 |
|--------|-------------|
| `mean` | 산술 평균 |
| `std` | 표준 편차 |
| `min` / `max` | 범위 |
| `q25` / `median` / `q75` | 사분위수 |
| `skewness` | 분포 비대칭 |
| `kurtosis` | 분포 tailedness |
| `entropy` | 정보 엔트로피 |

### 패턴 감지

자동으로 감지된 패턴:

| 패턴 | 설명 | 예제 |
|---------|-------------|---------|
| `email` | 이메일 주소 | `john@example.com` |
| `phone` | 전화번호 | `+1-555-123-4567` |
| `phone_us` | 미국 전화 형식 | `(555) 123-4567` |
| `url` | URLs | `https://example.com` |
| `ip_address` | IP 주소 | `192.168.1.1` |
| `date_iso` | ISO 날짜 형식 | `2024-01-15` |
| `uuid` | UUID 형식 | `550e8400-e29b-41d4-a716-446655440000` |
| `credit_card` | 신용카드 번호 | `4111-1111-1111-1111` |
| `ssn` | 미국 SSN | `123-45-6789` |

## 사용 사례

### 1. 데이터 검색

알 수없는 데이터 세트 :

```bash
truthound auto-profile new_dataset.csv --patterns --correlations --format json -o discovery.json
```

### 2. 사전 처리 분석

처리하기 전에 데이터 품질 문제를 식별:

```bash
truthound auto-profile raw_data.csv
# Check for high null ratios, unexpected patterns, etc.
```

### 3. 특징 기술설계

관련 기능을 식별:

```bash
truthound auto-profile features.csv --correlations
```

### 4. 규칙 생성을 위한 프로파일

유효성 검사 스위트 생성을 위한 프로필 생성:

```bash
# Step 1: Profile
truthound auto-profile data.csv --format json -o profile.json

# Step 2: Generate rules
truthound generate-suite profile.json -o rules.yaml
```

## `profile`과 비교

| 기능 | `profile` | `auto-profile` |
|---------|-----------|----------------|
| 기본 통계 | 예 | 예 |
| 패턴 감지 | 기본 | 고급 |
| 상관 분석 | 아니요 | 예 |
| 샘플링 | 아니요 | 예 |
| 상위 N개 값 | 아니요 | 예 |
| 출력 형식 | 콘솔, json | 콘솔, json, yaml |
| 성능 | 더 빠른 | 더 자세히 |

## 관련 명령

- [`profile`](../core/profile.md) - 기본 데이터 프로파일링
- [`generate-suite`](generate-suite.md) - 프로필에서 규칙 생성
- [`quick-suite`](quick-suite.md) - 프로필 + 한 단계에서 생성

## 관련 문서

- [파이썬 API: th.profile()](../../python-api/core-functions.md#thprofile)
- [데이터 프로파일링 가이드](../../guides/profiler.md)
