# truthound profile

데이터의 통계 프로필을 생성합니다. 이 명령은 데이터 세트에 대한 요약 통계와 통찰력을 제공합니다.

## 명령 구문

```bash
truthound profile [FILE] [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `file` | 아니요 | 데이터 파일 경로(CSV, JSON, Parquet, NDJSON, JSONL) |

## 데이터 소스 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--connection` | `--conn` | None | 데이터베이스 연결 문자열 |
| `--table` | | None | 데이터베이스 테이블 이름 |
| `--query` | | None | SQL 쿼리(`--table` 대신 사용) |
| `--source-config` | `--sc` | None | 데이터 소스 설정 파일 경로 (JSON/YAML) |
| `--source-name` | | None | 데이터 소스에 사용할 레이블 |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--format` | `-f` | `console` | 출력 형식(console, json) |
| `--output` | `-o` | None | 출력 파일 경로 |

## 설명

`profile` 명령은 데이터를 분석하고 포괄적인 통계를 생성합니다.

- **기본 통계**: 행 수, 열 수, 메모리 사용량
- **열 통계**: 데이터 유형, null 비율, 고유 개수
- **수치 분석**: 평균, std, 분, 최대, 백분위수
- **배포 정보**: 뒤틀림, curtosis, 엔트로피
- **패턴 감지**: 일반적인 데이터 패턴

## 예제

### 기본 프로파일링

```bash
truthound profile data.csv
```

출력:
```
Data Profile Report
===================
File: data.csv
Rows: 10,000
Columns: 8
Memory: 2.4 MB

Column Statistics
─────────────────────────────────────────────────────────────────────────────
Column        Type      Nulls     Unique    Mean        Std         Min/Max
─────────────────────────────────────────────────────────────────────────────
id            Int64     0.0%      100.0%    5000.5      2886.9      1 / 10000
name          String    2.5%      85.0%     -           -           -
email         String    1.0%      99.8%     -           -           -
age           Int64     5.0%      0.7%      35.2        12.8        18 / 85
salary        Float64   3.0%      45.0%     65432.1     15234.5     30000 / 150000
department    String    0.0%      0.05%     -           -           -
join_date     Date      0.0%      12.5%     -           -           2020-01-01 / 2024-12-31
is_active     Boolean   0.0%      0.02%     -           -           -
─────────────────────────────────────────────────────────────────────────────
```

### JSON 출력

```bash
truthound profile data.csv --format json -o profile.json
```

출력 파일:
```json
{
  "file": "data.csv",
  "row_count": 10000,
  "column_count": 8,
  "memory_usage_mb": 2.4,
  "columns": [
    {
      "name": "id",
      "dtype": "Int64",
      "null_count": 0,
      "null_ratio": 0.0,
      "unique_count": 10000,
      "unique_ratio": 1.0,
      "mean": 5000.5,
      "std": 2886.9,
      "min": 1,
      "max": 10000,
      "q25": 2500,
      "median": 5000,
      "q75": 7500
    },
    {
      "name": "age",
      "dtype": "Int64",
      "null_count": 500,
      "null_ratio": 0.05,
      "unique_count": 68,
      "unique_ratio": 0.0068,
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
  ],
  "patterns": {
    "email": ["email"],
    "join_date": ["date"]
  }
}
```

### 파일로 저장

```bash
truthound profile data.parquet -o profile.json --format json
```

## 프로필 통계

### 기본 지표

| 지표 | 설명 |
|--------|-------------|
| `row_count` | 행 수 |
| `column_count` | 열의 총 개수 |
| `memory_usage_mb` | 예상 메모리 사용량 |

### 컬럼 메트릭

| 지표 | 설명 | 종류 |
|--------|-------------|-------|
| `dtype` | 데이터 형식 | 전체 |
| `null_count` | null 값의 수 | 전체 |
| `null_ratio` | null의 비율 | 전체 |
| `unique_count` | 고유 값 수 | 전체 |
| `unique_ratio` | 독특한 가치의 비율 | 전체 |

### 수치 측정

| 지표 | 설명 |
|--------|-------------|
| `mean` | 산술 평균 |
| `std` | 표준 편차 |
| `min` | 최소값 |
| `max` | 최대값 |
| `q25` | 25번째 백분위수 |
| `median` | 50번째 백분위수 (중간값) |
| `q75` | 75번째 백분위수 |
| `skewness` | 분포 비대칭 |
| `kurtosis` | 분포 tailedness |
| `entropy` | 정보 엔트로피 |

### 문자열 메트릭

| 지표 | 설명 |
|--------|-------------|
| `min_length` | 최소 문자열 길이 |
| `max_length` | 최대 문자열 길이 |
| `avg_length` | 평균 문자열 길이 |
| `patterns` | 데이터 패턴 감지 |

## 사용 사례

### 1. 데이터 탐색

새로운 데이터 세트를 빠르게 이해하십시오.

```bash
truthound profile unknown_data.csv
```

### 2. 데이터 품질 기준

모니터링을 위한 기본 통계 설정:

```bash
truthound profile baseline.csv --format json -o baseline_profile.json
```

### 3. 문서 생성

데이터 카탈로그에 대한 프로필 생성:

```bash
truthound profile production_table.parquet -o profile.json --format json
truthound docs generate profile.json -o data_docs.html
```

### 4. 전 분석 체크

분석 전에 데이터 확인:

```bash
# Check for data issues
truthound profile analysis_data.csv

# Look for:
# - High null ratios
# - Unexpected unique counts
# - Outlier min/max values
```

## Auto-Profile 과 비교

| 기능 | `profile` | `auto-profile` |
|---------|-----------|----------------|
| 기본 통계 | 예 | 예 |
| 패턴 감지 | 기본 | 고급 |
| 상관 분석 | 아니요 | 옵션 |
| 규칙 생성 | 아니요 | 예 |
| 샘플링 | 아니요 | 옵션 |
| 출력 형식 | 콘솔, json | 콘솔, json, yaml |

더 많은 고급 프로파일링은 [`auto-profile`](../profiler/auto-profile.md)을 참조하십시오.

## 성능

`profile` 명령은 성능에 최적화되어 있습니다.

- 메모리 효율을 위해 Polars LazyFrame 사용
- 가능한 단일 패스 계산
- 효율적인 집계 표현식

매우 큰 파일의 경우 샘플링을 사용하는 것이 좋습니다.

```bash
# Use auto-profile with sampling for large datasets
truthound auto-profile large_data.parquet --sample 100000
```

## 관련 명령

- [`auto-profile`](../profiler/auto-profile.md) - 더 많은 옵션을 갖춘 고급 프로파일링
- [`check`](check.md) - 데이터 품질 검증
- [`compare`](compare.md) - 데이터셋 간 드리프트 비교

## 관련 문서

- [파이썬 API: th.profile()](../../python-api/core-functions.md#thprofile)
- [데이터 프로파일링 자습서](../../tutorials/data-profiling.md)
- [Data Docs 세대](../docs/generate.md)
