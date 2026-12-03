# truthound learn

데이터 파일에서 스키마를 배웁니다. 이 명령은 데이터를 분석하고 유추된 유형과 제약 조건을 가진 YAML 스키마 파일을 생성합니다.

## 명령 구문

```bash
truthound learn [FILE] [OPTIONS]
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
| `--output` | `-o` | `schema.yaml` | 출력 스키마 파일 경로 |
| `--no-constraints` | | `false` | 데이터로부터 제약 조건을 추론하지 마십시오. |
| `--categorical-threshold` | | `20` | 열을 범주로 취급하는 최대 고유 값 |

## 설명

`learn` 명령은 데이터를 분석하여 자동 스키마 추론을 수행합니다.

1. **데이터 형식 감지**: 열 유형 식별 (Int64, Float64, String, Date 등)
2. **제약적 추론**: 값 범위, 허용된 값 및 패턴을 감지합니다.
3. **Nullability 탐지 기능**: null 값을 허용하는 열을 결정
4. **유일성 탐지**: 잠재적 기본 키 열 식별

생성된 스키마는 [`truthound check`](check.md)과 함께 사용하여 새 데이터를 검증할 수 있습니다.

## 예제

### 기본 사용법

기본 출력으로 스키마 배우기:

```bash
truthound learn data.csv
```

출력:
```
Schema saved to schema.yaml
  Columns: 5
  Rows: 1,000
```

### 사용자 지정 출력 경로

사용자 정의 출력 파일 지정:

```bash
truthound learn data.parquet -o my_schema.yaml
```

### 제약 없는 추론

최소/최대 추론, 허용 값 등 없이 데이터 형식만 학습합니다.

```bash
truthound learn data.csv --no-constraints
```

이 기능은 제약 조건을 수동으로 정의하려는 경우에 유용합니다.

### 범주형 임계값

컬럼을 categorical로 취급할 때 제어:

```bash
# Default: columns with <= 20 unique values are categorical
truthound learn data.csv

# Higher threshold: treat columns with up to 50 unique values as categorical
truthound learn data.csv --categorical-threshold 50

# Lower threshold: only truly low-cardinality columns
truthound learn data.csv --categorical-threshold 5
```

categorical로 분류된 열은 생성된 스키마에 `allowed_values`을 가지고 있어 엄격한 열거형 유효성 검사를 가능하게 합니다.

### 다른 파일 형식에서

```bash
# From CSV
truthound learn users.csv

# From Parquet
truthound learn transactions.parquet

# From JSON
truthound learn events.json

# From NDJSON/JSONL
truthound learn logs.ndjson
```

## 출력 형식

생성된 스키마는 YAML 파일입니다.

```yaml
name: data
version: "1.0"
columns:
  - name: id
    dtype: Int64
    nullable: false
    unique: true

  - name: email
    dtype: String
    nullable: true
    patterns:
      - email

  - name: age
    dtype: Int64
    nullable: true
    min_value: 0
    max_value: 120

  - name: status
    dtype: String
    nullable: false
    allowed_values:
      - active
      - inactive
      - pending

  - name: created_at
    dtype: Date
    nullable: false
```

## 스키마 필드

| 필드 | 설명 |
|-------|-------------|
| `name` | 열 이름 |
| `dtype` | 데이터 유형 (Int64, Float64, 문자열, 날짜, 날짜 시간, 부울) |
| `nullable` | null 값을 사용할 지 여부 |
| `unique` | 값이 고유할 지 여부 |
| `min_value` | 최소값 (숫자 열) |
| `max_value` | 최대값 (숫자 열) |
| `allowed_values` | 유효한 값 목록 (카테고리 열) |
| `patterns` | 데이터 패턴(이메일, 전화, URL 등) |

## 사용 사례

### 1. 스키마 기반 검증 파이프라인

```bash
# Step 1: Learn schema from reference data
truthound learn reference_data.csv -o schema.yaml

# Step 2: Validate new data against schema
truthound check new_data.csv --schema schema.yaml --strict
```

### 2. CI/CD 통합

```yaml
# .github/workflows/data-quality.yml
jobs:
  validate:
    steps:
      - name: Learn baseline schema
        run: truthound learn baseline/data.csv -o schema.yaml

      - name: Validate production data
        run: truthound check production/data.csv --schema schema.yaml --strict
```

### 3. 수동 스키마 정제

```bash
# Generate base schema without constraints
truthound learn data.csv --no-constraints -o base_schema.yaml

# Edit manually to add business rules
# Then use for validation
truthound check new_data.csv --schema base_schema.yaml
```

## 관련 명령

- [`check`](check.md) - 스키마에 대한 데이터 검증
- [`profile`](profile.md) - 자세한 데이터 프로필 생성

## 관련 문서

- [파이썬 API: th.learn()](../../python-api/core-functions.md#thlearn)
- [스키마 구성 가이드](../../guides/configuration.md)
