# truthound check

> **CLI 명령 대신 MCP로 데이터를 검사하려면** [데이터 검증 MCP 안내](../../guides/data-validation-mcp.md)에서 승인된 CSV·Parquet의 결측·중복 검사, 프로파일링과 개인정보 표본 탐지를 확인하고 [실제 결과를 재현](../../guides/local-mcp-example.md)하세요. Local MCP는 이 CLI 명령의 사용자 지정 검증기 옵션을 받지 않습니다.

파일에서 데이터 품질을 검증합니다. 이 명령은 데이터에 대한 검증기를 실행하고 발견된 문제를 보고합니다.

## 명령 구문

```bash
truthound check [FILE] [OPTIONS]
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

### 핵심 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--validators` | `-v` | None | 실행할 검증기를 쉼표로 구분합니다. 생략하면 자동으로 구성한 스위트를 실행합니다. |
| `--exclude-columns` | `-e` | None | 모든 검증기에서 제외할 열 (쉼표로 구분) |
| `--validator-config` | `-vc` | None | JSON 문자열 또는 JSON/YAML 파일의 경로로 검증기 구성 |
| `--min-severity` | `-s` | None | 보고할 최소 심각도 수준(`low`, `medium`, `high`, `critical`) |
| `--schema` | | None | 유효성 검사용 스키마 파일 |
| `--auto-schema` | | `false` | 자동 학습 및 캐시 스키마 |
| `--format` | `-f` | `console` | 출력 형식 (콘솔, json, html) |
| `--output` | `-o` | None | 출력 파일 경로 (html 형식에 필요) |
| `--strict` | | `false` | 문제가 발견되면 코드 1로 종료 |

### 결과 형식 옵션 (VE-1)

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--result-format` | `--rf` | `summary` | 상세 수준: `boolean_only`, `basic`, `summary`, `complete` |
| `--include-unexpected-rows` | | `false` | 출력에 실패한 행 포함 (`--rf complete` 필요) |
| `--max-unexpected-rows` | | `1000` | 포함할 수 있는 최대 행 수 |
| `--partial-unexpected-count` | | `20` | 부분 목록의 예상하지 못한 값 최대 수 (BASIC+) |
| `--include-unexpected-index` | | `false` | 결과값에 예상치 못한 각 값의 행 인덱스 포함 |
| `--return-debug-query` | | `false` | Polars 디버그 쿼리 표현식을 결과에 포함(완성 수준) |

### 예외 처리 옵션(VE-5)

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--catch-exceptions` / `--no-catch-exceptions` | | `true` | 검증기 예외를 분리합니다. |
| `--max-retries` | | `0` | 일시적인 실패에 대한 재시도 횟수 |
| `--show-exceptions` | | `false` | 예외 세부 정보를 출력에 표시 |

### 실행 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--parallel` / `--no-parallel` | | `false` | 의존성 인식 스케줄링을 통해 DAG 기반 병렬 실행 활성화 |
| `--max-workers` | | 자동 | 최대 워커 스레드 (`--parallel`만 해당). 기본값은 `min(32, cpu_count + 4)`입니다. |
| `--pushdown` / `--no-pushdown` | | 자동 | SQL 데이터 원본에 대한 쿼리 푸시다운을 사용합니다. 기본적으로 자동 감지 |

## 설명

`check` 명령은 검증기 제품군을 실행하여 데이터 품질을 검증합니다.

- **완전성**: null 값, 누락된 데이터
- **고유성**: 중복, 기본 키 위반
- **일관성**: 일치하지 않는 형식, 포맷 위반
- **유효성**: 범위 검사, 패턴 매칭
- **스키마**: 열 존재, 데이터 유형 준수

## 예제

### 기본 검증

기본 설정으로 자동 검증 스위트를 실행합니다.

```bash
truthound check data.csv
```

출력:
```
Data Quality Report
===================
File: data.csv
Rows: 1000
Columns: 5

Issues Found: 3

  HIGH    null_check       email: 50 null values (5.0%)
  MEDIUM  range_check      age: 10 values outside range [0, 120]
  LOW     duplicate_check  id: 2 duplicate values
```

### 특정 검증기

선택한 검증기만 실행:

```bash
truthound check data.csv -v null,duplicate,range
```

### 심각도 필터

높고 중요한 문제 만보고하십시오.

```bash
truthound check data.csv --min-severity high
```

### 스키마 검사

미리 정의된 스키마에 대해 검사합니다.

```bash
truthound check data.csv --schema schema.yaml
```

### 자동 스키마 모드

첫 실행 시 자동으로 스키마를 배우고 캐시합니다:

```bash
truthound check data.csv --auto-schema
```

- 첫 번째 실행: 스키마와 캐시를 `.truthound/schema_cache/`으로 학습
- 후속 실행: 캐시된 스키마에 대한 유효성 검사

### 엄격한 모드 (CI/CD)

문제가 발견되면 코드 1을 종료하십시오.

```bash
truthound check data.csv --strict
```

### 결과 형식 제어(VE-1)

검증 출력의 세부 수준을 제어:

```bash
# Quick pass/fail check (fastest)
truthound check data.csv --rf boolean_only

# Basic with sample values
truthound check data.csv --rf basic

# Full detail with unexpected rows and debug queries
truthound check data.csv --rf complete --include-unexpected-rows

# Limit unexpected rows
truthound check data.csv --rf complete --include-unexpected-rows --max-unexpected-rows 500
```

### 병렬 실행

대규모 검증기 세트에 DAG 기반 병렬 실행 사용:

```bash
# Enable parallel execution with automatic worker count
truthound check data.csv --parallel

# Control the number of worker threads
truthound check data.csv --parallel --max-workers 8

# Combine with other options
truthound check data.csv --parallel --max-workers 4 --rf summary --strict
```

검증자는 종속성 수준(Schema → Completeness → Uniqueness → Distribution → Referential)으로 구성되며 각 레벨 내에서 동시에 실행됩니다.

### 고급 결과 형식 제어

검증 결과의 세부 수준을 미세 조정합니다.

```bash
# Control partial unexpected list size
truthound check data.csv --rf basic --partial-unexpected-count 50

# Include row indices for unexpected values
truthound check data.csv --rf summary --include-unexpected-index

# Include Polars debug query in results (for troubleshooting)
truthound check data.csv --rf complete --return-debug-query

# All fine-grained options combined
truthound check data.csv --rf complete \
    --include-unexpected-rows \
    --max-unexpected-rows 500 \
    --partial-unexpected-count 100 \
    --include-unexpected-index \
    --return-debug-query
```

### 데이터베이스 검증

데이터베이스 연결에서 직접 데이터 검증:

```bash
# Validate a PostgreSQL table
truthound check --connection "postgresql://user:pass@host/db" --table users

# Validate with a SQL query
truthound check --connection "sqlite:///data.db" --query "SELECT * FROM orders WHERE status = 'active'"

# Validate using a source config file
truthound check --source-config db_config.yaml --strict

# Combine with other options
truthound check --connection "postgresql://user:pass@host/db" --table users \
    -v null,unique --rf summary --strict
```

### 쿼리 푸시다운

SQL 데이터 원본의 경우 서버 측 유효성 검사를 활성화합니다.

```bash
# Auto-detect pushdown capability
truthound check data.csv --pushdown

# Explicitly disable pushdown
truthound check data.csv --no-pushdown
```

### 예외 처리(VE-5)

유효성 검사 중 오류 동작 제어:

```bash
# Retry transient failures up to 3 times
truthound check data.csv --max-retries 3

# Strict mode: abort on first exception
truthound check data.csv --no-catch-exceptions

# Show exception details in output
truthound check data.csv --show-exceptions

# Combined: resilient mode with visibility
truthound check data.csv --catch-exceptions --max-retries 2 --show-exceptions
```

### 열 제외

전역적으로 모든 검증기에서 특정 열을 제외합니다.

```bash
# Exclude columns that are expected to have non-unique values
truthound check users.csv --exclude-columns first_name,last_name

# Combine with specific validators
truthound check users.csv -v null,unique,schema -e first_name
```

`--exclude-columns` 옵션은 실행 중인 모든 검증기에 적용됩니다. 이는 특정 열이 설계상의 제약 조건을 위반하는 것으로 알려진 경우(e.g., `first_name`는 고유하지 않을 것으로 예상됨) 유용합니다.

### 검증기 설정

JSON 문자열 또는 파일을 통해 검증기별 구성을 전달합니다.

```bash
# Inline JSON: exclude first_name from uniqueness checks only
truthound check users.csv --validator-config '{"unique": {"exclude_columns": ["first_name"]}}'

# JSON file
truthound check users.csv --validator-config validator_config.json

# YAML file (requires PyYAML)
truthound check users.csv --validator-config validator_config.yaml
```

`--validator-config` 옵션은 JSON 객체 매핑 검증기 이름을 구성 사전으로 허용합니다. 각 검증기의 구성은 검증기 생성자에게 키워드 인수로 전달되어 다른 사람에게 영향을 주지 않고 개별 검증기 동작을 세밀하게 제어할 수 있습니다.

**예 `validator_config.json`:**

```json
{
  "unique": {
    "exclude_columns": ["first_name", "last_name"]
  },
  "range": {
    "columns": ["age", "price"]
  }
}
```

### 출력 형식

```bash
# Console (default)
truthound check data.csv

# JSON output
truthound check data.csv --format json -o report.json

# HTML report (requires pip install truthound[reports])
truthound check data.csv --format html -o report.html
```

!!! warning "HTML 보고서 종속성"
    HTML 보고서에는 Jinja2가 필요합니다. 다음을 사용하여 설치합니다.
    ```bash
    pip install truthound[reports]
    ```

## 사용 가능한 검증기

### 완전성

| 검증기 | 설명 |
|-----------|-------------|
| `null` | null 값 확인 |
| `completeness` | 완료 비율 확인 |

### 고유성

| 검증기 | 설명 |
|-----------|-------------|
| `duplicate` | 중복된 행 확인 |
| `unique` | 열 고유성 확인 |

### 유효성

| 검증기 | 설명 |
|-----------|-------------|
| `range` | 숫자 범위 확인 |
| `pattern` | 문자열 패턴 검사 |
| `email` | 이메일 형식 검증 |
| `phone` | 전화 형식 검사 |
| `url` | URL 형식 검사 |
| `date` | 날짜 형식 검사 |

### 일관성

| 검증기 | 설명 |
|-----------|-------------|
| `type` | 데이터 형식 일관성 확인 |
| `format` | 형식 일관성 확인 |

### 스키마

| 검증기 | 설명 |
|-----------|-------------|
| `schema` | 스키마 정의에 대해 검사 |

## 출력 형식

### 콘솔 출력

```
Data Quality Report
===================
File: data.csv
Rows: 1000
Columns: 5

Issues Found: 3

  HIGH    null_check       email: 50 null values (5.0%)
  MEDIUM  range_check      age: 10 values outside range [0, 120]
  LOW     duplicate_check  id: 2 duplicate values

Summary:
  Total Issues: 3
  Critical: 0
  High: 1
  Medium: 1
  Low: 1
```

### JSON 출력

```json
{
  "file": "data.csv",
  "rows": 1000,
  "columns": 5,
  "passed": false,
  "issues": [
    {
      "validator": "null_check",
      "column": "email",
      "severity": "high",
      "message": "50 null values (5.0%)",
      "details": {
        "null_count": 50,
        "null_ratio": 0.05
      }
    }
  ],
  "summary": {
    "total": 3,
    "critical": 0,
    "high": 1,
    "medium": 1,
    "low": 1
  }
}
```

### HTML 출력

다음을 사용하여 대화식 HTML 보고서를 생성합니다.

- 요약 대시보드
- 심각도별 문제 해결
- 열 수준 통계
- 시각화

## CI/CD 연동

### GitHub 액션

```yaml
- name: Validate Data Quality
  run: truthound check data/*.csv --strict

- name: Generate Report
  if: failure()
  run: truthound check data/*.csv --format html -o report.html

- name: Upload Report
  if: failure()
  uses: actions/upload-artifact@v4
  with:
    name: data-quality-report
    path: report.html
```

### GitLab CI는이

```yaml
validate-data:
  script:
    - truthound check data/*.csv --strict --format json -o report.json
  artifacts:
    when: on_failure
    paths:
      - report.json
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 (`--strict`없이 발견 된 문제 또는 문제 없음) |
| 1 | `--strict` 플래그에 문제가 있습니다. |
| 2 | 사용 오류 (잘못된 인자) |

## 관련 명령

- [`learn`](learn.md) - 데이터에서 스키마 알아보기
- [`scan`](scan.md) - PII 스캔
- [`profile`](profile.md) - 데이터 프로필 생성

## 관련 문서

- [파이썬 API: th.check()](../../python-api/core-functions.md#thcheck)
- [모든 검증기 참조](../../guides/validators.md)
- [CI/CD 통합 가이드](../../guides/ci-cd.md)
