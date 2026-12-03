# 첫 데이터 검증 실습

고객 데이터에서 중복과 형식 오류를 찾고, 데이터를 수정한 뒤 같은 검사를 자동으로 반복해 봅니다.

## 학습 목표

실습을 마치면 다음 작업을 할 수 있습니다.

1. Truthound의 검증 절차를 설명합니다.
2. 실습용 데이터셋을 만들고 검증합니다.
3. 결과에서 문제가 발생한 열과 문제 유형을 찾습니다.
4. 데이터 품질 문제를 수정합니다.
5. 검증을 주기적으로 실행하도록 설정합니다.

## 1단계. 데이터 준비

다음 코드는 고객 1,000명의 예제 데이터를 만듭니다. 일부 고객 번호를 중복시키고 이름·국가의 결측값, 잘못된 이메일·날짜와 음수 나이를 넣습니다.

```python
import polars as pl
from datetime import datetime, timedelta
import random

# Set seed for reproducibility
random.seed(42)

# Generate sample customer data
n_rows = 1000

data = {
    "customer_id": list(range(1, n_rows + 1)),
    "name": [
        f"Customer {i}" if random.random() > 0.05 else None
        for i in range(n_rows)
    ],
    "email": [
        f"customer{i}@example.com" if random.random() > 0.1 else "invalid-email"
        for i in range(n_rows)
    ],
    "age": [
        random.randint(18, 80) if random.random() > 0.02 else -1
        for _ in range(n_rows)
    ],
    "signup_date": [
        (datetime(2024, 1, 1) + timedelta(days=random.randint(0, 365))).strftime("%Y-%m-%d")
        if random.random() > 0.03 else "invalid-date"
        for _ in range(n_rows)
    ],
    "country": random.choices(
        ["US", "UK", "CA", "AU", None],
        weights=[40, 20, 15, 15, 10],
        k=n_rows
    ),
}

# Add some duplicates
data["customer_id"][500:510] = list(range(1, 11))  # Duplicate IDs

df = pl.DataFrame(data)
df.write_csv("customers.csv")

print(f"Created customers.csv with {n_rows} rows")
```

## 2단계. 스키마 학습

먼저 `customers.csv`의 열 구조와 통계를 학습해 `customer_schema.yaml`에 저장합니다.

=== "CLI"

    ```bash
    truthound learn customers.csv -o customer_schema.yaml
    ```

    출력 예시
    ```
    Schema saved to customer_schema.yaml
      Columns: 6
      Rows: 1000
    ```

=== "Python"

    ```python
    from truthound.schema import learn

    schema = learn("customers.csv")
    schema.save("customer_schema.yaml")

    print(f"Learned schema with {len(schema.columns)} columns")
    ```

학습한 스키마에는 다음 정보가 들어갑니다.

- 열 이름과 자료형
- 결측값 비율
- 고유값 비율
- 수치형 열의 최솟값과 최댓값
- 고유값 수가 적은 범주형 열의 허용값
- 평균, 표준편차, 분위수 등 요약 통계

## 3단계. 데이터 검증

학습한 스키마를 지정해 자동으로 선택된 검사와 스키마에 따른 검사를 실행합니다.

=== "CLI"

    ```bash
    truthound check customers.csv --schema customer_schema.yaml
    ```

=== "Python"

    ```python
    import truthound as th

    run = th.check(
        "customers.csv",
        schema="customer_schema.yaml"
    )

    # Print formatted summary (uses Rich for pretty output)
    run.print()

    # Or access detailed issues programmatically
    for issue in run.issues:
        detail = f" - {issue.details}" if issue.details else ""
        print(f"[{issue.severity.value}] {issue.column}: {issue.issue_type}{detail}")
    ```

## 4단계. 결과 해석

다음은 보고서의 출력 형식을 보여 주는 예입니다. 열마다 문제의 종류, 발생 건수, 심각도를 확인할 수 있습니다.

```
Truthound Report
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
┏━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━━━┓
┃ Column       ┃ Issue              ┃ Count ┃ Severity ┃
┡━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━┩
│ customer_id  │ unique_violation   │    10 │ critical │
│ age          │ out_of_range       │    20 │   high   │
│ name         │ null               │    50 │   high   │
│ email        │ invalid_format     │   100 │   high   │
│ signup_date  │ invalid_format     │    30 │  medium  │
│ country      │ null               │   100 │  medium  │
└──────────────┴────────────────────┴───────┴──────────┘

Summary: 6 issues found
```

### 심각도

| 심각도 | 의미와 예 |
|----------|-------------|
| `critical` | 데이터 무결성 문제. 중복 키나 제약 조건 위반 등이 해당합니다. |
| `high` | 업무 규칙 위반. 필수 항목이 비었거나 값이 허용 범위를 벗어난 경우입니다. |
| `medium` | 형식 오류. 날짜나 이메일의 형태가 잘못된 경우입니다. |
| `low` | 불필요한 공백이나 대소문자 표기 차이 등 경미한 문제입니다. |

### 문제 유형

| 유형 | 의미 |
|------------|-------------|
| `unique_violation` | 고유해야 하는 열에 중복값이 있습니다. |
| `out_of_range` | 값이 예상 최솟값과 최댓값의 범위를 벗어났습니다. |
| `null` | 열에 결측값이 있습니다. |
| `invalid_format` | 이메일이나 날짜 등이 지정된 형식에 맞지 않습니다. |

## 5단계. 상세 보고서 만들기

팀과 공유할 HTML 보고서를 만듭니다.

=== "CLI"

    ```bash
    truthound check customers.csv \
        --schema customer_schema.yaml \
        --format html \
        --output report.html
    ```

    !!! note "HTML 보고서에는 jinja2가 필요합니다"
        `pip install "truthound[reports]"` 또는 `pip install jinja2`로 설치하세요.

=== "Python"

    ```python
    import truthound as th
    from truthound.html_reporter import write_html_report, HTMLReportConfig

    # Run validation
    run = th.check("customers.csv", schema="customer_schema.yaml")

    # Write HTML report to file (option 1: using config)
    config = HTMLReportConfig(title="Customer Data Quality Report")
    write_html_report(run, "report.html", config=config)

    # Or simply (option 2: using kwargs)
    write_html_report(run, "report.html", title="Customer Data Quality Report")

    # Generate HTML string without writing to file
    from truthound.html_reporter import generate_html_report
    html_content = generate_html_report(run, title="Customer Data Quality Report")
    ```

    !!! note "HTML 보고서에는 jinja2가 필요합니다"
        `pip install "truthound[reports]"` 또는 `pip install jinja2`로 설치하세요.

## 6단계. 코드로 데이터 수정

다음 예제는 중복 고객 번호 중 첫 번째 행을 남기고, 음수 나이와 잘못된 형식의 이메일·날짜를 결측값으로 바꿉니다. 별도 파일에 저장한 뒤 처음에 학습한 스키마로 다시 검증해 남은 문제를 확인합니다.

```python
import polars as pl
import truthound as th

# Load data
df = pl.read_csv("customers.csv")

# Fix duplicates - keep first occurrence
df_cleaned = df.unique(subset=["customer_id"], keep="first")

# Fix invalid ages (negative values to null)
df_cleaned = df_cleaned.with_columns(
    pl.when(pl.col("age") < 0)
    .then(None)
    .otherwise(pl.col("age"))
    .alias("age")
)

# Fix invalid emails - mark as null
df_cleaned = df_cleaned.with_columns(
    pl.when(~pl.col("email").str.contains("@"))
    .then(None)
    .otherwise(pl.col("email"))
    .alias("email")
)

# Fix invalid dates - mark as null
df_cleaned = df_cleaned.with_columns(
    pl.when(~pl.col("signup_date").str.contains(r"^\d{4}-\d{2}-\d{2}$"))
    .then(None)
    .otherwise(pl.col("signup_date"))
    .alias("signup_date")
)

# Save cleaned data
df_cleaned.write_csv("customers_cleaned.csv")

# Re-validate
run = th.check("customers_cleaned.csv", schema="customer_schema.yaml")
print(f"Issues remaining: {len(run.issues)}")
```

## 7단계. 반복 검증 설정

체크포인트에 데이터 소스, 검증기, 실패 기준, 결과 저장과 알림을 지정합니다.

```yaml
# truthound.yaml
checkpoints:
  - name: customer_data_check
    data_source: customers.csv
    validators:
      - "null"
      - "duplicate"
      - "range"
      - "format"
    min_severity: medium
    fail_on_critical: true
    fail_on_high: false
    timeout_seconds: 3600
    tags:
      dataset: customers
      environment: production
    actions:
      - type: store_result
        store_path: ./validation_results
      - type: slack
        webhook_url: ${SLACK_WEBHOOK}
```

!!! info "체크포인트 설정 항목"
    | 설정 | 설명 | 기본값 |
    |-------|-------------|---------|
    | `name` | 체크포인트를 구분하는 고유 이름 | `"default_checkpoint"` |
    | `data_source` | 파일 경로나 연결 문자열 | `""` |
    | `validators` | 사용할 검증기 이름 목록 | 모든 검증기 |
    | `min_severity` | 결과에 포함할 최소 심각도 | `None` (모든 수준) |
    | `fail_on_critical` | 치명적인 문제가 발견되면 실패 처리 | `true` |
    | `fail_on_high` | 심각도가 높은 문제가 발견되면 실패 처리 | `false` |
    | `timeout_seconds` | 최대 실행 시간(초) | `3600` |
    | `tags` | 키와 값으로 지정하는 메타데이터 | `{}` |

설정 파일의 체크포인트를 실행합니다.

```bash
truthound checkpoint run customer_data_check --config truthound.yaml --strict
```

설정 파일 없이 한 번만 실행하려면 검사할 파일과 검증기를 명령에 직접 지정합니다.

```bash
truthound checkpoint run quick_check \
    --data customers.csv \
    --validators null,duplicate,range \
    --strict \
    --store ./validation_results
```

### GitHub Actions에서 실행

```yaml
# .github/workflows/data-quality.yml
name: Customer Data Quality

on:
  push:
    paths:
      - 'data/customers.csv'
  schedule:
    - cron: '0 6 * * *'  # Daily at 6 AM

jobs:
  validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.12'

      - name: Install Truthound
        run: pip install truthound

      - name: Validate Customer Data
        run: |
          truthound checkpoint run customer_data_check \
            --config truthound.yaml \
            --strict \
            --github-summary
```

## 실습 정리

이 실습에서 수행한 작업은 다음과 같습니다.

1. **스키마 학습**. 데이터 구조와 통계를 추론해 파일에 저장했습니다.
2. **검증 실행**. 내장 검증기로 데이터를 검사했습니다.
3. **결과 해석**. 심각도와 문제 유형을 확인했습니다.
4. **보고서 생성**. 공유할 수 있는 HTML 파일을 만들었습니다.
5. **데이터 수정**. 코드로 데이터를 정리하고 다시 검사했습니다.
6. **자동화**. 체크포인트를 정의하고 CI에서 실행하도록 설정했습니다.

## 다음 단계

- [검증기 가이드](../guides/validators.md)에서 내장 검증기 289종을 살펴봅니다.
- [CI/CD 연동](../guides/ci-cd.md)에서 검증 파이프라인 구성을 확인합니다.
- [사용자 정의 검증기](../tutorials/custom-validator.md)에서 새 규칙을 구현합니다.
- [데이터 소스](../guides/datasources.md)에서 데이터베이스와 클라우드 웨어하우스 연결 방법을 확인합니다.
