# 파일 기반 데이터 소스

> **AI 에이전트로 로컬 CSV·Parquet을 검사하려면** [데이터 검증 MCP 안내](../data-validation-mcp.md)에서 결측·중복 검사, 집계 프로파일링과 개인정보 표본 탐지에 맞는 Local 도구를 확인하세요. [실제 CSV·Parquet 실행 예제](../local-mcp-example.md)도 제공합니다. 이 페이지는 Python 파일 데이터 소스를 다룹니다.

이 문서에서는 CSV, Parquet, JSON 및 NDJSON 형식을 포함하여 Truthound의 파일 기반 데이터 원본을 다룹니다.

## 개요

파일 기반 데이터 소스는 Truthound에 데이터를 로드하는 가장 간단한 방법입니다. 대용량 파일을 효율적으로 처리하기 위해 Polars' lazy 평가를 사용합니다.

| 형식 | 확장 기능 | 스캔 기능 | Eager 적재 |
|--------|-----------|---------------|---------------|
| CSV | `.csv` | `pl.scan_csv()` | 아니요 |
| Parquet | `.parquet`, `.pq` | `pl.scan_parquet()` | 아니요 |
| JSON | `.json` | `pl.read_json()` | 예 |
| NDJSON | `.ndjson`, `.jsonl` | `pl.scan_ndjson()` | 아니요 |

## FileDataSource

`FileDataSource` 클래스는 모든 파일 기반 데이터 로드를 처리합니다.

### 기본 사용법

```python
from truthound.datasources import FileDataSource

# CSV file
source = FileDataSource("data.csv")

# Parquet file
source = FileDataSource("data.parquet")

# JSON file
source = FileDataSource("data.json")

# NDJSON / JSONL file
source = FileDataSource("data.ndjson")
source = FileDataSource("data.jsonl")
```

### 속성

```python
source = FileDataSource("users.csv")

# Get file path
print(source.path)        # PosixPath('users.csv')

# Get detected file type
print(source.file_type)   # 'csv'

# Get data source name (defaults to filename)
print(source.name)        # 'users.csv'

# Get schema
print(source.schema)
# {'id': ColumnType.INTEGER, 'name': ColumnType.STRING, ...}

# Get row count
print(source.row_count)   # 10000

# Get columns
print(source.columns)     # ['id', 'name', 'email', ...]
```

### 설정

`FileDataSourceConfig`은 파일 구문 분석 옵션을 제공합니다.

```python
from truthound.datasources import FileDataSource, FileDataSourceConfig

config = FileDataSourceConfig(
    # Schema inference
    infer_schema_length=10000,  # Rows to scan for schema (default: 10000)
    ignore_errors=False,        # Skip malformed rows (default: False)

    # CSV-specific options
    encoding="utf8",            # File encoding (default: "utf8")
    separator=",",              # Column separator (default: ",")

    # Performance options
    rechunk=False,              # Rechunk for better memory layout
    streaming=False,            # Use streaming mode for large files

    # Size limits
    max_rows=10_000_000,        # Maximum rows allowed
    max_memory_mb=4096,         # Maximum memory in MB
    sample_size=100_000,        # Default sample size
    sample_seed=42,             # Reproducible sampling
)

source = FileDataSource("large_data.csv", config=config)
```

## CSV 파일

CSV는 구성 가능한 파싱 옵션을 가진 가장 일반적인 형식입니다.

### 기본 CSV 로드

```python
from truthound.datasources import FileDataSource

source = FileDataSource("data.csv")
engine = source.get_execution_engine()
print(f"Rows: {engine.count_rows()}")
```

### 사용자 지정 구분자

```python
from truthound.datasources import FileDataSource, FileDataSourceConfig

# Tab-separated values
config = FileDataSourceConfig(separator="\t")
source = FileDataSource("data.tsv", config=config)

# Pipe-separated values
config = FileDataSourceConfig(separator="|")
source = FileDataSource("data.psv", config=config)

# Semicolon-separated (European locale)
config = FileDataSourceConfig(separator=";")
source = FileDataSource("data.csv", config=config)
```

### 인코딩 설정

```python
# UTF-8 (default)
config = FileDataSourceConfig(encoding="utf8")

# Latin-1
config = FileDataSourceConfig(encoding="iso-8859-1")

# Windows encoding
config = FileDataSourceConfig(encoding="cp1252")

source = FileDataSource("legacy_data.csv", config=config)
```

### 잘못된 데이터 처리

```python
# Skip malformed rows instead of failing
config = FileDataSourceConfig(ignore_errors=True)
source = FileDataSource("messy_data.csv", config=config)
```

### 스키마 추론

Polars은 초기 행을 스캔하여 스키마를 추론합니다.

```python
# Scan more rows for complex schemas
config = FileDataSourceConfig(infer_schema_length=50000)
source = FileDataSource("mixed_types.csv", config=config)

# Check inferred schema
print(source.schema)
```

## Parquet 파일

Parquet은 분석 작업 부하에 최적화된 컬럼형입니다.

### 기본 Parquet 로딩

```python
from truthound.datasources import FileDataSource

source = FileDataSource("data.parquet")
# or
source = FileDataSource("data.pq")
```

### Parquet의 특징

Parquet 파일은 효율적인 메타데이터 쿼리를 지원합니다.

```python
source = FileDataSource("data.parquet")

# Row count is available from metadata (no scan needed)
print(source.row_count)

# Schema is available from metadata
print(source.schema)

# Capabilities include ROW_COUNT
from truthound.datasources import DataSourceCapability
print(DataSourceCapability.ROW_COUNT in source.capabilities)  # True
```

### 재헌신

Parquet 파일을 포함한 더 나은 메모리 레이아웃을 위해:

```python
config = FileDataSourceConfig(rechunk=True)
source = FileDataSource("data.parquet", config=config)
```

## JSON 파일

JSON 파일은 열심히 로드됩니다(전체 파일을 메모리에 로드).

### 기본 JSON 로드

```python
from truthound.datasources import FileDataSource

source = FileDataSource("data.json")
```

### JSON 문서 구조

`.json` 파일은 하나의 완전한 JSON 문서여야 합니다.

```json
[
  {"id": 1, "name": "Alice", "age": 30},
  {"id": 2, "name": "Bob", "age": 25},
  {"id": 3, "name": "Charlie", "age": 35}
]
```

Truthound는 최상위 JSON 값을 다음 행 모델로 변환합니다.

| 최상위 값 | 행 모델 |
|-----------|---------|
| 객체 배열 | 객체 하나당 한 행 |
| 객체 | 객체 필드를 포함하는 한 행 |
| 스칼라 배열 | 배열 항목마다 `value` 한 행 |
| 스칼라 | `value` 열을 가진 한 행 |

중첩 객체와 배열은 Polars `Struct`, `List` 열로 보존됩니다. `.json`은 하나의
bounded 문서로 eager loading합니다. 대용량 또는 스트리밍 데이터는 line-delimited
lazy scan을 유지하는 `.ndjson` 또는 `.jsonl`을 사용하세요. 여러 JSON 문서를
`.json`에 연속해서 넣는 것은 허용하지 않으며 line-delimited 확장자를 사용해야
합니다.

## NDJSON / JSONL 파일입니다

Newline-delimited JSON (NDJSON/JSONL)은 대규모 데이터 세트에 이상적입니다.

### 기본 NDJSON 로딩

```python
from truthound.datasources import FileDataSource

# Both extensions are supported
source = FileDataSource("data.ndjson")
source = FileDataSource("data.jsonl")
```

### NDJSON 구조

각 줄은 별도의 JSON 객체입니다.

```
{"id": 1, "name": "Alice", "age": 30}
{"id": 2, "name": "Bob", "age": 25}
{"id": 3, "name": "Charlie", "age": 35}
```

### NDJSON 장점

- 게으른 로딩 지원 (`pl.scan_ndjson()`)
- 대용량 파일의 라인별 처리
- 샘플 행으로부터 스키마 추론

```python
config = FileDataSourceConfig(
    infer_schema_length=10000,  # Scan first 10k lines
    ignore_errors=True,         # Skip malformed lines
    rechunk=True,               # Better memory layout
)
source = FileDataSource("large_data.ndjson", config=config)
```

## 함께 일하는 LazyFrames

모든 파일 소스는 Polars LazyFrame에 대한 액세스를 제공합니다.

```python
source = FileDataSource("data.csv")

# Get LazyFrame for custom operations
lf = source.to_polars_lazyframe()

# Chain Polars operations
result = (
    lf
    .filter(pl.col("age") > 25)
    .select(["id", "name", "age"])
    .collect()
)
```

## 샘플링

대용량 파일의 경우, 메모리 사용량을 줄이기 위해 샘플링을 사용하십시오:

```python
source = FileDataSource("large_data.csv")

# Check if sampling is recommended
if source.needs_sampling():
    # Sample returns a PolarsDataSource (in-memory)
    sampled = source.sample(n=100_000, seed=42)

# Or use get_safe_sample()
safe_source = source.get_safe_sample()
```

> **참고**: 샘플링된 데이터가 메모리에 로드되기 때문에 `FileDataSource`에서 샘플링하면 `PolarsDataSource`가 반환됩니다.

## 검증 예제

validation API를 사용하여 파일 소스 사용하기:

```python
import truthound as th
from truthound.datasources import FileDataSource

# Create file source
source = FileDataSource("users.csv")

# Run validation
report = th.check(
    source=source,
    validators=["null", "duplicate"],
    columns=["id", "email"],
)

# Or with rules
report = th.check(
    source=source,
    rules={
        "id": ["not_null", "unique"],
        "email": ["not_null", {"type": "regex", "pattern": r".*@.*"}],
        "age": [{"type": "range", "min": 0, "max": 150}],
    },
)

print(f"Found {len(report.issues)} issues")
```

## 팩토리 함수

파일 소스를 만들기위한 편의 기능 :

```python
from truthound.datasources import from_file, get_datasource

# Using from_file
source = from_file("data.csv")
source = from_file("data.parquet")

# Using get_datasource (auto-detects file type)
source = get_datasource("data.csv")
source = get_datasource("data.json")
```

## 오류 처리

```python
from truthound.datasources import FileDataSource
from truthound.datasources.base import DataSourceError

try:
    source = FileDataSource("missing.csv")
except DataSourceError as e:
    print(f"Error: {e}")  # "File not found: missing.csv"

try:
    source = FileDataSource("data.xlsx")  # Unsupported
except DataSourceError as e:
    print(f"Error: {e}")
    # "Unsupported file type: .xlsx. Supported: ['.csv', '.json', '.parquet', '.pq', '.ndjson', '.jsonl']"
```

## 지원하는 확장 기능

| 확장 기능 | 형식 | 참고 |
|-----------|--------|-------|
| `.csv` | CSV | 콤마로 구분된 값 |
| `.parquet` | Parquet | 열 기반 바이너리 형식 |
| `.pq` | Parquet | 대체 확장 기능 |
| `.json` | JSON | 객체의 배열 |
| `.ndjson` | NDJSON | JSON으로 구분된 줄 바꾸기 |
| `.jsonl` | JSONL | JSON 라인 (NDJSON과 동일) |

> **참고**: Excel 파일(`.xlsx`, `.xls`)은 직접 지원되지 않습니다. 먼저 CSV 또는 Parquet으로 변환하거나 Pandas를 사용하여 로드한 다음 `PandasDataSource`로 변환합니다.

## 권장 사항

1. **Parquet을 대용량 데이터 세트에 사용** - 더 나은 압축 및 빠른 읽기
2. **스트리밍을 위해 JSON을 통해 NDJSON 사용** - 게으른 로딩 지원
3. 복잡한 스키마를 위한 **`infer_schema_length` 조정**
4. 지저분한 실제 데이터에 대한 **`ignore_errors` 사용**
5. **사용 `rechunk=True`** 여러 파일을 결합 할 때
6. **검증 전 샘플** 대용량 파일에 대한 탐색 분석
