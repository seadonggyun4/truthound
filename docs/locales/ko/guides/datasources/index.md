# 데이터 원본 가이드

이 가이드는 Truthound을 Python API를 통해 다양한 데이터 백엔드에 연결하는 방법을 다룹니다. 연결 패턴, 인증 방법 및 데이터베이스 유효성 검사를위한 실제 워크 플로가 포함됩니다.

---

## 빠른 시작

```python
import truthound as th
from truthound.datasources import get_sql_datasource

# Quick data loading with th.read()
df = th.read("data.csv")                                     # File path
df = th.read({"a": [1, 2, 3], "b": ["x", "y", "z"]})         # Dict data
df = th.read("large_data.parquet", sample_size=10000)        # With sampling
df = th.read({"path": "data.csv", "delimiter": ";"})         # Config dict

# File-based validation
report = th.check("data.csv")

# Database validation
source = get_sql_datasource("mydb.db", table="users")
report = th.check(source=source)

# With query pushdown (runs on database server)
from truthound.datasources import PostgreSQLDataSource
source = PostgreSQLDataSource(table="users", host="localhost", database="mydb")
report = th.check(source=source, pushdown=True)
```

---

## 주요 워크플로우

### 워크플로우 1: 멀티 소스 검증 파이프라인

```python
import truthound as th
from truthound.datasources import PostgreSQLDataSource, BigQueryDataSource

# Define sources
sources = {
    "postgres_users": PostgreSQLDataSource(
        table="users", host="localhost", database="app"
    ),
    "bigquery_events": BigQueryDataSource(
        project="my-project", dataset="analytics", table="events"
    ),
}

# Validate all sources
results = {}
for name, source in sources.items():
    report = th.check(source=source)
    results[name] = report
    print(f"{name}: {len(report.issues)} issues found")
```

### 워크플로우 2: 교차 데이터베이스 비교

```python
import truthound as th
from truthound.validators import CrossTableRowCountValidator
from truthound.datasources import PostgreSQLDataSource, MySQLDataSource

# Source and target databases
source_db = PostgreSQLDataSource(table="users", host="source-db", database="app")
target_db = MySQLDataSource(table="users", host="target-db", database="app")

# Load data
source_data = source_db.to_polars_lazyframe().collect()
target_data = target_db.to_polars_lazyframe().collect()

# Compare row counts
validator = CrossTableRowCountValidator(
    reference_data=source_data,
    operator="==",
    tolerance=0.0
)
issues = validator.validate(target_data.lazy())
```

### 워크플로 3: 쿼리 모드 유효성 검사

```python
from truthound.datasources.sql import PostgreSQLDataSource

# Validate custom query results instead of entire table
source = PostgreSQLDataSource(
    database="analytics",
    host="localhost",
    query="""
        SELECT user_id, email, created_at
        FROM users
        WHERE status = 'active'
        AND created_at > '2024-01-01'
    """
)

# Validate query results
report = th.check(source=source, validators=["null", "email"])
```

### 워크플로우 4: 환경 기반 연결

```python
import os
from truthound.datasources.sql import PostgreSQLDataSource

# Set environment variables
# export DB_HOST=localhost
# export DB_NAME=myapp
# export DB_USER=readonly
# export DB_PASSWORD=secret

source = PostgreSQLDataSource(
    table="users",
    host=os.environ["DB_HOST"],
    database=os.environ["DB_NAME"],
    user=os.environ["DB_USER"],
    password=os.environ["DB_PASSWORD"],
)

# Or use from_env() where available
from truthound.datasources.sql import SnowflakeDataSource
source = SnowflakeDataSource.from_env(
    table="users",
    database="MY_DB",
    env_prefix="SNOWFLAKE",  # Reads SNOWFLAKE_USER, SNOWFLAKE_PASSWORD, etc.
)
```

---

## 개요

Truthound은 통합 추상화 계층을 통해 여러 데이터 백엔드를 지원합니다.

- **DataSource**: 데이터 저장 및 액세스에 대한 추상화
- **ExecutionEngine**: 유효성 검사 작업을 실행하기위한 추상화

이 아키텍처는 검증기가 Polars, 팬더, SQL 데이터베이스 및 Spark에서 원활하게 작업할 수 있도록 합니다.

> **중요: Python API에만 해당**
>
> DataSource 통합은 **Python API를 통해서만**에서 사용할 수 있습니다. CLI (`truthound check`, `truthound scan` 등)는 파일 기반 입력 (CSV, JSON, Parquet, NDJSON, JSONL) 만 지원합니다.
>
> SQL 데이터베이스, Spark 또는 Cloud Data Warehouse의 경우 아래 그림과 같이 `source=` 매개 변수와 함께 Python API를 사용 해야 합니다.

## DataSource으로 빠르게 시작

모든 핵심 API 기능(`check`, `scan`, `mask`, `profile`)은 DataSource 통합을 위한 `source` 파라미터를 지원합니다.

```python
import truthound as th
from truthound.datasources import get_sql_datasource

# Create a DataSource
source = get_sql_datasource("mydb.db", table="users")

# Use with all core API functions
report = th.check(source=source)           # Data validation
pii_report = th.scan(source=source)        # PII detection
profile = th.profile(source=source)        # Statistical profiling
masked_df = th.mask(source=source)         # Data masking

# You can also combine with other options
report = th.check(
    source=source,
    validators=["null", "duplicate"],
    min_severity="medium",
    parallel=True,
)
```

## 지원되는 데이터 소스

Truthound은 포괄적인 데이터 백엔드를 지원합니다.

| 분류 | 원본 |
|----------|---------|
| DataFrame | Polars, 팬더, PySpark |
| 코어 SQL | SQLite, PostgreSQL, MySQL |
| 클라우드 DW | BigQuery, Snowflake, 레드 쉬프트, 데이터 브릭 |
| 엔터프라이즈 | 오라클, SQL 서버 |
| 파일 | NDJSON, JSON, Parquet, NDJSON, JSONL, 그리고 다른 모든 것 |

### Polars (초등)

Polars은 가장 기본적인 기능 완전 백엔드입니다.

```python
import polars as pl
from truthound import check
from truthound.datasources import PolarsDataSource

df = pl.DataFrame({
    "id": [1, 2, 3],
    "name": ["Alice", "Bob", "Charlie"],
    "age": [25, 30, 35],
})

# Direct usage with check()
report = check(df, rules={...})

# Explicit DataSource usage
source = PolarsDataSource(df)
engine = source.get_execution_engine()
print(f"Row count: {engine.count_rows()}")
```

### 팬더

Native Panda는 필요할 때 자동 변환을 지원합니다.

```python
import pandas as pd
from truthound.datasources import PandasDataSource

df = pd.DataFrame({
    "id": [1, 2, 3],
    "value": [100, 200, 300],
})

source = PandasDataSource(df)
engine = source.get_execution_engine()
print(f"Null counts: {engine.count_nulls_all()}")
```

### SQL 데이터베이스

연결 풀링 및 쿼리 푸시다운 최적화가 포함된 SQL 소스.

#### SQLite

```python
from truthound.datasources.sql import SQLiteDataSource

# From file
source = SQLiteDataSource(table="users", database="data.db")

# From DataFrame (creates temporary DB)
import polars as pl
df = pl.DataFrame({"id": [1, 2], "name": ["A", "B"]})
source = SQLiteDataSource.from_dataframe(df, "test_table")

engine = source.get_execution_engine()
print(f"Distinct values: {engine.count_distinct('name')}")
```

#### PostgreSQL

```python
from truthound.datasources.sql import PostgreSQLDataSource

source = PostgreSQLDataSource(
    table="users",
    host="localhost",
    database="mydb",
    user="postgres",
    password="secret",
    schema_name="public",
)

# Or using connection string
source = PostgreSQLDataSource.from_connection_string(
    connection_string="postgresql://user:pass@localhost/db",
    table="users",
)
```

#### MySQL

```python
from truthound.datasources.sql import MySQLDataSource

source = MySQLDataSource(
    table="customers",
    host="localhost",
    database="mydb",
    user="root",
    password="secret",
)
```

### 클라우드 데이터 웨어하우스

#### 구글 BigQuery

```python
from truthound.datasources.sql import BigQueryDataSource

# Using service account credentials
source = BigQueryDataSource(
    table="users",
    project="my-gcp-project",
    dataset="my_dataset",
    credentials_path="/path/to/service-account.json",
)

# Using default credentials (ADC)
source = BigQueryDataSource(
    table="users",
    project="my-gcp-project",
    dataset="my_dataset",
)

# Cost-aware query execution
engine = source.get_execution_engine()
results = source.execute_with_cost_check(
    "SELECT * FROM large_table",
    max_bytes=1_000_000_000,  # 1GB limit
    max_cost_usd=1.0,         # $1 limit
)
```

#### Snowflake

```python
from truthound.datasources.sql import SnowflakeDataSource

# Password authentication
source = SnowflakeDataSource(
    table="users",
    account="myaccount",
    database="MY_DB",
    schema="PUBLIC",
    warehouse="COMPUTE_WH",
    user="myuser",
    password="mypassword",
)

# SSO authentication
source = SnowflakeDataSource(
    table="users",
    account="myaccount",
    database="MY_DB",
    authenticator="externalbrowser",
)

# Key-pair authentication
source = SnowflakeDataSource(
    table="users",
    account="myaccount",
    database="MY_DB",
    user="myuser",
    private_key_path="/path/to/rsa_key.pem",
)

# From environment variables
source = SnowflakeDataSource.from_env(
    table="users",
    database="MY_DB",
    env_prefix="SNOWFLAKE",  # Reads SNOWFLAKE_USER, SNOWFLAKE_PASSWORD, etc.
)
```

#### 아마존 레드시프트

```python
from truthound.datasources.sql import RedshiftDataSource

# Password authentication
source = RedshiftDataSource(
    table="users",
    host="cluster.abc123.us-east-1.redshift.amazonaws.com",
    database="mydb",
    user="admin",
    password="password",
    schema="public",
)

# IAM authentication
source = RedshiftDataSource(
    table="users",
    host="cluster.abc123.us-east-1.redshift.amazonaws.com",
    database="mydb",
    cluster_identifier="my-cluster",
    db_user="admin",
    iam_auth=True,
)

# From environment variables
source = RedshiftDataSource.from_env(
    table="users",
    env_prefix="REDSHIFT",
)
```

#### 데이터브릭스 SQL

```python
from truthound.datasources.sql import DatabricksDataSource

# Personal Access Token (PAT)
source = DatabricksDataSource(
    table="users",
    host="adb-12345.azuredatabricks.net",
    http_path="/sql/1.0/warehouses/abc123",
    access_token="dapi...",
    catalog="main",  # Unity Catalog
    schema="default",
)

# OAuth M2M
source = DatabricksDataSource(
    table="users",
    host="adb-12345.azuredatabricks.net",
    http_path="/sql/1.0/warehouses/abc123",
    client_id="...",
    client_secret="...",
    use_oauth=True,
    catalog="main",
    schema="default",
)

# Delta Lake features
history = source.get_table_history(limit=10)
source.optimize(zorder_by=["user_id"])
old_data = source.time_travel_query(version=5)
```

### 엔터프라이즈 데이터베이스

#### 오라클 데이터베이스

```python
from truthound.datasources.sql import OracleDataSource

# Using service name
source = OracleDataSource(
    table="USERS",
    host="oracle.example.com",
    service_name="ORCL",
    user="myuser",
    password="mypassword",
)

# Using SID
source = OracleDataSource(
    table="USERS",
    host="oracle.example.com",
    sid="ORCL",
    user="myuser",
    password="mypassword",
)

# Using TNS name
source = OracleDataSource.from_tns(
    table="USERS",
    tns_name="MYDB",
    user="myuser",
    password="mypassword",
)

# Oracle Wallet (for cloud databases)
source = OracleDataSource(
    table="USERS",
    dsn="mydb_high",
    user="ADMIN",
    password="password",
    wallet_location="/path/to/wallet",
)
```

#### 마이크로소프트 SQL 서버

```python
from truthound.datasources.sql import SQLServerDataSource

# SQL Server Authentication
source = SQLServerDataSource(
    table="Users",
    host="sqlserver.example.com",
    database="MyDB",
    user="sa",
    password="password",
    schema="dbo",
)

# Windows Authentication
source = SQLServerDataSource(
    table="Users",
    host="sqlserver.example.com",
    database="MyDB",
    trusted_connection=True,
)

# Azure SQL Database
source = SQLServerDataSource(
    table="Users",
    host="myserver.database.windows.net",
    database="MyDB",
    user="admin@myserver",
    password="password",
    encrypt=True,
)

# From connection string
source = SQLServerDataSource.from_connection_string(
    table="Users",
    connection_string="SERVER=myserver,1433;DATABASE=mydb;UID=user;PWD=pass",
)
```

### Spark

PySpark 대용량 데이터 세트에 대한 자동 샘플링 지원.

```python
from pyspark.sql import SparkSession
from truthound.datasources import SparkDataSource

spark = SparkSession.builder.getOrCreate()
df = spark.read.parquet("large_data.parquet")

# Create source with automatic sampling
source = SparkDataSource(df)

# Check if sampling is needed
if source.needs_sampling():
    source = source.sample(n=100_000)

engine = source.get_execution_engine()
```

### 파일 기반 소스

CSV, JSON, Parquet, NDJSON 및 JSONL 파일에서 직접 로드합니다.

```python
from truthound.datasources import FileDataSource

# CSV
source = FileDataSource("data.csv")

# Parquet
source = FileDataSource("data.parquet")

# JSON
source = FileDataSource("data.json")

# NDJSON (newline-delimited JSON)
source = FileDataSource("data.ndjson")

# JSONL (JSON Lines - same as NDJSON)
source = FileDataSource("data.jsonl")
```

## 팩토리 함수

### th.read() - 편리한 데이터 로딩

`th.read()` 함수는 다양한 소스에서 데이터를 로드하는 간단한 방법을 제공합니다.

```python
import truthound as th

# File paths
df = th.read("data.csv")
df = th.read("data.parquet")
df = th.read("data.json")

# Raw data dict (column-oriented)
df = th.read({"a": [1, 2, 3], "b": ["x", "y", "z"]})

# Config dict with options
df = th.read({"path": "data.csv", "delimiter": ";"})

# With sampling for large datasets
df = th.read("large_data.csv", sample_size=10000)

# Polars DataFrame/LazyFrame passthrough
df = th.read(existing_df)
df = th.read(existing_lf)
```

### 자동 감지

`get_datasource()` 함수는 입력 유형을 자동으로 감지합니다.

```python
from truthound import get_datasource

# Polars DataFrame
source = get_datasource(pl.DataFrame(...))

# Pandas DataFrame
source = get_datasource(pd.DataFrame(...))

# File path
source = get_datasource("data.csv")

# Dictionary
source = get_datasource({"a": [1, 2, 3], "b": ["x", "y", "z"]})
```

### SQL 팩토리

```python
from truthound import get_sql_datasource

# SQLite
source = get_sql_datasource("data.db", table="users")

# PostgreSQL
source = get_sql_datasource(
    "postgresql://user:pass@localhost/db",
    table="users",
)
```

### 편의 함수

```python
from truthound.datasources import from_polars, from_pandas, from_file, from_dict

source = from_polars(polars_df)
source = from_pandas(pandas_df)
source = from_file("data.csv")
source = from_dict({"col1": [1, 2], "col2": ["a", "b"]})
```

## 실행 엔진

실행 엔진은 실제 검증 작업을 처리합니다.

### PolarsExecutionEngine

Polars' lazy evaluation을 사용하는 기본 엔진.

```python
from truthound.execution import PolarsExecutionEngine

engine = PolarsExecutionEngine(lazyframe)

# Core operations
engine.count_rows()
engine.get_columns()
engine.count_nulls("column")
engine.count_distinct("column")

# Statistics
engine.get_stats("numeric_column")
# Returns: {count, null_count, mean, min, max, sum, std, median, q25, q75}

# Aggregations
from truthound.execution import AggregationType
engine.aggregate({
    "col1": AggregationType.SUM,
    "col2": AggregationType.COUNT_DISTINCT,
})
```

Polars·Pandas·SQL 중복 연산은 NULL을 포함한 그룹에서 첫 행을 제외한 중복 행 수를 계산합니다. 중복 표본은 `_count`, `cnt`라는 실제 열을 보존하고 내부 집계 별칭으로 덮어쓰지 않습니다. 그룹 열은 비어 있지 않고 중복 없이 존재해야 합니다. 표본 `limit=0`은 빈 그룹 결과이며 음수는 거부합니다. Pandas 그룹 표본의 결측 스칼라 키는 `None`으로 정규화합니다. SQL 중복 수는 방언별 다중 열 `COUNT(DISTINCT ...)` 대신 그룹 하위 쿼리를 사용하고 표본 한도는 소스의 페이지 방언을 따릅니다.

SQL `aggregate`는 일반 SQL 구현이 없는 median·표준편차·분산·first·last를 공유하는 제한된 Polars 경로로 계산합니다. `max_rows_for_polars`를 넘으면 `ExecutionSizeError`이며 미지원 pushdown을 계산된 null로 반환하지 않습니다. 지원 집계는 SQL에서 수행하고 특수 열 이름의 출력 별칭을 인용합니다. 빈 집계 요청은 `{}`입니다. SQL과 fallback 혼합 요청은 소스를 따로 읽을 수 있으며 DB 스냅샷 트랜잭션을 만들지 않습니다.

### SQLExecutionEngine

SQL 엔진은 Query Pushdown을 지원합니다.

```python
from truthound.execution import SQLExecutionEngine

engine = SQLExecutionEngine(sql_datasource)

# Operations are pushed to the database
engine.count_matching("age > 30")  # Runs: SELECT COUNT(*) WHERE age > 30
engine.count_in_range("salary", min_value=50000, max_value=100000)
engine.count_duplicates(["email"])
```

### PandasExecutionEngine

호환성을 위한 네이티브 팬더 작업.

```python
from truthound.execution import PandasExecutionEngine

engine = PandasExecutionEngine(pandas_df)
engine.get_value_counts("category")
```

## 크기 제한 및 샘플링

### 설정

```python
from truthound.datasources.base import DataSourceConfig

config = DataSourceConfig(
    max_rows=10_000_000,      # Maximum rows allowed
    max_memory_mb=4096,        # Maximum memory in MB
    sample_size=100_000,       # Default sample size
    sample_seed=42,            # Reproducible sampling
)
```

### 제한 확인

```python
source = PolarsDataSource(large_df)

# Check if sampling is needed
if source.needs_sampling():
    print("Data exceeds limits, sampling recommended")
    source = source.sample(n=100_000)

# Get safe sample (auto-samples if needed)
safe_source = source.get_safe_sample()
```

### 크기 경고

`check()` API를 사용할 때, 대규모 데이터 세트에 대한 경고를 받게 됩니다.

```python
from truthound import check

# Warning will be emitted if data exceeds limits
report = check(large_source, rules={...})
# WARNING: Data source exceeds recommended size limits...
```

## 열 형식

백엔드에 걸쳐 통합된 열 형식 표현:

```python
from truthound.datasources import ColumnType

# Numeric types
ColumnType.INTEGER
ColumnType.FLOAT
ColumnType.DECIMAL

# String types
ColumnType.STRING
ColumnType.TEXT

# Date/Time types
ColumnType.DATE
ColumnType.DATETIME
ColumnType.TIME
ColumnType.DURATION

# Boolean
ColumnType.BOOLEAN

# Binary
ColumnType.BINARY

# Complex types
ColumnType.LIST
ColumnType.STRUCT
ColumnType.JSON

# Other
ColumnType.NULL
ColumnType.UNKNOWN
```

### 유형 검사

```python
source = PolarsDataSource(df)

# Get schema
schema = source.schema
# {'id': ColumnType.INTEGER, 'name': ColumnType.STRING, ...}

# Get columns by type
numeric_cols = source.get_numeric_columns()
string_cols = source.get_string_columns()
datetime_cols = source.get_datetime_columns()

# Check specific column type
col_type = source.get_column_type("my_column")
```

## 연결 풀링 (SQL)

SQL 데이터 원본은 효율성을 위해 연결 풀링을 사용합니다.

```python
from truthound.datasources.sql import SQLDataSourceConfig

config = SQLDataSourceConfig(
    pool_size=5,              # Connection pool size
    pool_timeout=30.0,        # Timeout for acquiring connection
    query_timeout=300.0,      # Query execution timeout
    fetch_size=10000,         # Rows to fetch at a time
)

source = PostgreSQLDataSource(
    table="users",
    host="localhost",
    config=config,
)
```

## Spark 특정 기능

### 분할

```python
source = SparkDataSource(spark_df)

# Repartition for better distribution
source = source.repartition(num_partitions=10)

# Coalesce to reduce partitions
source = source.coalesce(num_partitions=2)
```

### 지속성

```python
# Persist in memory for repeated access
source = source.persist()

# Get execution plan
print(source.explain(extended=True))

# Unpersist when done
source = source.unpersist()
```

### 안전 한계

Spark 소스는 드라이버 OOM을 방지하기 위해 보수적 인 제한이 있습니다 :

```python
from truthound.datasources.spark_source import SparkDataSourceConfig

config = SparkDataSourceConfig(
    max_rows_for_local=100_000,    # Max rows to collect to driver
    persist_sampled=True,           # Persist sampled data
    force_sampling=False,           # Always sample
)
```

## Validator와 함께 사용하기

DataSources은 검증 API와 원활하게 통합됩니다.

```python
from truthound import check
from truthound.datasources import get_datasource

# Create source
source = get_datasource("data.csv")

# Use with check() API
report = check(
    source,  # Pass source directly
    rules={
        "id": ["not_null", "unique"],
        "email": ["not_null", {"type": "regex", "pattern": r".*@.*"}],
    },
)

# Or pass to check() with source parameter
report = check(
    df,  # Original data
    source=source,  # Explicit source
    rules={...},
)
```

## 권장 사항

1. **사용 Polars** 가능한 경우 - 가장 최적화된 백엔드입니다.
2. **대규모 데이터 세트 샘플** 메모리 문제를 피하기 위해 유효성 검사 전
3. **SQL 푸시다운 사용** 데이터베이스 소스 - 서버에서 실행중인 작업
4. **연결 풀 설정** 당신의 작업 양에 적합하게
5. **`needs_sampling()` 확인** 알 수없는 크기의 데이터를 처리하기 전에
6. **팩토리 함수 사용** 편의 및 유형 자동 감지

## 아키텍처

```
┌───────────────────────────────────────────────────────────────────────────┐
│                         Truthound Validators                               │
├───────────────────────────────────────────────────────────────────────────┤
│                         Execution Engines                                  │
│   ┌─────────────┐   ┌─────────────┐   ┌─────────────┐   ┌─────────────┐  │
│   │   Polars    │   │   Pandas    │   │    SQL      │   │   Spark     │  │
│   │   Engine    │   │   Engine    │   │   Engine    │   │   Engine    │  │
│   └─────────────┘   └─────────────┘   └─────────────┘   └─────────────┘  │
├───────────────────────────────────────────────────────────────────────────┤
│                          Data Sources                                      │
│  ┌──────────────────────────────────────────────────────────────────────┐ │
│  │ DataFrame: Polars, Pandas, PySpark                                   │ │
│  ├──────────────────────────────────────────────────────────────────────┤ │
│  │ Core SQL: SQLite, PostgreSQL, MySQL                                  │ │
│  ├──────────────────────────────────────────────────────────────────────┤ │
│  │ Cloud DW: BigQuery, Snowflake, Redshift, Databricks                  │ │
│  ├──────────────────────────────────────────────────────────────────────┤ │
│  │ Enterprise: Oracle, SQL Server                                       │ │
│  ├──────────────────────────────────────────────────────────────────────┤ │
│  │ File: CSV, Parquet, JSON, NDJSON                                     │ │
│  └──────────────────────────────────────────────────────────────────────┘ │
└───────────────────────────────────────────────────────────────────────────┘
```

## 설치

다른 데이터 소스는 다른 종속성을 필요로 합니다:

```bash
# Core (always available)
pip install truthound

# Cloud Data Warehouses
pip install truthound[bigquery]     # Google BigQuery
pip install truthound[snowflake]    # Snowflake
pip install truthound[redshift]     # Amazon Redshift
pip install truthound[databricks]   # Databricks SQL

# Enterprise Databases
pip install truthound[oracle]       # Oracle Database
pip install truthound[sqlserver]    # SQL Server

# DataFrame Libraries
pip install truthound[spark]        # PySpark

# All enterprise sources
pip install truthound[enterprise]
```

## 사용 가능한 소스 확인

```python
from truthound.datasources.sql import get_available_sources, check_source_available

# Get all sources and their availability
sources = get_available_sources()
for name, cls in sources.items():
    status = "available" if cls is not None else "not installed"
    print(f"{name}: {status}")

# Check specific source
if check_source_available("bigquery"):
    from truthound.datasources.sql import BigQueryDataSource
    # Use BigQuery...
```

---

## NoSQL 데이터 소스

Truthound은 문서 기반 및 검색 기반 데이터 유효성 검사를 위해 NoSQL 데이터베이스를 지원합니다.

### MongoDB

**설치**:
```bash
pip install truthound[mongodb]
# or
pip install motor
```

**사용법**:
```python
from truthound.datasources import from_mongodb

# Async MongoDB data source
source = await from_mongodb(
    connection_string="mongodb://localhost:27017",
    database="mydb",
    collection="users",
)

async with source:
    schema = await source.get_schema_async()
    lf = await source.to_polars_lazyframe_async()
```

**MongoDB 아틀라스**:
```python
import os
from truthound.datasources import from_atlas

# Set MONGODB_ATLAS_URI environment variable with your connection string
# export MONGODB_ATLAS_URI="mongodb+srv://<username>:<password>@<cluster>.mongodb.net"

source = await from_atlas(
    connection_string=os.environ["MONGODB_ATLAS_URI"],
    database="mydb",
    collection="users",
)
```

### Elasticsearch에서 검색

**설치**:
```bash
pip install truthound[elasticsearch]
# or
pip install elasticsearch[async]
```

**사용법**:
```python
from truthound.datasources import from_elasticsearch

source = await from_elasticsearch(
    hosts=["http://localhost:9200"],
    index="users",
    query={"match_all": {}},  # Optional query filter
)

async with source:
    lf = await source.to_polars_lazyframe_async()
```

---

## 스트리밍 데이터 소스

Truthound은 실시간 데이터 검증을 위한 스트리밍 플랫폼을 지원합니다.

### 아파치 카프카

**설치**:
```bash
pip install truthound[kafka]
# or
pip install aiokafka
```

**사용법**:
```python
from truthound.datasources import from_kafka

# Kafka consumer data source
source = await from_kafka(
    bootstrap_servers="localhost:9092",
    topic="user-events",
    group_id="truthound-validator",
    auto_offset_reset="earliest",
)

async with source:
    # Consume messages as DataFrame
    async for batch in source.consume_batches(batch_size=1000):
        report = th.check(batch, validators=["null", "format"])
```

### 카프카

**사용법**:
```python
from truthound.datasources import from_confluent

source = await from_confluent(
    bootstrap_servers="pkc-xxx.confluent.cloud:9092",
    topic="user-events",
    api_key="your-api-key",
    api_secret="your-api-secret",
)
```

---

## 비동기 데이터 소스

I/O 바인딩 워크로드의 경우 Truthound은 완전한 비동기/await 호환성을 통해 비동기 데이터 소스를 지원합니다.

### 비동기 프로토콜

```python
from truthound.datasources import (
    AsyncDataSourceProtocol,
    AsyncConnectableProtocol,
    AsyncStreamableProtocol,
    AsyncQueryableProtocol,
)
```

### 비동기 팩토리 기능

```python
from truthound.datasources import (
    get_async_datasource,
    from_mongodb,
    from_elasticsearch,
    from_kafka,
    from_confluent,
    from_atlas,
    detect_async_datasource_type,
    is_native_async_source,
)

# Auto-detect async data source
source = await get_async_datasource(
    "mongodb://localhost:27017",
    database="mydb",
    collection="users",
)
```

### 동기화-비동기 어댑터

동기화 및 비동기 데이터 소스 간 변환:

```python
from truthound.datasources import (
    SyncToAsyncAdapter,
    AsyncToSyncAdapter,
    adapt_to_async,
    adapt_to_sync,
    is_async_source,
    is_sync_source,
)

# Wrap sync source for async usage
sync_source = PolarsDataSource(df)
async_source = adapt_to_async(sync_source)

# Wrap async source for sync usage
async_source = await from_mongodb(...)
sync_source = adapt_to_sync(async_source)
```

### 비동기 기본 클래스

```python
from truthound.datasources import (
    AsyncBaseDataSource,
    AsyncDataSourceConfig,
    AsyncConnectionPool,
)

class MyAsyncDataSource(AsyncBaseDataSource):
    async def connect(self) -> None:
        ...

    async def to_polars_lazyframe_async(self) -> pl.LazyFrame:
        ...
```

---

## 최적화된 팬더 변환

대형 팬더 DataFrames의 경우, 메모리 효율을 높이기 위해 최적화된 변환기를 사용하십시오.

```python
from truthound.datasources import (
    OptimizedPandasDataSource,
    OptimizedPandasConfig,
    DataFrameOptimizer,
    optimize_pandas_to_polars,
    estimate_polars_memory,
    get_optimal_chunk_size,
)

# Estimate memory before conversion
memory_estimate = estimate_polars_memory(pandas_df)
print(f"Estimated Polars memory: {memory_estimate / 1024**2:.1f} MB")

# Get optimal chunk size for conversion
chunk_size = get_optimal_chunk_size(pandas_df)

# Optimized conversion
config = OptimizedPandasConfig(
    chunk_size=chunk_size,
    use_pyarrow=True,
    preserve_index=False,
)
source = OptimizedPandasDataSource(pandas_df, config=config)
```

---

## 더 읽기

- **[데이터 소스 아키텍처](../../concepts/datasources-architecture.md)** - 디자인 패턴, 확장성 가이드 및 품질 평가
- **[아키텍처 개요](../../concepts/architecture.md)** - 전체 시스템 아키텍처
- **[문서 개요](../../index.md)** - 주요 문서


## 실행 엔진 view 수명주기

`SQLExecutionEngine.filter_by_condition(condition)`은 게으른 SQL 하위 쿼리 엔진을 반환합니다. 신뢰할 수 있는 SQL 술어는 원래 공급자에서 실행됩니다. 중첩된 필터링 및 샘플링은 뷰를 보존하고 부모 연결을 빌려줍니다. 모든 보기가 끝날 때까지 부모 데이터 소스를 유지합니다. 기본 엔진 임시 필터/카운트와 안전 NumPy 샘플은 부모를 닫지 않고 오류를 포함하여 자식 컨텍스트를 입력/종료합니다. 선택 [MCP 프로파일 코어](../mcp.md#native-execution-engines-and-general-stores)는 운영자 소유의 유지 술어/퀴/익스프레스 자식 별칭을 선택합니다.


`execution-dask` extra는 네이티브 Dask 실행 runtime을 설치합니다. 분산 FIRST/LAST 집계는 개수로 대체하지 않고 backend 연산으로 값을 선택하며 null·빈 결과를 보존합니다. 순서 없는 분산 자료의 전역 순서를 보장하지 않으며 네이티브 backend 순서가 적용됩니다.

SQL 실행 엔진 `get_stats`는 Core Polars 구현으로 표본 표준편차·중앙값·선형
분위수를 포함한 전체 수치 통계를 계산합니다. 구체화 전에
`max_rows_for_polars`를 적용하며 초과하면 가상의 `None` 통계를 반환하지 않고
`ExecutionSizeError`를 발생시킵니다. 제한된 소스를 클라이언트로 전송할 수
있으며 개별 지원 집계는 계속 SQL pushdown을 사용합니다.

범위·집합 피연산자는 SQLite·DuckDB·PostgreSQL·MySQL에서 드라이버 매개변수를
사용하며 필터·샘플 래퍼에도 적용됩니다. PostgreSQL·MySQL 정규식 패턴도
바인딩합니다. 나머지 제공자는 이 피연산자를 제한된 네이티브 Polars로 처리하며,
제공자별 정규식 문법은 네이티브 정규식 pushdown에서만 유지됩니다. 따옴표가
포함된 값도 SQL 조각이 아닌 데이터입니다. 원시 SQL 조건 API는 기존의 명시적
SQL 계약을 유지합니다. SQLite·DuckDB 로컬 네이티브 회귀 검증이 있으며,
PostgreSQL·MySQL·클라우드의 새 실제 서버 검증을 주장하지 않습니다.

실행 엔진은 양쪽 경계가 없는 범위를 NULL 행을 포함한 전체 행으로 처리하며, 범위 밖 행 수는 0입니다. 공유 fallback도 같은 계약을 따릅니다.
