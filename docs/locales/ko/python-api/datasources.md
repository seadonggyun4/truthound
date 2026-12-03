# 데이터 소스

다양한 데이터 시스템에 연결하기 위한 멀티 백엔드 데이터 소스 지원.

## 개요

Truthound은 DataSource 추상화를 통해 여러 데이터 백엔드를 지원합니다.

| 분류 | 원본 |
|----------|---------|
| **파일** | CSV, Parquet, NDJSON, JSON을 사용하여 데이터 전송 |
| **DataFrames** | Polars, 팬더 |
| **SQL 데이터베이스** | PostgreSQL, MySQL, SQLite, DuckDB |
| **클라우드 데이터 웨어하우스** | BigQuery, Snowflake, 레드 쉬프트, 데이터 브릭 |
| **엔터프라이즈** | 오라클, SQL 서버 |
| **빅 데이터** | 아파치 Spark |
| **NoSQL** | MongoDB, 탄성 검색 (비동기) |
| **스트리밍** | 아파치 카프카, 키네시스 (비동기) |

## 설치 및 의존성

각 데이터 소스는 특정 파이썬 패키지가 필요합니다. 코어 파일 형식 (CSV, JSON, Parquet, NDJSON, JSONL) 및 SQLite는 추가 종속성없이 내장되어 있습니다.

| 분류 | 데이터 소스 | 필요한 패키지 | 설치 명령 |
|----------|-------------|------------------|-----------------|
| **DataFrame** | Polars | (내장) | - |
| | 팬더 | `pandas` | `pip install truthound[pandas]` |
| | Spark | `pyspark` | `pip install truthound[spark]` |
| **코어 SQL** | SQLite | (내장) | - |
| | DuckDB | `duckdb` | `pip install truthound[duckdb]` |
| | PostgreSQL | `psycopg2` | `pip install truthound[postgresql]` |
| | MySQL | `pymysql` | `pip install truthound[mysql]` |
| **클라우드 DW** | BigQuery | `google-cloud-bigquery` | `pip install truthound[bigquery]` |
| | Snowflake | `snowflake-connector-python` | `pip install truthound[snowflake]` |
| | 레드시프트 | `redshift-connector` | `pip install truthound[redshift]` |
| | 데이터브릭스 | `databricks-sql-connector` | `pip install truthound[databricks]` |
| **엔터프라이즈** | 오라클 | `oracledb` | `pip install truthound[oracle]` |
| | SQL Server | `pymssql` (`pyodbc`도 사용 가능) | `pip install truthound[sqlserver]` |
| **NoSQL** | MongoDB | `pymongo` | `pip install truthound[mongodb]` |
| | Elasticsearch에서 검색 | `elasticsearch` | `pip install truthound[elasticsearch]` |
| **스트리밍** | 카프카 | `confluent-kafka` | `pip install truthound[kafka]` |
| | 키네시스는 | `aiobotocore` | `pip install truthound[kinesis]` |
| **파일** | NDJSON, JSON, Parquet, NDJSON, JSONL, 그리고 다른 모든 것 | (내장) | - |

### 다중 종속성 설치

```bash
# Install all enterprise data sources
pip install truthound[enterprise]

# Install every SQL provider driver used by the provider matrix
pip install truthound[sql-connectors]

# Install specific combinations
pip install truthound[postgresql,bigquery,spark]

# Install all optional dependencies
pip install truthound[all]
```

### 소스 코드 위치

| 분류 | 데이터 소스 | 원본 파일 |
|----------|-------------|-------------|
| DataFrame | Polars | `datasources/polars_source.py` |
| | 팬더 | `datasources/pandas_source.py` |
| | Spark | `datasources/spark_source.py` |
| 코어 SQL | SQLite | `datasources/sql/sqlite.py` |
| | DuckDB | `datasources/sql/duckdb.py` |
| | PostgreSQL | `datasources/sql/postgresql.py` |
| | MySQL | `datasources/sql/mysql.py` |
| 클라우드 DW | BigQuery | `datasources/sql/bigquery.py` |
| | Snowflake | `datasources/sql/snowflake.py` |
| | 레드시프트 | `datasources/sql/redshift.py` |
| | 데이터브릭스 | `datasources/sql/databricks.py` |
| 엔터프라이즈 | 오라클 | `datasources/sql/oracle.py` |
| | SQL 서버 | `datasources/sql/sqlserver.py` |
| NoSQL | MongoDB | `datasources/nosql/mongodb.py` |
| | Elasticsearch에서 검색 | `datasources/nosql/elasticsearch.py` |
| 스트리밍 | 카프카 | `datasources/streaming/kafka.py` |
| | 키네시스는 | `datasources/streaming/kinesis.py` |
| 파일 | adapters | `datasources/adapters.py` |

## BaseDataSource

모든 데이터 소스는 `BaseDataSource`에서 상속됩니다.

### 정의

```python
from truthound.datasources.base import BaseDataSource

class BaseDataSource(ABC, Generic[ConfigT]):
    """Abstract base class for all data sources."""

    source_type: str = "base"

    @property
    def name(self) -> str:
        """Get the data source name."""

    @property
    @abstractmethod
    def schema(self) -> dict[str, ColumnType]:
        """Column name to type mapping."""

    @property
    def columns(self) -> list[str]:
        """Get list of column names."""

    @property
    def row_count(self) -> int | None:
        """Get row count if efficiently available."""

    @property
    def capabilities(self) -> set[DataSourceCapability]:
        """Get supported capabilities."""

    @abstractmethod
    def to_polars_lazyframe(self) -> pl.LazyFrame:
        """Convert to Polars LazyFrame."""

    @abstractmethod
    def get_execution_engine(self) -> BaseExecutionEngine:
        """Return execution engine."""

    def needs_sampling(self) -> bool:
        """Check if sampling is needed for large datasets."""

    @abstractmethod
    def sample(self, n: int, seed: int | None = None) -> BaseDataSource:
        """Return sampled data source."""
```

### SQL 행 및 구현 계약

`BaseSQLDataSource.execute_query()`은 튜플 행에 대한 커서 열 이름으로 키 지정된 사전, PyMySQL `DictCursor`와 같은 매핑 행 및 `_mapping`을 노출하는 SQLAlchemy 스타일 행을 반환합니다. `execute_scalar()` 및 `row_count`는 동일한 정규화 계약을 사용합니다.

`to_polars_lazyframe()`은 무제한 테이블 덤프가 아닌 제한 된 폴백입니다. `fetch_size` 배치로 읽고 `materialization_row_limit`를 적용합니다. 소스가 더 큰 경우 `DataSourceSizeError`을 발생시킵니다. 호출자는 SQL 푸시 다운을 사용하거나 명시 적으로 `source.sample(n)`를 호출해야합니다.

SQL 공급자는 두 가지 지원되는 방법 중 하나에서 테이블 스키마를 찾을 수 있습니다.

- `_get_table_schema_query()`을 구현하고 공유 DB-API 쿼리 경로를 사용하는 경우; 또는
- 제공자 네이티브 메타데이터 API를 위해 `_fetch_schema()`을 구현합니다.
  BigQuery 테이블 메타데이터 또는 웨어하우스 특정 `DESCRIBE` 작업.

모든 광고된 제공자 클래스는 구체적이어야 합니다. Truthound은 사용자 지정 SQL 공급자가 구성될 때 적어도 하나의 스키마 전략을 구현한다는 것을 확인합니다. 릴리스 아티팩트는 또한 `truthound[sql-connectors]`을 설치한 후 모든 SQL 제공자 클래스를 검사합니다. 드라이버만 가져오는 것만으로는 충분하지 않습니다.

다음과 같이 공개 facade를 통해 SQL 소스를 사용합니다.

```python
import truthound as th

validation = th.check(source=source)
profile = th.profile(source=source.sample(10_000))
```

### 기능

```python
from truthound.datasources import DataSourceCapability

class DataSourceCapability(Enum):
    LAZY_EVALUATION = "lazy_evaluation"  # Supports lazy/deferred execution
    SQL_PUSHDOWN = "sql_pushdown"        # Can push operations to database
    SAMPLING = "sampling"                # Supports efficient sampling
    STREAMING = "streaming"              # Supports streaming/chunked reads
    SCHEMA_INFERENCE = "schema_inference"  # Can infer schema without full scan
    ROW_COUNT = "row_count"              # Can get row count efficiently
```

### ColumnType

```python
from truthound.datasources import ColumnType

class ColumnType(Enum):
    # Numeric types
    INTEGER = "integer"
    FLOAT = "float"
    DECIMAL = "decimal"

    # String types
    STRING = "string"
    TEXT = "text"

    # Date/Time types
    DATE = "date"
    DATETIME = "datetime"
    TIME = "time"
    DURATION = "duration"

    # Boolean
    BOOLEAN = "boolean"

    # Binary
    BINARY = "binary"

    # Complex types
    LIST = "list"
    STRUCT = "struct"
    JSON = "json"

    # Other
    NULL = "null"
    UNKNOWN = "unknown"
```

---

## 파일 소스

### FileDataSource

확장자를 기반으로 파일 형식을 자동으로 검색합니다.

```python
from truthound.datasources.polars_source import FileDataSource

# CSV
source = FileDataSource("data.csv")

# Parquet
source = FileDataSource("data.parquet")

# JSON
source = FileDataSource("data.json")

# NDJSON (newline-delimited JSON)
source = FileDataSource("data.ndjson")
```

### FileDataSourceConfig

```python
from truthound.datasources.polars_source import FileDataSourceConfig

config = FileDataSourceConfig(
    path="data.csv",
    name="my_data",
    max_rows=1_000_000,
    infer_schema_length=1000,
    n_rows=None,  # Limit rows to read
    encoding="utf-8",
)
source = FileDataSource(config=config)
```

---

## DataFrame 소스

### PolarsDataSource

```python
from truthound.datasources.polars_source import PolarsDataSource
import polars as pl

# From DataFrame
df = pl.read_csv("data.csv")
source = PolarsDataSource(df)

# From LazyFrame
lf = pl.scan_csv("data.csv")
source = PolarsDataSource(lf)
```

### PandasDataSource

```python
from truthound.datasources.pandas_source import PandasDataSource
import pandas as pd

pdf = pd.read_csv("data.csv")
source = PandasDataSource(pdf)
```

### DictDataSource

```python
from truthound.datasources.polars_source import DictDataSource

data = {"col1": [1, 2, 3], "col2": ["a", "b", "c"]}
source = DictDataSource(data)
```

---

## SQL 데이터베이스

### SQLiteDataSource

```python
from truthound.datasources.sql import SQLiteDataSource

# From table
source = SQLiteDataSource(
    database="mydb.db",
    table="users",
)

# With custom query
source = SQLiteDataSource(
    database="mydb.db",
    query="SELECT * FROM users WHERE active = 1",
)
```

### DuckDBDataSource

DuckDB은 Polars 통합이 뛰어난 프로세스 분석 데이터베이스입니다.

```python
from truthound.datasources.sql import DuckDBDataSource

# From table
source = DuckDBDataSource(
    database="analytics.duckdb",
    table="events",
)

# With custom query
source = DuckDBDataSource(
    database="analytics.duckdb",
    query="SELECT * FROM events WHERE date > '2024-01-01'",
)

# In-memory database
source = DuckDBDataSource(
    database=":memory:",
    query="SELECT 1 as id, 'test' as value",
)

# Read directly from Parquet file (DuckDB feature)
source = DuckDBDataSource.from_parquet("data/*.parquet")

# Read from CSV file
source = DuckDBDataSource.from_csv("data.csv")

# Create from Polars DataFrame
import polars as pl
df = pl.DataFrame({"id": [1, 2, 3], "value": ["a", "b", "c"]})
source = DuckDBDataSource.from_dataframe(df, "my_table")
```

### PostgreSQLDataSource

```python
from truthound.datasources.sql import PostgreSQLDataSource

# Basic connection
source = PostgreSQLDataSource(
    table="users",
    host="localhost",
    port=5432,
    database="mydb",
    user="postgres",
    password="secret",
)

# With schema
source = PostgreSQLDataSource(
    table="users",
    schema="public",
    host="localhost",
    database="mydb",
    user="postgres",
)

# With connection URL
source = PostgreSQLDataSource.from_connection_string(
    connection_string="postgresql://user:pass@localhost:5432/mydb",
    table="users",
)

# With custom query
source = PostgreSQLDataSource(
    host="localhost",
    database="mydb",
    user="postgres",
    query="SELECT id, email FROM users WHERE created_at > '2024-01-01'",
)
```

### MySQLDataSource

```python
from truthound.datasources.sql import MySQLDataSource

source = MySQLDataSource(
    table="orders",
    host="localhost",
    port=3306,
    database="mydb",
    user="root",
    password="secret",
)
```

---

## 클라우드 데이터 웨어하우스

### BigQueryDataSource

```python
from truthound.datasources.sql import BigQueryDataSource

# Basic usage
source = BigQueryDataSource(
    project="my-gcp-project",
    dataset="analytics",
    table="events",
)

# With credentials file
source = BigQueryDataSource(
    project="my-gcp-project",
    dataset="analytics",
    table="events",
    credentials_path="/path/to/credentials.json",
)

# With custom query
source = BigQueryDataSource(
    project="my-gcp-project",
    query="SELECT * FROM `analytics.events` WHERE date > '2024-01-01'",
)
```

### SnowflakeDataSource

```python
from truthound.datasources.sql import SnowflakeDataSource

# Password authentication
source = SnowflakeDataSource(
    account="myaccount",
    user="myuser",
    password="mypassword",
    database="MYDB",
    schema="PUBLIC",
    warehouse="COMPUTE_WH",
    table="USERS",
)

# Key-pair authentication
source = SnowflakeDataSource(
    account="myaccount",
    user="myuser",
    private_key_path="/path/to/key.p8",
    database="MYDB",
    schema="PUBLIC",
    warehouse="COMPUTE_WH",
    table="USERS",
)
```

### RedshiftDataSource

```python
from truthound.datasources.sql import RedshiftDataSource

# Password authentication
source = RedshiftDataSource(
    host="cluster.region.redshift.amazonaws.com",
    port=5439,
    database="mydb",
    user="myuser",
    password="mypassword",
    table="users",
)

# IAM authentication
source = RedshiftDataSource(
    host="cluster.region.redshift.amazonaws.com",
    database="mydb",
    iam_role="arn:aws:iam::123456789:role/RedshiftRole",
    table="users",
)
```

### DatabricksDataSource

```python
from truthound.datasources.sql import DatabricksDataSource

source = DatabricksDataSource(
    server_hostname="adb-123456789.azuredatabricks.net",
    http_path="/sql/1.0/warehouses/abc123",
    access_token="dapi...",
    catalog="main",
    schema="default",
    table="users",
)
```

---

## 엔터프라이즈 데이터베이스

### OracleDataSource

```python
from truthound.datasources.sql import OracleDataSource

# With service name
source = OracleDataSource(
    host="localhost",
    port=1521,
    service_name="ORCL",
    user="myuser",
    password="mypassword",
    table="USERS",
)
```

### SQLServerDataSource

```python
from truthound.datasources.sql import SQLServerDataSource

# SQL authentication
source = SQLServerDataSource(
    host="localhost",
    port=1433,
    database="mydb",
    user="sa",
    password="mypassword",
    table="users",
)

# Windows authentication
source = SQLServerDataSource(
    host="localhost",
    database="mydb",
    trusted_connection=True,
    table="users",
)
```

---

## 아파치 Spark

### SparkDataSource

```python
from truthound.datasources.spark_source import SparkDataSource
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("truthound").getOrCreate()
spark_df = spark.read.parquet("data.parquet")

source = SparkDataSource(spark_df)
```

---

## 팩토리 함수

### get_datasource()

입력에서 소스 유형을 자동 감지합니다.

```python
from truthound.datasources import get_datasource

# File path
source = get_datasource("data.csv")           # FileDataSource
source = get_datasource("data.parquet")       # FileDataSource
source = get_datasource("data.json")          # FileDataSource
source = get_datasource("data.ndjson")        # FileDataSource

# Polars DataFrame
source = get_datasource(polars_df)            # PolarsDataSource

# Pandas DataFrame
source = get_datasource(pandas_df)            # PandasDataSource

# Dictionary
source = get_datasource({"col": [1, 2, 3]})   # DictDataSource
```

> **참고**: `get_datasource()`은 `.db` (SQLite) 파일을 직접 지원하지 않습니다. SQLite 데이터베이스에는 `get_sql_datasource()`을 사용하십시오.

### get_sql_datasource()

연결 URL 또는 파일 경로에서 SQL 소스를 만듭니다.

```python
from truthound.datasources import get_sql_datasource

# SQLite database file (requires table parameter)
source = get_sql_datasource("mydb.db", table="users")

# PostgreSQL connection URL
source = get_sql_datasource(
    "postgresql://user:pass@localhost/db",
    table="users"
)
```

---

## 핵심 기능을 사용한 사용법

```python
import truthound as th
from truthound.datasources.sql import PostgreSQLDataSource, BigQueryDataSource, SQLiteDataSource

# Check
source = PostgreSQLDataSource(table="users", host="localhost", database="mydb")
report = th.check(source=source)

# Learn schema from database
source = SQLiteDataSource(database="mydb.db", table="users")
schema = th.learn(source=source)
schema.save("schema.yaml")

# Scan for PII
source = BigQueryDataSource(project="...", dataset="...", table="customers")
pii_report = th.scan(source=source)

# Profile
source = PostgreSQLDataSource(table="orders", host="localhost", database="mydb")
profile = th.profile(source=source)

# Mask
source = PostgreSQLDataSource(table="users", host="localhost", database="mydb")
masked_df = th.mask(source=source, strategy="hash")
```

---

## 쿼리 푸시다운

SQL 소스의 경우 Truthound은 유효성 검사 기준을 데이터베이스에 푸시할 수 있습니다.

```python
from truthound.datasources.sql import PostgreSQLDataSource

source = PostgreSQLDataSource(
    table="large_table",
    host="localhost",
    database="mydb",
)

# Enable pushdown - validations run on the database server
report = th.check(source=source, pushdown=True)

# Example: null_check becomes:
# SELECT COUNT(*) FROM table WHERE column IS NULL
```

---

## 샘플링

대규모 데이터 세트의 경우 샘플링을 사용하여 성능을 개선하십시오.

```python
source = PostgreSQLDataSource(table="huge_table", host="localhost", database="mydb")

# Check if sampling is needed
if source.needs_sampling():
    print(f"Dataset has {source.row_count:,} rows, sampling recommended")
    source = source.sample(n=100_000, seed=42)

report = th.check(source=source)
```

---

## 연결 풀링

SQL 소스는 연결 풀링을 지원합니다:

```python
from truthound.datasources.sql.base import SQLDataSourceConfig

config = SQLDataSourceConfig(
    table="users",
    host="localhost",
    database="mydb",
    pool_size=5,
    max_overflow=10,
    pool_timeout=30,
)
source = PostgreSQLDataSource(config=config)
```

---

## NoSQL 데이터베이스

### MongoDBDataSource (비동기식)

```python
from truthound.datasources import from_mongodb

# Connect to MongoDB
source = await from_mongodb(
    connection_string="mongodb://localhost:27017",
    database="mydb",
    collection="users",
)

async with source:
    lf = await source.to_polars_lazyframe_async()
    report = th.check(lf)
```

### ElasticsearchDataSource (비동기식)

```python
from truthound.datasources import from_elasticsearch

source = await from_elasticsearch(
    hosts=["http://localhost:9200"],
    index="logs",
    query={"match_all": {}},
)

async with source:
    lf = await source.to_polars_lazyframe_async()
```

---

## 스트리밍 플랫폼

### KafkaDataSource (비동기식)

```python
from truthound.datasources import from_kafka

source = await from_kafka(
    bootstrap_servers="localhost:9092",
    topic="events",
    group_id="truthound-validators",
)

async with source:
    async for batch in source.consume_batches(batch_size=1000):
        report = th.check(batch)
```

---

## 비동기 팩토리 기능

비동기 데이터 소스 (MongoDB, Elasticsearch, Kafka)의 경우 :

```python
from truthound.datasources import get_async_datasource

# Auto-detect async source type
source = await get_async_datasource(
    "mongodb://localhost:27017",
    database="mydb",
    collection="users",
)

# Check if source is async
from truthound.datasources import is_async_source, is_sync_source

if is_async_source(source):
    async with source:
        lf = await source.to_polars_lazyframe_async()
```

## 관련 문서

- [데이터 원본 가이드](../guides/datasources.md) - 자세한 구성
- [DataSources 아키텍처](../concepts/datasources-architecture.md) - 테크니컬 딥 다이빙
- [공연안내](../guides/performance.md) - 최적화 팁
