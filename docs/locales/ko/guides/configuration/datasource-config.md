# DataSource 구성

Truthound은 통합 구성 패턴으로 여러 데이터 원본 백엔드를 지원합니다.

## 빠른 시작

```python
from truthound.datasources import get_datasource

# Auto-detect source type
ds = get_datasource(df)  # Polars/Pandas DataFrame
ds = get_datasource("data.parquet")  # File path
ds = get_datasource("postgresql://user:pass@localhost/db", table="users")
```

## DataSourceConfig

모든 데이터 원본에 대한 기본 구성입니다.

```python
from truthound.datasources.base import DataSourceConfig

config = DataSourceConfig(
    name="my_source",
    max_rows=10_000_000,        # Size limit before sampling
    max_memory_mb=4096,         # Memory limit (4GB)
    sample_size=100_000,        # Default sample size
    sample_seed=42,             # Reproducible sampling
    cache_schema=True,          # Cache schema info
    strict_types=False,         # Strict type checking
    metadata={},                # Custom metadata
)
```

### 기본값

| 매개변수 | 기본값 | 설명 |
|-----------|---------|-------------|
| `max_rows` | 10,000,000 | 샘플링을 요구하기 전에 최대 행 |
| `max_memory_mb` | 4,096 | 메모리 제한(MB) |
| `sample_size` | 100,000 | 기본 샘플 크기 |
| `sample_seed` | 42 | 재현 가능한 샘플링을 위한 시드 |
| `cache_schema` | True | 캐시 스키마 정보 |
| `strict_types` | False | 엄격한 형식 검사 사용 |

## SQL DataSource 구성

### SQLDataSourceConfig

SQL 데이터 원본에 대한 확장된 구성.

```python
from truthound.datasources.sql.base import SQLDataSourceConfig

config = SQLDataSourceConfig(
    # Inherited from DataSourceConfig
    max_rows=10_000_000,

    # SQL-specific
    pool_size=5,                    # Connection pool size
    pool_timeout=30.0,              # Pool acquire timeout
    query_timeout=300.0,            # Query timeout (5 min)
    fetch_size=10000,               # Rows per fetch batch
    materialization_row_limit=100_000,  # Max rows for a Polars fallback
    use_server_side_cursor=False,   # Server-side cursors
    schema_name=None,               # Database schema
)
```

`max_rows`는 DataSource 전체 안전 한도이고, `materialization_row_limit`는
Python 메모리에서 Polars fallback을 수행할 때의 더 엄격한 한도입니다. fallback은
`fetch_size` batch로 `limit + 1`행까지 확인하므로 동시 데이터 증가를 감지하며,
일부 데이터가 전체 결과인 것처럼 성공 처리되지 않습니다.

| 설정 | 기본값 | 의미 |
|------|--------|------|
| `fetch_size` | 10,000 | fallback batch당 요청할 최대 행 수 |
| `materialization_row_limit` | 100,000 | 완전한 Polars fallback으로 허용할 최대 행 수 |
| `use_server_side_cursor` | False | provider별 server cursor 선호 설정 |

### 연결 풀링

```python
from truthound.datasources.sql.base import SQLConnectionPool

pool = SQLConnectionPool(
    connection_factory=create_connection,
    size=5,                # Max connections
    timeout=30.0,          # Acquire timeout
)

# Context manager usage
with pool.acquire() as conn:
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users")
```

## 데이터베이스별 구성

### PostgreSQL

```python
from truthound.datasources.sql.postgresql import (
    PostgreSQLDataSource,
    PostgreSQLDataSourceConfig,
)

# Option 1: Direct parameters
ds = PostgreSQLDataSource(
    table="users",
    host="localhost",
    port=5432,
    database="mydb",
    user="postgres",
    password="secret",
    schema_name="public",
)

# Option 2: Connection string
ds = PostgreSQLDataSource.from_connection_string(
    "postgresql://postgres:secret@localhost:5432/mydb",
    table="users",
    schema_name="public",
)

# Option 3: Full config
config = PostgreSQLDataSourceConfig(
    host="localhost",
    port=5432,
    database="mydb",
    user="postgres",
    password="secret",
    sslmode="require",              # SSL mode
    application_name="truthound",   # Application name
    schema_name="public",
    pool_size=10,
    query_timeout=600.0,
)
```

| 매개변수 | 기본값 | 설명 |
|-----------|---------|-------------|
| `host` | localhost | 데이터베이스 호스트 |
| `port` | 5432 | PostgreSQL 포트 |
| `database` | postgres | 데이터베이스 이름 |
| `user` | postgres | 사용자 이름 |
| `sslmode` | prefer | SSL 모드(사용 안 함, 필요, verify-ca, verify-full) |
| `application_name` | truthound | 프로그램 식별자 |
| `schema_name` | public | 기본 스키마 |

### MySQL

```python
from truthound.datasources.sql.mysql import (
    MySQLDataSource,
    MySQLDataSourceConfig,
)

ds = MySQLDataSource(
    table="users",
    host="localhost",
    port=3306,
    database="mydb",
    user="root",
    password="secret",
)

# Full config
config = MySQLDataSourceConfig(
    host="localhost",
    port=3306,
    database="mysql",
    user="root",
    password="",
    charset="utf8mb4",
    ssl=None,                # SSL config dict
    autocommit=True,
)
```

| 매개변수 | 기본값 | 설명 |
|-----------|---------|-------------|
| `host` | localhost | 데이터베이스 호스트 |
| `port` | 3306 | MySQL 포트 |
| `database` | mysql | 데이터베이스 이름 |
| `user` | root | 사용자 이름 |
| `charset` | utf8mb4 다운로드 | 캐릭터 세트 |
| `autocommit` | True | 자동 커밋 모드 |

### SQLite

```python
from truthound.datasources.sql.sqlite import (
    SQLiteDataSource,
    SQLiteDataSourceConfig,
)

# In-memory database
ds = SQLiteDataSource(
    table="users",
    database=":memory:",
)

# File database
ds = SQLiteDataSource(
    table="users",
    database="./data.db",
)

# Query mode
ds = SQLiteDataSource(
    query="SELECT * FROM users WHERE active = 1",
    database="./data.db",
)

# Full config
config = SQLiteDataSourceConfig(
    database=":memory:",
    timeout=5.0,
    detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
    isolation_level=None,
)
```

## 클라우드 데이터 웨어하우스 구성

### 기본 클라우드 구성

```python
from truthound.datasources.sql.cloud_base import CloudDWConfig

config = CloudDWConfig(
    project=None,              # Cloud project
    warehouse=None,            # Warehouse name
    region=None,               # Cloud region
    role=None,                 # Access role
    timeout=300,               # Query timeout
    use_cache=True,            # Result caching
    credentials_path=None,     # Path to credentials file
    credentials_dict={},       # Credentials as dict
)
```

### 구글 BigQuery

```python
from truthound.datasources.sql.bigquery import (
    BigQueryDataSource,
    BigQueryConfig,
)

ds = BigQueryDataSource(
    table="users",
    project="my-project",
    dataset="my_dataset",
    credentials_path="./service-account.json",
    location="US",
)

# Full config
config = BigQueryConfig(
    dataset="my_dataset",
    location="US",
    use_legacy_sql=False,
    maximum_bytes_billed=10_000_000_000,  # Cost control
    job_timeout=300,
)
```

| 매개변수 | 기본값 | 설명 |
|-----------|---------|-------------|
| `dataset` | None | BigQuery 데이터 세트 |
| `location` | None | 데이터 위치 |
| `use_legacy_sql` | False | 기존 SQL 구문 사용 |
| `maximum_bytes_billed` | None | 비용 제어 제한 |
| `job_timeout` | 300 | 작업 시간 초과( 초) |

### Snowflake

```python
from truthound.datasources.sql.snowflake import (
    SnowflakeDataSource,
    SnowflakeConfig,
)

ds = SnowflakeDataSource(
    table="users",
    account="xy12345.us-east-1",
    user="myuser",
    database="MYDB",
    schema="PUBLIC",
    warehouse="COMPUTE_WH",
    password="secret",
    role="ANALYST",
)

# Full config
config = SnowflakeConfig(
    account=None,
    user=None,
    password=None,
    database=None,
    schema_name="PUBLIC",
    warehouse=None,
    role=None,
    authenticator="snowflake",       # snowflake, externalbrowser, oauth
    private_key_path=None,           # Key-pair auth
    private_key_passphrase=None,
    token=None,                       # OAuth token
    client_session_keep_alive=True,
)
```

### 아마존 레드시프트

```python
from truthound.datasources.sql.redshift import (
    RedshiftDataSource,
    RedshiftConfig,
)

ds = RedshiftDataSource(
    table="users",
    host="cluster.region.redshift.amazonaws.com",
    port=5439,
    database="mydb",
    user="admin",
    password="secret",
)

# IAM authentication
config = RedshiftConfig(
    host=None,
    port=5439,
    database=None,
    user=None,
    password=None,
    iam_auth=False,                  # Use IAM auth
    cluster_identifier=None,
    db_user=None,
    access_key_id=None,
    secret_access_key=None,
    session_token=None,
    ssl=True,
    ssl_mode="verify-ca",
)
```

### 데이터브릭스

```python
from truthound.datasources.sql.databricks import (
    DatabricksDataSource,
    DatabricksConfig,
)

ds = DatabricksDataSource(
    table="users",
    host="workspace.cloud.databricks.com",
    http_path="/sql/1.0/warehouses/abc123",
    access_token="dapi...",
    catalog="main",
)

# Full config
config = DatabricksConfig(
    host=None,
    http_path=None,                  # SQL warehouse path
    access_token=None,               # Personal access token
    catalog=None,                    # Unity Catalog
    use_cloud_fetch=True,            # Optimize large results
    max_download_threads=10,
    client_id=None,                  # OAuth
    client_secret=None,
    use_oauth=False,
)
```

## 인 메모리 & 파일 DataSources

### Polars

```python
from truthound.datasources.polars_source import (
    PolarsDataSource,
    PolarsDataSourceConfig,
)

ds = PolarsDataSource(
    data=pl.DataFrame({"a": [1, 2, 3]}),
)

config = PolarsDataSourceConfig(
    rechunk=False,           # Rechunk for performance
    streaming=False,         # Streaming mode for large files
)
```

### 파일 기반 소스

```python
from truthound.datasources.polars_source import (
    FileDataSource,
    FileDataSourceConfig,
)

# Auto-detect format
ds = FileDataSource("data.csv")
ds = FileDataSource("data.parquet")
ds = FileDataSource("data.json")

config = FileDataSourceConfig(
    infer_schema_length=10000,    # Rows for schema inference
    ignore_errors=False,
    encoding="utf8",
    separator=",",                # CSV separator
)
```

### 사전 소스

```python
from truthound.datasources.polars_source import DictDataSource

ds = DictDataSource({
    "name": ["Alice", "Bob"],
    "age": [30, 25],
})
```

### 팬더 소스

```python
from truthound.datasources.pandas_source import PandasDataSource

ds = PandasDataSource(pandas_df)
```

### PySpark 소스

```python
from truthound.datasources.spark_source import (
    SparkDataSource,
    SparkDataSourceConfig,
)

ds = SparkDataSource(spark_df)

config = SparkDataSourceConfig(
    max_rows_for_local=100_000,     # Conservative limit
    sampling_fraction=None,          # Auto-calculate
    persist_sampled=True,
    force_sampling=False,
    repartition_for_sampling=None,
)
```

## 팩토리 함수

### 자동 감지

```python
from truthound.datasources import get_datasource

# Polars DataFrame
ds = get_datasource(pl_df)

# Pandas DataFrame
ds = get_datasource(pd_df)

# PySpark DataFrame
ds = get_datasource(spark_df)

# Dictionary
ds = get_datasource({"a": [1, 2, 3]})

# File path
ds = get_datasource("data.parquet")

# SQL connection string
ds = get_datasource(
    "postgresql://user:pass@localhost/db",
    table="users",
)
```

### 편의 함수

```python
from truthound.datasources import (
    from_polars,
    from_pandas,
    from_spark,
    from_file,
    from_dict,
)

ds = from_polars(pl_df)
ds = from_pandas(pd_df)
ds = from_spark(spark_df, force_sampling=True)
ds = from_file("data.csv")
ds = from_dict({"col": [1, 2, 3]})
```

## DataSource의 기능

각 데이터 원본은 다음 기능을 선언합니다.

```python
from truthound.datasources._protocols import DataSourceCapability

# Check capabilities
if DataSourceCapability.SQL_PUSHDOWN in ds.capabilities:
    # Use query pushdown optimization
    pass

if DataSourceCapability.LAZY_EVALUATION in ds.capabilities:
    # Use lazy evaluation
    pass
```

| 기능 | 설명 |
|------------|-------------|
| `LAZY_EVALUATION` | Lazy/Deferred 실행 지원 |
| `SQL_PUSHDOWN` | 작업을 데이터베이스에 푸시할 수 있음 |
| `SAMPLING` | 데이터 샘플링 지원 |
| `STREAMING` | 스트리밍 처리 지원 |
| `SCHEMA_INFERENCE` | 스키마를 자동으로 추론할 수 있음 |
| `ROW_COUNT` | 효율적으로 행을 계산할 수 있습니다. |

## 테이블 대 쿼리 모드

SQL 데이터 원본은 테이블과 쿼리 모드를 모두 지원합니다.

```python
# Table mode (default)
ds = PostgreSQLDataSource(
    table="users",
    host="localhost",
    database="mydb",
)

# Query mode
ds = PostgreSQLDataSource(
    query="SELECT * FROM users WHERE active = 1",
    host="localhost",
    database="mydb",
)

# Check mode
if ds.is_query_mode:
    print(f"Query: {ds.query_sql}")
else:
    print(f"Table: {ds.full_table_name}")
```

## 비용 인식 실행

클라우드 데이터 웨어하우스는 비용 인식 실행을 지원합니다.

```python
# Check cost before execution
result = ds.execute_with_cost_check(
    query="SELECT * FROM large_table",
    max_bytes=10_000_000_000,      # 10GB limit
    max_cost_usd=1.0,              # $1 limit
)
```

## 유형 매핑

백엔드에 걸쳐 통합형 매핑:

| 소스 형식 | ColumnType |
|------------|------------|
| INT, 정수 | INTEGER |
| 플로트, 더블 | FLOAT |
| VARCHAR, 텍스트 | STRING |
| DATE | DATE |
| 타임 스탬프, 날짜 | DATETIME |
| 볼린, 볼린 | BOOLEAN |
| JSONB - 프로젝트 | JSON |
| ARRAY | LIST |
| STRUCT | STRUCT |

## 환경 변수

```bash
# PostgreSQL
export TRUTHOUND_DATABASE_HOST=localhost
export TRUTHOUND_DATABASE_PORT=5432
export TRUTHOUND_DATABASE_POOL_SIZE=10

# Cloud credentials
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/sa.json
export AWS_REGION=us-east-1
export SNOWFLAKE_ACCOUNT=xy12345
```
