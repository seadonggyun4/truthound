# 관계형 데이터베이스 DataSource

Truthound의 SQLite, DuckDB, PostgreSQL, MySQL, Oracle, SQL Server 연결과
검증 계약을 설명합니다.

## 개요

SQL 데이터베이스 소스는 연결 풀링, 쿼리 푸시다운 최적화, 유효성 검사를 위한 테이블 및 쿼리 모드를 모두 제공합니다.

| 데이터베이스 | 드라이버 | 설치 | 내장 |
|----------|--------|--------------|----------|
| SQLite | `sqlite3` | 내장 | 예 |
| DuckDB | `duckdb` | `pip install truthound[duckdb]` | 아니요 |
| PostgreSQL | `psycopg2` | `pip install truthound[postgresql]` | 아니요 |
| MySQL | `pymysql` | `pip install truthound[mysql]` | 아니요 |
| 오라클 | `oracledb` | `pip install truthound[oracle]` | 아니요 |
| SQL 서버 | `pymssql` (`pyodbc`)도 허용됩니다. | `pip install truthound[sqlserver]` | 아니요 |

## 일반적인 특징

모든 SQL 데이터 소스는 다음 기능을 공유합니다.

- **연결 풀링**: 스레드 안전 연결 풀
- **테이블 모드**: 기존 테이블 검증
- **쿼리 모드**: 사용자 지정 SQL 쿼리 결과 검증
- **SQL 푸시다운**: 데이터베이스에서 직접 작업 실행
- **스키마 추론**: 자동 컬럼 타입 검출
- **스키마 전략**: 공유 스키마 쿼리 또는 제공자 네이티브 메타데이터 검색
- **행 정규화**: 튜플, 매핑 및 드라이버 행 개체가 하나의 결과 계약을 공유
- **한도가 있는 대체 실행**: Polars 폴백 읽기가 일괄 처리되고 무음 트렁션 전에 실패함

### 퍼블릭 API 및 바운디드된 구현

`source` 매개 변수를 통해 SQL 데이터 소스를 전달합니다. 위치 `data` 인수로 DataSource을 전달하는 것은 공개 계약의 일부가 아닙니다.

```python
import truthound as th

validation = th.check(source=source)
profile = th.profile(source=source)
```

정확한 SQL 가능 검사는 가능한 경우 쿼리 푸시다운을 사용합니다. Polars 폴백이 필요한 작업은 `materialization_row_limit`로 제한되고 `fetch_size` 배치에서 가져옵니다. 기본 폴백 한도는 100,000행입니다. Truthound은 소스가 한도를 초과할 때 `DataSourceSizeError`를 발생시킵니다.

```python
from truthound.datasources.sql.base import SQLDataSourceConfig

config = SQLDataSourceConfig(
    fetch_size=10_000,
    materialization_row_limit=100_000,
)

# Use an explicit bounded source for profile or non-pushdown work.
sampled_source = source.sample(10_000)
profile = th.profile(source=sampled_source)
```

`max_rows`은 전체 DataSource 안전 제한으로 남아 있습니다. `materialization_row_limit`는 더 엄격한 인메모리 폴백 제한입니다.

### 공급자 건설 계약

이 계약은 provider 생성 가능성을 증명할 뿐 외부 계정을 인증하지 않습니다.
운영 지원에는 실제 credential 기반 read, validation/profile 결과, 재진입과 cleanup
증거가 별도로 필요합니다.

### 기능

```python
from truthound.datasources import DataSourceCapability

# All SQL sources have these capabilities
source.capabilities
# {
#     DataSourceCapability.SQL_PUSHDOWN,
#     DataSourceCapability.SAMPLING,
#     DataSourceCapability.SCHEMA_INFERENCE,
#     DataSourceCapability.ROW_COUNT,
# }
```

## SQLite

SQLite는 파이썬의 표준 라이브러리에 포함된 파일 기반 데이터베이스입니다.

### 기본 사용법

```python
from truthound.datasources.sql import SQLiteDataSource

# From database file
source = SQLiteDataSource(table="users", database="data.db")

# In-memory database
source = SQLiteDataSource(table="users", database=":memory:")
```

### 쿼리 모드

테이블 대신 사용자 지정 SQL 쿼리 결과 유효성 검사:

```python
# Table mode (validate existing table)
source = SQLiteDataSource(table="users", database="data.db")

# Query mode (validate query results)
source = SQLiteDataSource(
    database="data.db",
    query="SELECT id, name, email FROM users WHERE active = 1",
)

# Access query properties
print(source.is_query_mode)    # True
print(source.query_sql)        # "SELECT id, name FROM users WHERE active = 1"
print(source.table_name)       # None
```

### DataFrame에서

팬더 또는 Polars DataFrame에서 SQLite 소스를 만듭니다.

```python
import pandas as pd
from truthound.datasources.sql import SQLiteDataSource

df = pd.DataFrame({
    "id": [1, 2, 3],
    "name": ["Alice", "Bob", "Charlie"],
})

# Creates a temporary database file
source = SQLiteDataSource.from_dataframe(df, "test_table")

# Or specify database path
source = SQLiteDataSource.from_dataframe(df, "users", database="test.db")
```

### 설정

```python
from truthound.datasources.sql import SQLiteDataSource, SQLiteDataSourceConfig
import sqlite3

config = SQLiteDataSourceConfig(
    database="data.db",
    timeout=5.0,                                                # Connection timeout
    detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
    isolation_level=None,                                        # Autocommit mode
)

source = SQLiteDataSource(table="users", config=config)
```

### SQLite-특정 메서드

```python
source = SQLiteDataSource(table="users", database="data.db")

# Get table info (PRAGMA table_info)
info = source.get_table_info()
# [{'cid': 0, 'name': 'id', 'type': 'INTEGER', 'notnull': 1, ...}, ...]

# Get index info (PRAGMA index_list)
indexes = source.get_index_info()

# Get foreign keys (PRAGMA foreign_key_list)
fks = source.get_foreign_keys()

# Optimize database
source.vacuum()     # Reclaim storage
source.analyze()    # Update statistics
```

## PostgreSQL

PostgreSQL은 강력한 오픈 소스 관계형 데이터베이스입니다.

### 설치

```bash
pip install psycopg2-binary
# or for production
pip install psycopg2
```

### 기본 사용법

```python
from truthound.datasources.sql import PostgreSQLDataSource

source = PostgreSQLDataSource(
    table="users",
    host="localhost",
    port=5432,
    database="mydb",
    user="postgres",
    password="secret",
    schema_name="public",  # Default schema
)
```

### 연결 문자열

```python
source = PostgreSQLDataSource.from_connection_string(
    connection_string="postgresql://user:pass@localhost:5432/mydb",
    table="users",
    schema_name="public",
)
```

### 쿼리 모드

```python
# Validate results of a complex query
source = PostgreSQLDataSource(
    host="localhost",
    database="mydb",
    user="postgres",
    password="secret",
    query="""
        SELECT u.id, u.name, o.total
        FROM users u
        JOIN orders o ON u.id = o.user_id
        WHERE o.created_at > '2024-01-01'
    """,
)
```

### 설정

```python
from truthound.datasources.sql import PostgreSQLDataSource, PostgreSQLDataSourceConfig

config = PostgreSQLDataSourceConfig(
    host="localhost",
    port=5432,
    database="mydb",
    user="postgres",
    password="secret",
    schema_name="public",
    sslmode="prefer",            # SSL mode: disable, require, verify-ca, verify-full
    application_name="truthound",

    # Connection pool settings
    pool_size=5,                  # Connections in pool
    pool_timeout=30.0,            # Timeout for acquiring connection
    query_timeout=300.0,          # Query execution timeout
    fetch_size=10000,             # Rows to fetch at a time
)

source = PostgreSQLDataSource(table="users", config=config)
```

### PostgreSQL 특정 방법

```python
source = PostgreSQLDataSource(
    table="users",
    host="localhost",
    database="mydb",
    user="postgres",
    password="secret",
)

# Get table size information
size = source.get_table_size()
# {'total_size': '1024 MB', 'table_size': '512 MB', 'indexes_size': '512 MB'}

# Get table statistics from pg_stat_user_tables
stats = source.get_table_statistics()
# {'live_rows': 1000000, 'dead_rows': 500, 'last_vacuum': ..., ...}

# Get index information
indexes = source.get_index_info()
# [{'index_name': 'users_pkey', 'column_name': 'id', 'is_unique': True, ...}, ...]

# Get constraints
constraints = source.get_constraints()
# [{'constraint_name': 'users_pkey', 'constraint_type': 'p', ...}, ...]

# Maintenance operations
source.analyze()              # Update statistics
source.vacuum()               # Reclaim storage
source.vacuum(full=True)      # Full vacuum (locks table)
```

## MySQL

MySQL은 인기있는 오픈 소스 관계형 데이터베이스입니다.

### 설치

```bash
pip install pymysql
```

### 기본 사용법

```python
from truthound.datasources.sql import MySQLDataSource

source = MySQLDataSource(
    table="users",
    host="localhost",
    port=3306,
    database="mydb",
    user="root",
    password="secret",
)
```

### 연결 문자열

```python
source = MySQLDataSource.from_connection_string(
    connection_string="mysql://root:pass@localhost:3306/mydb",
    table="users",
)
```

### 설정

```python
from truthound.datasources.sql import MySQLDataSource, MySQLDataSourceConfig

config = MySQLDataSourceConfig(
    host="localhost",
    port=3306,
    database="mydb",
    user="root",
    password="secret",
    charset="utf8mb4",           # Character set
    autocommit=True,             # Auto-commit mode
    ssl={                        # SSL configuration
        "ca": "/path/to/ca.pem",
        "cert": "/path/to/client-cert.pem",
        "key": "/path/to/client-key.pem",
    },

    # Connection pool settings
    pool_size=5,
    pool_timeout=30.0,
    query_timeout=300.0,
    fetch_size=10000,
)

source = MySQLDataSource(table="users", config=config)
```

### MySQL 특정 방법

```python
source = MySQLDataSource(
    table="users",
    host="localhost",
    database="mydb",
    user="root",
    password="secret",
)

# Get table status (SHOW TABLE STATUS)
status = source.get_table_status()
# {'Rows': 1000000, 'Avg_row_length': 128, 'Data_length': ..., ...}

# Get table size
size = source.get_table_size()
# {'data_size_mb': 128.5, 'index_size_mb': 32.1, 'total_size_mb': 160.6, 'approx_rows': 1000000}

# Get index information (SHOW INDEX)
indexes = source.get_index_info()

# Get CREATE TABLE statement
create_sql = source.get_create_table()
print(create_sql)
# CREATE TABLE `users` (
#   `id` int NOT NULL AUTO_INCREMENT,
#   ...
# )

# Maintenance operations
source.analyze()    # Update statistics
source.optimize()   # Defragment table
```

## 연결 풀링

모든 SQL 소스는 스레드 안전 연결 풀을 사용합니다.

```python
from truthound.datasources.sql import SQLConnectionPool

# Pool is managed automatically, but you can access it
source = PostgreSQLDataSource(table="users", ...)

# Pool properties
print(source._pool.size)       # Pool size
print(source._pool.available)  # Available connections

# Context manager for connections
with source._get_connection() as conn:
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM users")
    count = cursor.fetchone()[0]
    cursor.close()
```

### 설정

```python
from truthound.datasources.sql import SQLDataSourceConfig

config = SQLDataSourceConfig(
    pool_size=5,           # Maximum connections in pool
    pool_timeout=30.0,     # Timeout waiting for connection
    query_timeout=300.0,   # Query execution timeout
    fetch_size=10000,      # Batch size for fetching
    use_server_side_cursor=False,  # Server-side cursors for large results
    schema_name=None,      # Database schema
)
```

## 쿼리 실행

사용자 정의 SQL 쿼리 실행:

```python
source = PostgreSQLDataSource(table="users", ...)

# Execute query returning rows
results = source.execute_query("SELECT * FROM users WHERE age > %s", (30,))
# [{'id': 1, 'name': 'Alice', 'age': 35}, ...]

# Execute query returning single value
count = source.execute_scalar("SELECT COUNT(*) FROM users WHERE active = %s", (True,))
# 1000

# Built-in query builders
count_query = source.build_count_query("age > 30")
# "SELECT COUNT(*) FROM public.users WHERE age > 30"

distinct_query = source.build_distinct_count_query("email")
# "SELECT COUNT(DISTINCT email) FROM public.users"

null_query = source.build_null_count_query("phone")
# "SELECT COUNT(*) FROM public.users WHERE phone IS NULL"

stats_query = source.build_stats_query("age")
# "SELECT COUNT(age) as count, AVG(age) as mean, ..."
```

## 검증 예제

validation API와 함께 SQL 소스 사용:

```python
import truthound as th
from truthound.datasources.sql import PostgreSQLDataSource

# Create source
source = PostgreSQLDataSource(
    table="users",
    host="localhost",
    database="mydb",
    user="postgres",
    password="secret",
)

# Run validation - SQL pushdown executes queries on the database
report = th.check(
    source=source,
    validators=["null", "unique", "duplicate"],
    columns=["id", "email", "phone"],
)

# With rules
report = th.check(
    source=source,
    rules={
        "id": ["not_null", "unique"],
        "email": ["not_null", {"type": "regex", "pattern": r".*@.*"}],
        "status": [{"type": "allowed_values", "values": ["active", "inactive"]}],
    },
)

print(f"Found {len(report.issues)} issues")
```

## 샘플링

SQL 소스는 서버 측 샘플링을 지원합니다.

```python
source = PostgreSQLDataSource(table="users", ...)

# Create sampled source (uses LIMIT)
sampled = source.sample(n=10000)

# Sampled source wraps queries with LIMIT
print(sampled.full_table_name)
# "(SELECT * FROM public.users LIMIT 10000) AS sampled"
```

## 변환에 Polars

모든 데이터를 Polars LazyFrame로 가져옵니다:

```python
source = PostgreSQLDataSource(table="users", ...)

# Convert to LazyFrame (fetches all data)
lf = source.to_polars_lazyframe()

# Apply Polars operations
result = (
    lf
    .filter(pl.col("age") > 25)
    .group_by("department")
    .agg(pl.col("salary").mean())
    .collect()
)
```

> **경고**: `to_polars_lazyframe()`은 전체 데이터를 메모리로 읽습니다. 큰 테이블에는 표본 추출을 사용하세요.

## 팩토리 함수

SQL 소스를 만들기 위한 편의 기능:

```python
from truthound.datasources import get_sql_datasource

# SQLite
source = get_sql_datasource("data.db", table="users")

# PostgreSQL
source = get_sql_datasource(
    "postgresql://user:pass@localhost/mydb",
    table="users",
)

# MySQL
source = get_sql_datasource(
    "mysql://root:pass@localhost/mydb",
    table="users",
)
```

## 오류 처리

```python
from truthound.datasources.sql import PostgreSQLDataSource
from truthound.datasources.base import (
    DataSourceError,
    DataSourceConnectionError,
)

try:
    source = PostgreSQLDataSource(
        table="users",
        host="nonexistent.host",
        database="mydb",
        user="postgres",
        password="wrong",
    )
    source.validate_connection()
except DataSourceConnectionError as e:
    print(f"Connection failed: {e}")

try:
    source = PostgreSQLDataSource(
        table="nonexistent_table",
        host="localhost",
        database="mydb",
        user="postgres",
        password="secret",
    )
    schema = source.schema  # Triggers schema fetch
except DataSourceError as e:
    print(f"Error: {e}")
```

## 사용 가능 여부 확인

데이터베이스 드라이버가 설치되어 있는지 확인하십시오.

```python
from truthound.datasources.sql import get_available_sources, check_source_available

# Get all SQL sources and their availability
sources = get_available_sources()
for name, cls in sources.items():
    status = "available" if cls is not None else "not installed"
    print(f"{name}: {status}")
# sqlite: available
# postgresql: available
# mysql: not installed
# ...

# Check specific source
if check_source_available("postgresql"):
    from truthound.datasources.sql import PostgreSQLDataSource
    # Use PostgreSQL...
else:
    print("Install psycopg2-binary: pip install psycopg2-binary")
```

## 권장 사항

1. **연결 풀링 사용** - 작업 부하에 적합한 풀 크기 구성
2. **복잡한 조인에 쿼리 모드 사용** - 쿼리 결과 직접 검증
3. **큰 테이블 샘플** - 유효성 검사 전에 `sample()` 사용
4. **쿼리 시간 제한 설정** - 장기간 실행되는 쿼리 차단 방지
5. **프로덕션에서 SSL 사용** - `sslmode`에 대해 PostgreSQL, `ssl`에 대해 MySQL를 구성합니다.
6. **드라이버 가용성 확인** - 우아한 폴백에 `check_source_available()` 사용
