# CLI 데이터 원본 가이드

모든 Truthound CLI 명령은 로컬 파일 외에 데이터베이스 및 외부 소스의 데이터 읽기를 지원합니다. 이 가이드는 모든 핵심 명령에서 사용할 수 있는 공유 데이터 원본 옵션을 다룹니다.

## 개요

Truthound CLI 명령은 세 가지 입력 모드의 데이터를 허용합니다.

1. **파일 모드** (기본값): 파일 경로를 위치 인자로 전달
2. **연결 문자열 모드**: 데이터베이스에 연결하려면 `--connection` 및 `--table`(또는 `--query`) 사용
3. **소스 설정 모드**: JSON 또는 YAML 파일에서 연결 세부 정보를 로드하려면 `--source-config`을 사용합니다.

이러한 모드는 상호 배타적입니다. 파일 인자가 연결 옵션과 함께 제공되는 경우, 파일이 우선합니다.

## 데이터 소스 옵션

다음 옵션은 모든 핵심 명령(`check`, `scan`, `mask`, `profile`, `learn`, `compare`, `read`)에서 사용할 수 있습니다.

| 옵션 | 짧은 옵션 | 설명 |
|--------|-------|-------------|
| `--connection` | `--conn` | 데이터베이스 연결 문자열 (아래 형식 참조) |
| `--table` | | 읽을 데이터베이스 테이블 이름 |
| `--query` | | 실행할 SQL 쿼리(`--table`과 다른) |
| `--source-config` | `--sc` | 데이터 원본 설정 파일의 경로(JSON 또는 YAML) |
| `--source-name` | | 데이터 원본에 대한 사용자 지정 레이블(보고서에서 사용) |

## 연결 문자열 형식

### PostgreSQL

```
postgresql://user:password@host:5432/dbname
```

PostgreSQL 백엔드 설치:

```bash
pip install truthound[postgresql]
```

### MySQL

```
mysql://user:password@host:3306/dbname
```

MySQL 백엔드 설치:

```bash
pip install truthound[mysql]
```

### SQLite

```
sqlite:///path/to/database.db
sqlite:///./relative/path.db
```

SQLite는 기본적으로 포함되어 있습니다; 추가 설치가 필요하지 않습니다.

### DuckDB

```
duckdb:///path/to/database.duckdb
duckdb:///:memory:
```

DuckDB 백엔드 설치:

```bash
pip install truthound[duckdb]
```

### 마이크로소프트 SQL 서버

```
mssql://user:password@host:1433/dbname
```

SQL Server 백엔드 설치:

```bash
pip install truthound[mssql]
```

## 원본 설정 파일 형식

반복 가능하거나 복잡한 연결 설정의 경우 `--source-config`이 포함된 원본 구성 파일을 사용하십시오.

### JSON 예제

```json
{
  "type": "postgresql",
  "connection": "postgresql://user:password@host:5432/dbname",
  "table": "users",
  "source_name": "production-users"
}
```

### YAML 예제

```yaml
type: postgresql
connection: postgresql://user:password@host:5432/dbname
table: users
source_name: production-users
```

### SQL 쿼리 사용

```yaml
type: postgresql
connection: postgresql://user:password@host:5432/dbname
query: "SELECT id, name, email FROM users WHERE active = true"
source_name: active-users
```

## 듀얼 소스 구성 (`compare`용)

`compare` 명령은 두 개의 데이터 소스를 허용합니다. `baseline`과 `current`를 모두 정의하는 소스 구성 파일을 제공할 수 있습니다.

```yaml
baseline:
  type: postgresql
  connection: postgresql://user:pass@host/db
  table: users_baseline

current:
  type: postgresql
  connection: postgresql://user:pass@host/db
  table: users_current
```

사용법:

```bash
truthound compare --source-config compare_sources.yaml --method psi
```

또는 명령줄에서 각 소스에 대한 개별 파일이나 연결을 지정할 수 있습니다.

## 백엔드별 설치 힌트

Truthound은 데이터베이스 백엔드에 선택적 종속성 그룹을 사용합니다. 필요한 것만 설치합니다.

| 백엔드 | 설치 명령 |
|---------|----------------|
| PostgreSQL | `pip install truthound[postgresql]` |
| MySQL | `pip install truthound[mysql]` |
| DuckDB | `pip install truthound[duckdb]` |
| SQL 서버 | `pip install truthound[mssql]` |
| BigQuery | `pip install truthound[bigquery]` |
| Snowflake | `pip install truthound[snowflake]` |
| 모든 데이터베이스 | `pip install truthound[databases]` |

SQLite 지원은 기본 설치에 포함되어 있습니다.

## 보안 고려 사항

**CLI 기록에 직접 암호를 넣지 마십시오.** 셸 기록 및 프로세스 목록에 포함된 연결 문자열이 표시됩니다.

권장된 관행:

1. **환경 변수 사용:**

    ```bash
    export DB_CONN="postgresql://user:password@host/db"
    truthound check --connection "$DB_CONN" --table users
    ```

2. **소스 설정 파일 사용** 파일 권한이 제한된 경우:

    ```bash
    chmod 600 db_config.yaml
    truthound check --source-config db_config.yaml
    ```

3. 데이터베이스 클라이언트에서 지원하는 **`.pgpass` 또는 동급 사용**개의 자격 증명 파일.

4. CI/CD 파이프라인에서 **인라인 암호 방지**. 비밀 관리(GitHub Secrets, Vault 등)를 사용하고 환경 변수를 통해 주입합니다.

## 각 명령의 예

### check

```bash
# Validate a PostgreSQL table
truthound check --connection "postgresql://user:pass@host/db" --table orders

# Validate with source config
truthound check --source-config prod_db.yaml --strict
```

### scan

```bash
# Scan a database table for PII
truthound scan --connection "postgresql://user:pass@host/db" --table customers
```

### mask

```bash
# Mask PII in a database table and write to a file
truthound mask --connection "sqlite:///data.db" --table users -o masked_users.csv
```

### profile

```bash
# Profile a database table
truthound profile --connection "postgresql://user:pass@host/db" --table transactions
```

### learn

```bash
# Learn schema from a database table
truthound learn --connection "postgresql://user:pass@host/db" --table products -o schema.yaml
```

### compare

```bash
# Compare two database tables
truthound compare --source-config compare_sources.yaml --method psi --strict
```

### read

```bash
# Preview a database table
truthound read --connection "postgresql://user:pass@host/db" --table users --head 20

# Run a SQL query and export as CSV
truthound read --connection "sqlite:///data.db" --query "SELECT * FROM orders WHERE total > 100" --format csv -o high_orders.csv
```

## 관련 문서

- [데이터 소스 개요](index.md)
- [데이터베이스 연결](databases.md)
- [CLI 핵심 명령](../../cli/core/index.md)
