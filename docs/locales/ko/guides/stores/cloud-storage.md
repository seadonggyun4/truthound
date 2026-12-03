# 클라우드 스토리지 백엔드

분산 시스템용 엔터프라이즈 스토리지 백엔드: AWS S3, Google Cloud Storage, Azure Blob 및 SQL 데이터베이스.

## 설치

```bash
# AWS S3
pip install truthound[s3]

# Google Cloud Storage
pip install truthound[gcs]

# Azure Blob Storage
pip install truthound[azure]

# SQL Database (SQLAlchemy)
pip install truthound[db]

# All cloud backends
pip install truthound[all-stores]
```

## S3 스토어 <span id="s3-store"></span>

AWS S3 백엔드(`boto3`)

### 기본 사용법

```python
from truthound.stores.backends.s3 import S3Store

store = S3Store(
    bucket="my-validation-bucket",
    prefix="validations/",
    region="us-east-1",
)

# Save and retrieve
run_id = store.save(result)
result = store.get(run_id)
```

### 팩토리 사용

```python
from truthound.stores import get_store

store = get_store(
    "s3",
    bucket="my-bucket",
    prefix="validations/",
    region="us-east-1",
)
```

### 설정

```python
from truthound.stores.backends.s3 import S3Config

config = S3Config(
    bucket="my-bucket",                    # S3 bucket name
    prefix="truthound/",                   # Key prefix
    namespace="default",                   # Namespace for organization
    region="us-east-1",                    # AWS region
    endpoint_url=None,                     # Custom endpoint (MinIO, LocalStack)
    use_compression=True,                  # Gzip compression
    storage_class="STANDARD",              # S3 storage class
    server_side_encryption="AES256",       # SSE setting
    kms_key_id=None,                       # KMS key for aws:kms
    tags={"env": "prod"},                  # Object tags
)
```

#### 설정 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `bucket` | `str` | `""` | S3 버킷 이름 (필수) |
| `prefix` | `str` | `truthound/` | 천체의 키 접두사 |
| `region` | `str \| None` | `None` | AWS 지역 이름 |
| `endpoint_url` | `str \| None` | `None` | 사용자 지정 엔드포인트 URL |
| `use_compression` | `bool` | `True` | gzip으로 압축하기 |
| `storage_class` | `str` | `STANDARD` | S3 스토리지 클래스 |
| `server_side_encryption` | `str \| None` | `None` | SSE 유형 (AES256, aws: kms) |
| `kms_key_id` | `str \| None` | `None` | KMS 키 ID |
| `tags` | `dict[str, str]` | `{}` | 천체 태그 |

### 조건부 게시와 복구

`S3Store(config=S3Config(...))`는 중첩 metadata·object tag까지 입력 설정을
복사합니다. 개별 생성자 설정도 JSON·safe YAML(`serialization_format`)과
`compression="zstd"` 같은 네이티브 압축 이름을 지원합니다. `True`는 gzip,
`False`는 무압축이며 pickle·알 수 없는 설정은 provider 작업 전에 거부합니다.
기본 metadata보다 각 결과의 metadata가 우선하고 object tag의 이름·값은 모두
URL 인코딩합니다.

초기화는 index와 실제 결과 목록·ID·metadata를 대조합니다. 새 index에는
SHA-256과 불투명 ETag receipt도 저장합니다. hash가 없는 구형 index는 결과와
일치할 때 읽을 수 있습니다. 읽기는 네이티브 response body를 닫습니다.
`max_object_bytes`(기본 128 MiB)는 인코딩된 object·index를 제한하고 복원 결과
크기도 검사합니다. 복원 크기 검사 전에 codec이 메모리를 할당할 수 있습니다.
query 오류는 숨기지 않고 `limit=0`은 빈 결과입니다. `run_time`·`data_asset`·
`status` 정렬을 적용합니다. provider의 not-found만 부재로 처리하며 접근 거부·
연결 실패는 오류입니다.

결과·index는 확인된 ETag로 조건부 게시합니다. 새 key는 `IfNoneMatch="*"`,
교체는 이전 `IfMatch` receipt를 사용합니다. 삭제는 결과 ETag와 HTTP 204를
확인합니다. 이미 오래된 소유자는 바뀐 index를 확인하면 다음 결과 쓰기 전에
차단됩니다. 실패·불명확한 쓰기는 후속 변경을 막습니다. 결과·index는 별도 object
작업이므로 동시 경쟁은 불명확한 object를 남길 수 있으며, 여러 object의 원자적
transaction이나 독점 원격 lease를 보장하지 않습니다. namespace당 활성 writer를
하나로 유지하고 불명확한 상태는 재사용 전에 조정하십시오.

`rebuild_index()`는 명시적인 복구이며 손상·불일치 index로 초기화가 실패한
경우에도 실행합니다. 현재 형식의 모든 결과를 검증한 뒤 index를 조건부 교체합니다.
잘못된 결과를 건너뛰지 않습니다. 재구축은 index에 없던 유효 결과를 포함한 현재
목록을 채택하고 없어진 결과의 항목을 제거하므로 namespace를 확인한 뒤
선택하십시오. close는 소유 네이티브 client를 닫으며 실패한 handle은 명시적
재시도를 위해 보존합니다. 승인된 MCP S3 팩토리도 같은 네이티브 경로와
`rebuild_index`를 사용하고 provider key·tag·비공개 metadata는 클라이언트
결과에서 숨깁니다. S3 호환 서비스는 [조건부 쓰기](https://docs.aws.amazon.com/AmazonS3/latest/API/API_PutObject.html)·
[삭제](https://docs.aws.amazon.com/en_en/AmazonS3/latest/API/API_DeleteObject.html)
계약을 지원해야 합니다. 현재 개발 검증은 실제 botocore 요청 모델과 재시작 후
복원되는 합성 object를 사용했으며 실서비스는 별도 미검증입니다.

### S3 호환 서비스

```python
# MinIO
store = S3Store(
    bucket="my-bucket",
    endpoint_url="http://localhost:9000",
    region="us-east-1",
)

# LocalStack
store = S3Store(
    bucket="my-bucket",
    endpoint_url="http://localhost:4566",
    region="us-east-1",
)
```

### 서버 측 암호화

```python
# SSE-S3
store = S3Store(
    bucket="my-bucket",
    server_side_encryption="AES256",
)

# SSE-KMS
store = S3Store(
    bucket="my-bucket",
    server_side_encryption="aws:kms",
    kms_key_id="arn:aws:kms:us-east-1:123456789012:key/abc123",
)
```

## GCS 스토어 <span id="gcs-store"></span>

Google Cloud Storage 백엔드 사용: `google-cloud-storage`

### 기본 사용법

```python
from truthound.stores.backends.gcs import GCSStore

store = GCSStore(
    bucket="my-validation-bucket",
    prefix="validations/",
    project="my-gcp-project",
)

run_id = store.save(result)
result = store.get(run_id)
```

### 설정

```python
from truthound.stores.backends.gcs import GCSConfig

config = GCSConfig(
    bucket="my-bucket",                    # GCS bucket name
    prefix="truthound/",                   # Object prefix
    namespace="default",                   # Namespace
    project="my-project",                  # GCP project ID
    credentials_path=None,                 # Service account JSON path
    use_compression=True,                  # Gzip compression
)
```

#### 설정 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `bucket` | `str` | `""` | GCS 버킷 이름 (필수) |
| `prefix` | `str` | `truthound/` | 객체 이름 접두사 |
| `project` | `str \| None` | `None` | GCP 프로젝트 ID |
| `credentials_path` | `str \| None` | `None` | 서비스 계정 JSON 경로 |
| `use_compression` | `bool` | `True` | gzip으로 압축하기 |

### Generation receipt와 복구

`GCSStore(config=GCSConfig(...))`는 중첩 결과 metadata까지 입력 설정을
복사합니다. 개별 설정은 `serialization_format="json"`·`"yaml"`과
`compression="zstd"` 같은 네이티브 codec 이름을 받습니다. `True`는 gzip,
`False`는 무압축이며 알 수 없는 설정·pickle은 거부합니다. 각 결과의 metadata가
설정 기본값보다 우선하고 SDK 연결은 작업 시점까지 지연합니다.

GCS는 S3와 같은 Core 결과/index·query·체크섬·명시적 재구축 로직을 사용합니다.
새 게시에는 `if_generation_match=0`, 교체·index 갱신·삭제에는 이전의 정확한
generation을 사용합니다. media 읽기 전에 metadata를 새로 읽고
`raw_download=True`와 고정 generation으로 원본 bytes를 유지하여 Google HTTP
decoder와 Core가 gzip을 중복 복원하지 않게 합니다. generation receipt가 없으면
index에 확정하지 않고 후속 변경을 차단합니다. 읽기 실패·손상 index는 오류이며
접근 거부를 부재로 처리하지 않습니다. `rebuild_index()`는 index에 없던 결과를
포함한 현재 유효한 목록을 명시적으로 검증·채택한 뒤 index를 조건부 교체합니다.
`blob_name`을 쓰던 구형 index는 hash·generation이 없어도 ID·metadata가 일치하면
읽을 수 있으며 손상 결과를 건너뛰지 않습니다.

`max_object_bytes` 기본값은 128 MiB이며 인코딩된 object·index와 복원 결과를
검사하지만 codec heap을 격리하지는 않습니다. query 정렬·`limit=0`은 공통
object 저장소 계약을 따릅니다. close는 실제 네이티브 client를 종료하며 실패한
handle은 명시적 재시도를 위해 보존합니다. namespace당 writer를 하나로 유지해야
합니다. 결과·index는 별도 작업으로 불명확한 상태를 남길 수 있으며 다중 object
transaction·독점 원격 lease가 아닙니다. 재사용 전에 조정하십시오. 승인된 MCP
팩토리도 같은 네이티브 수명주기·재구축을 제공하고 provider key·project/자격증명
정보·비공개 metadata는 클라이언트 결과에서 숨깁니다. 개발 검증은 소유한 영속
HTTP transport에 실제 Google SDK의 JSON/media 직렬화·gzip decoder를 연결하고
설치형 worker 재시작까지 확인했으며 실서비스 검증과는 별개입니다.
[Generation 전제조건](https://docs.cloud.google.com/python/docs/reference/storage/latest/generation_metageneration)·
[Blob API](https://docs.cloud.google.com/python/docs/reference/storage/latest/google.cloud.storage.blob.Blob)를 참고하십시오.

### 인증

```python
# Default credentials (GOOGLE_APPLICATION_CREDENTIALS env var)
store = GCSStore(bucket="my-bucket")

# Explicit service account
store = GCSStore(
    bucket="my-bucket",
    credentials_path="/path/to/service-account.json",
)

# With project ID
store = GCSStore(
    bucket="my-bucket",
    project="my-gcp-project",
)
```

## Azure Blob 스토어에서 <span id="azure-blob-store"></span>

Azure Blob Storage 백엔드 사용 시 `azure-storage-blob` 사용

### 기본 사용법

```python
from truthound.stores.backends.azure_blob import AzureBlobStore

store = AzureBlobStore(
    container="my-container",
    connection_string="DefaultEndpointsProtocol=https;...",
)

run_id = store.save(result)
result = store.get(run_id)
```

### 설정

```python
from truthound.stores.backends.azure_blob import AzureBlobConfig

config = AzureBlobConfig(
    container="my-container",              # Container name
    prefix="truthound/",                   # Blob name prefix
    namespace="default",                   # Namespace
    connection_string=None,                # Connection string
    account_url=None,                      # Account URL
    account_name=None,                     # Account name
    account_key=None,                      # Account key
    sas_token=None,                        # SAS token
    use_compression=True,                  # Gzip compression
    content_type="application/json",       # Content type
    access_tier="Hot",                     # Access tier
    metadata={"env": "prod"},              # Blob metadata
)
```

#### 설정 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `container` | `str` | `""` | 컨테이너 이름 (필수) |
| `prefix` | `str` | `truthound/` | Blob 이름 접두사 |
| `connection_string` | `str \| None` | `None` | 연결 문자열 |
| `account_url` | `str \| None` | `None` | 계정 URL |
| `account_name` | `str \| None` | `None` | 계정 이름 |
| `account_key` | `str \| None` | `None` | 계정 키 |
| `sas_token` | `str \| None` | `None` | SAS 토큰 |
| `use_compression` | `bool` | `True` | gzip으로 압축하기 |
| `access_tier` | `str \| None` | `None` | 핫, 쿨, 콜드, 아카이브 |
| `metadata` | `dict[str, str]` | `{}` | Blob 메타데이터 |

### 인증 방법

```python
# Connection string (recommended for development)
store = AzureBlobStore(
    container="my-container",
    connection_string="DefaultEndpointsProtocol=https;...",
)

# Account URL with SAS token
store = AzureBlobStore(
    container="my-container",
    account_url="https://myaccount.blob.core.windows.net",
    sas_token="sv=2021-06-08&ss=b&srt=sco&sp=rwdlacx&...",
)

# Account name and key
store = AzureBlobStore(
    container="my-container",
    account_name="myaccount",
    account_key="...",
)

# Managed identity (DefaultAzureCredential)
store = AzureBlobStore(
    container="my-container",
    account_url="https://myaccount.blob.core.windows.net",
)
```

### 액세스 계층

```python
store = AzureBlobStore(
    container="my-container",
    connection_string="...",
    access_tier="Cool",  # Hot, Cool, Cold, Archive
)

# Change tier for existing result
store.set_access_tier("run-123", "Archive")
```

### ETag 확인 정보, 복구와 클라이언트 소유권 <span id="etag-응답-복구와-클라이언트-소유권"></span>

Blob Storage와 `azure-identity` 모두에 대해 `truthound[azure]`을 설치합니다. 연결 문자열, 계정 URL 또는 계정 이름 중 하나를 선택합니다. 키나 SAS가 없는 URL/이름은 소유된 `DefaultAzureCredential`를 사용합니다. 자격 증명 검색 실패는 익명 액세스로 되돌아가지 않습니다. 공용 컨테이너에 대해 명시적으로 `anonymous=True`을 설정합니다. 충돌하는 인증 설정은 거부됩니다.

`AzureBlobStore(config=AzureBlobConfig(...))`은 중첩 설정을 보관합니다. `metadata`에는 ASCII Azure Blob 헤더가, `record_metadata`에는 검증 레코드를 저장할 때 사용할 기본값이 들어갑니다. JSON과 안전한 YAML은 gzip, zstd 등 설정된 코덱을 지원합니다. 읽을 때는 SDK의 gzip 자동 해제를 끄므로 Core가 저장된 바이트의 압축을 정확히 한 번 해제합니다. `max_object_bytes`은 저장·복원한 레코드와 인덱스의 바이트 크기를 제한하며 프로세스 전체 메모리를 제한하지는 않습니다.

Azure는 Core의 S3·GCS 구현과 레코드 목록 관리, 레코드 검증, SHA-256, 조회, 인덱스 재구성 로직을 공유합니다. 새 Blob에는 `If-None-Match: *`을 사용하고 수정·조회·삭제에는 확인된 ETag를 사용합니다. 쓰기 확인 기록 누락, 동시 교체, 인덱스에 등록된 레코드의 읽기 실패 또는 인덱스 손상이 발견되면 이후 쓰기를 차단합니다. 결과와 인덱스는 각각 조건부로 게시합니다. 여러 Blob을 묶는 트랜잭션이나 원격 임대는 제공하지 않으므로 네임스페이스마다 하나의 작성자를 권장합니다. 게시 중단의 원인을 조사한 뒤 새 소유자에서 `rebuild_index()`을 명시적으로 실행하세요. 모든 후보를 검증한 후 새 인덱스를 게시합니다. 레코드 목록과 메타데이터가 일치하면 기존 `blob_name` 인덱스도 읽을 수 있습니다. 손상된 저장소를 빈 저장소로 처리하지 않습니다.

`access_tier`은 `Hot`, `Cool`, `Cold` 및 `Archive`를 수락하고 기본 업로드와 함께 제공됩니다. 계층 거부는 저장에 실패합니다. `set_access_tier(run_id, tier)`는 조건부 기본 승인을 필요로 합니다. `get_access_tier(run_id)`이 `tier` 및 `archive_status`을 반환했습니다. 확인은 아카이브 재수화 완료를 의미하지 않습니다. [Azure BlobClient API를 사용하여](https://learn.microsoft.com/en-us/python/api/azure-storage-blob/azure.storage.blob.blobclient?view=azure-python)를 참조하십시오.

`close()`에 전화하여 소유 SDK 클라이언트와 기본 자격 증명을 모두 해제하십시오. 정리 실패는 실패한 핸들을 유지하고 명시 적으로 성공적인 가까운 재시도가 이루어질 때까지 새로운 작업을 차단합니다. 오프라인 테스트는 합성 서비스 응답으로 실제 SDK 파이프 라인을 실행합니다. 그들은 실계좌 인증 또는 재수화 타이밍을 설정하지 않습니다.

## 데이터베이스 저장소 <span id="database-store"></span>

SQLAlchemy를 사용하는 SQL 데이터베이스 백엔드. PostgreSQL, MySQL, SQLite 및 기타 SQLAlchemy 호환 데이터베이스를 지원합니다.

### 기본 사용법

```python
from truthound.stores.backends.database import DatabaseStore

# SQLite
store = DatabaseStore(
    connection_url="sqlite:///validations.db",
)

# PostgreSQL
store = DatabaseStore(
    connection_url="postgresql://user:pass@localhost/validations",
)

run_id = store.save(result)
result = store.get(run_id)
```

### 설정

```python
from truthound.stores.backends.database import DatabaseConfig, PoolingConfig

config = DatabaseConfig(
    connection_url="postgresql://user:pass@localhost/db",
    namespace="default",                   # Namespace
    table_prefix="",                       # Table name prefix
    pool_size=5,                           # Connection pool size
    max_overflow=10,                       # Max overflow connections
    echo=False,                            # Echo SQL statements
    create_tables=True,                    # Auto-create tables
    use_pool_manager=True,                 # Use enterprise pool manager
    pooling=PoolingConfig(                 # Advanced pooling
        pool_size=5,
        max_overflow=10,
        pool_timeout=30.0,
        pool_recycle=3600,
        pool_pre_ping=True,
        enable_circuit_breaker=True,
        enable_health_checks=True,
        enable_retry=True,
        max_retries=3,
        retry_base_delay=0.1,
    ),
)
```

#### 설정 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `connection_url` | `str` | `sqlite:///.truthound/store.db` | SQLAlchemy 연결 URL을 사용하여 |
| `table_prefix` | `str` | `""` | 표 이름 접두사 |
| `pool_size` | `int` | `5` | 연결 풀 크기 |
| `max_overflow` | `int` | `10` | 최대 오버플로 연결 |
| `echo` | `bool` | `False` | 에코 SQL 문 |
| `create_tables` | `bool` | `True` | 표 자동 생성 |
| `use_pool_manager` | `bool` | `True` | 엔터프라이즈 풀 관리자 사용 |

### 연결 URL

```python
# SQLite
DatabaseStore(connection_url="sqlite:///data.db")
DatabaseStore(connection_url="sqlite:///:memory:")

# PostgreSQL
DatabaseStore(connection_url="postgresql://user:pass@host:5432/db")
DatabaseStore(connection_url="postgresql+psycopg2://user:pass@host/db")

# MySQL
DatabaseStore(connection_url="mysql+pymysql://user:pass@host:3306/db")

# SQL Server
DatabaseStore(connection_url="mssql+pyodbc://user:pass@host/db?driver=ODBC+Driver+17")
```

### 엔터프라이즈 풀링

데이터베이스 저장소에는 엔터프라이즈급 연결 풀링이 포함됩니다.

```python
from truthound.stores.backends.database import DatabaseStore, PoolingConfig

store = DatabaseStore(
    connection_url="postgresql://user:pass@localhost/db",
    pooling=PoolingConfig(
        pool_size=10,
        max_overflow=20,
        pool_timeout=30.0,
        pool_recycle=3600,
        pool_pre_ping=True,
        enable_circuit_breaker=True,
        enable_health_checks=True,
        enable_retry=True,
        max_retries=3,
    ),
)

# Check health
if store.is_healthy:
    print("Database connection is healthy")

# Get pool metrics
metrics = store.pool_metrics
if metrics:
    print(f"Active connections: {metrics.active_connections}")

# Get comprehensive status
status = store.get_pool_status()

# Manual connection recycling
recycled = store.recycle_connections()
```

### Exponential Backoff를 사용하여 다시 시도

```python
from sqlalchemy import text

def insert_and_query(session):
    session.execute(text("INSERT INTO my_table ..."))
    return session.execute(text("SELECT * FROM my_table")).fetchall()

# Automatic retry on transient errors
result = store.execute_with_retry(insert_and_query)
```

## 일반적인 특징

### 압축

모든 클라우드 저장소는 gzip 압축을 지원합니다 (기본적으로 활성화 됨).

```python
# Enabled (default for cloud stores)
store = S3Store(bucket="my-bucket", compression=True)

# Disabled
store = S3Store(bucket="my-bucket", compression=False)
```

### 네임스페이스 조직

```python
# Development namespace
dev_store = S3Store(bucket="my-bucket", namespace="development")

# Production namespace
prod_store = S3Store(bucket="my-bucket", namespace="production")
```

### 오류 처리

```python
from truthound.stores.base import (
    StoreConnectionError,
    StoreNotFoundError,
    StoreReadError,
    StoreWriteError,
)

try:
    store.initialize()
except StoreConnectionError as e:
    print(f"Connection failed: {e}")

try:
    result = store.get("nonexistent")
except StoreNotFoundError as e:
    print(f"Not found: {e.item_id}")
```

## 백엔드 비교

| 기능 | S3 | GCS | Azure Blob에서의 | 데이터베이스 |
|---------|-----|-----|------------|----------|
| 압축 | 예 | 예 | 예 | 아니요 |
| 서버 측 암호화 | 예 | 예 | 예 | N/A |
| 액세스 계층 | 예 | 아니요 | 예 | N/A |
| 사용자 정의 메타데이터 | 태그 | 아니요 | 예 | 예 |
| 연결 풀링 | N/A | N/A | N/A | 예 |
| 회로 차단기 | 아니요 | 아니요 | 아니요 | 예 |
| Backoff를 사용하여 다시 시도 | 아니요 | 아니요 | 아니요 | 예 |

## 다음 단계

- [FileSystem 스토어](filesystem.md) - 지역 개발
- [버전 관리](versioning.md) - 결과의 버전 기록
- [티어링](tiering.md) - 핫/따뜻한/콜드/아카이브 스토리지
- [캐싱](caching.md) - 인메모리 캐싱 레이어

S3와 GCS도 종료에 실패한 handle을 유지하고 명시적인 close 재시도가 성공할
때까지 새 IO를 거부합니다. 종료가 확인되지 않은 client를 정상 상태로 재사용하지 않습니다.
