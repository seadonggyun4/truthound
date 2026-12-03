# 스트리밍 데이터 소스

이 문서에서는 Apache Kafka 통합을 포함하여 Truthound의 스트리밍 데이터 소스에 대해 다룹니다.

## 개요

스트리밍 데이터 소스를 사용하면 메시지 스트리밍 플랫폼의 데이터를 검증할 수 있습니다. 이는 실시간 스트리밍이 아닌 고정 메시지 수의 일괄 처리를 위해 설계된 **bounded** 데이터 소스입니다.

> **참고**: 윈도우 및 연속 처리로 실시간 스트리밍 검증을 보려면 `truthound.realtime.streaming`을 참조하십시오.

| 플랫폼 | 드라이버 | 설치 |
|----------|--------|--------------|
| 카프카 | `aiokafka` | `pip install aiokafka` |

### 주요 특징

- **제한 소비**: 최대 `max_messages`개의 메시지 읽기
- **비동기 우선**: 모든 작업이 비동기
- **스키마 추론**: 메시지 샘플에서 스키마를 자동으로 추론
- **메시지 역직렬화**: JSON, Avro 및 문자열 형식 지원

## 아파치 카프카

### 설치

```bash
pip install aiokafka
```

### 기본 사용법

```python
from truthound.datasources.streaming import KafkaDataSource, KafkaDataSourceConfig

config = KafkaDataSourceConfig(
    bootstrap_servers="localhost:9092",
    topic="my-topic",
    max_messages=10000,
)

source = KafkaDataSource(config)

async with source:
    schema = await source.get_schema_async()
    lf = await source.to_polars_lazyframe_async()
```

### 연결 문자열

```python
from truthound.datasources.streaming import KafkaDataSource

# From connection string
source = KafkaDataSource.from_connection_string(
    "kafka://localhost:9092/my-topic",
    max_messages=5000,
)

# Multiple brokers
source = KafkaDataSource.from_connection_string(
    "kafka://broker1:9092,broker2:9092/my-topic",
)
```

### 설정

```python
from truthound.datasources.streaming import KafkaDataSourceConfig

config = KafkaDataSourceConfig(
    # Connection
    bootstrap_servers="localhost:9092",
    topic="user-events",
    group_id="truthound-datasource",

    # Consumption
    max_messages=10000,           # Maximum messages to consume (bounded)
    consume_timeout=30.0,         # Timeout waiting for messages
    auto_offset_reset="earliest", # Start from beginning

    # Security
    security_protocol="PLAINTEXT",  # PLAINTEXT, SSL, SASL_SSL
    sasl_mechanism=None,            # PLAIN, SCRAM-SHA-256, etc.
    sasl_username=None,
    sasl_password=None,
    ssl_cafile=None,
    ssl_certfile=None,
    ssl_keyfile=None,

    # Partition control
    partition=None,               # Specific partition (None for all)
    start_offset=None,            # Starting offset
    end_offset=None,              # Ending offset

    # Message handling
    key_deserializer="string",    # json, string, bytes
    include_key=True,             # Include message key
    include_headers=False,        # Include message headers
    deserializer_type="json",     # Message value format

    # Metadata
    include_metadata=False,       # Include Kafka metadata
    metadata_prefix="_kafka_",    # Prefix for metadata fields

    # Schema inference
    schema_sample_size=100,       # Messages to sample for schema
)
```

### 인증

#### SASL/PLAIN

```python
config = KafkaDataSourceConfig(
    bootstrap_servers="kafka.example.com:9093",
    topic="secure-topic",
    security_protocol="SASL_SSL",
    sasl_mechanism="PLAIN",
    sasl_username="user",
    sasl_password="password",
)
source = KafkaDataSource(config)
```

#### SASL/SCRAM으로의 변환

```python
config = KafkaDataSourceConfig(
    bootstrap_servers="kafka.example.com:9093",
    topic="secure-topic",
    security_protocol="SASL_SSL",
    sasl_mechanism="SCRAM-SHA-256",
    sasl_username="user",
    sasl_password="password",
)
```

#### SSL/TSL 인증서

```python
config = KafkaDataSourceConfig(
    bootstrap_servers="kafka.example.com:9093",
    topic="secure-topic",
    security_protocol="SSL",
    ssl_cafile="/path/to/ca.pem",
    ssl_certfile="/path/to/client.pem",
    ssl_keyfile="/path/to/client.key",
)
```

### 컨플루언트 클라우드

```python
from truthound.datasources.streaming import KafkaDataSource

source = KafkaDataSource.from_confluent(
    bootstrap_servers="pkc-xxxxx.us-east-1.aws.confluent.cloud:9092",
    topic="my-topic",
    api_key="ABCDEFGHIJKLMNOP",
    api_secret="secret123",
    max_messages=10000,
)
```

### 메시지 비선형화

#### JSON (기본값)

```python
config = KafkaDataSourceConfig(
    bootstrap_servers="localhost:9092",
    topic="json-topic",
    deserializer_type="json",  # Default
)
```

메시지 형식:
```json
{"user_id": 123, "action": "login", "timestamp": "2024-01-01T00:00:00Z"}
```

#### Avro

```python
config = KafkaDataSourceConfig(
    bootstrap_servers="localhost:9092",
    topic="avro-topic",
    deserializer_type="avro",
)
```

> **참고**: Avro을 역직렬화하려면 `fastavro` 라이브러리가 필요합니다. `pip install fastavro`

### 메타데이터 포함

출력에 Kafka 메시지 메타데이터를 포함하십시오:

```python
config = KafkaDataSourceConfig(
    bootstrap_servers="localhost:9092",
    topic="my-topic",
    include_metadata=True,      # Include topic, partition, offset, timestamp
    include_key=True,           # Include message key
    include_headers=True,       # Include message headers
    metadata_prefix="_kafka_",  # Prefix for metadata fields
)

source = KafkaDataSource(config)

async with source:
    lf = await source.to_polars_lazyframe_async()
    df = lf.collect()
    print(df.columns)
    # ['user_id', 'action', '_kafka_key', '_kafka_topic', '_kafka_partition', '_kafka_offset', '_kafka_timestamp']
```

### 파티션 제어

특정 파티션 또는 오프셋 범위에서 읽기:

```python
# Specific partition
config = KafkaDataSourceConfig(
    bootstrap_servers="localhost:9092",
    topic="my-topic",
    partition=0,  # Only partition 0
)

# Offset range
config = KafkaDataSourceConfig(
    bootstrap_servers="localhost:9092",
    topic="my-topic",
    start_offset=1000,
    end_offset=2000,
)
```

### 주제 정보

```python
source = KafkaDataSource(config)

async with source:
    # Get topic metadata
    info = await source._get_topic_info()
    # {'topic': 'my-topic', 'partitions': [0, 1, 2], 'partition_count': 3}

    # Get partition offsets
    offsets = await source.get_topic_offsets_async()
    # {'offsets': {0: (0, 1000), 1: (0, 1500), 2: (0, 800)}}
    # Format: {partition: (beginning_offset, end_offset)}
```

### 메시지 소비 중

#### 배치 소비

```python
source = KafkaDataSource(config)

async with source:
    # Consume all messages up to max_messages
    lf = await source.to_polars_lazyframe_async()
    df = lf.collect()
    print(f"Consumed {len(df)} messages")
```

#### 반복적 인 소비

```python
source = KafkaDataSource(config)

async with source:
    async for batch in source.iter_messages_async(
        batch_size=100,
        max_messages=10000,
    ):
        # Process each batch
        for msg in batch:
            process(msg)
```

### 소비자 그룹 운영

```python
source = KafkaDataSource(config)

async with source:
    # Consume messages
    lf = await source.to_polars_lazyframe_async()

    # Commit offsets (save progress)
    await source.commit_offsets_async()

    # Get committed offsets
    committed = await source.get_committed_offsets_async()
    # {0: 1000, 1: 1500, 2: 800}
```

### 샘플링

```python
source = KafkaDataSource(config)

async with source:
    # Create a sampled data source with fewer messages
    sampled = await source.sample_async(n=1000)

    async with sampled:
        lf = await sampled.to_polars_lazyframe_async()
```

> **참고**: Kafka는 임의 샘플링을 지원하지 않습니다. 샘플링은 처음부터 메시지 수를 줄이도록 구성된 소스를 반환합니다.

## 메시지 Deserializers

### 내장 Deserializers

| 유형 | 클래스 | 설명 |
|------|-------|-------------|
| `json` | `JSONDeserializer` | JSON 메시지 |
| `avro` | `AvroDeserializer` | 아파치 Avro (`fastavro`) |
| `string` | `JSONDeserializer` | JSON으로 처리 |

### JSONDeserializer

```python
from truthound.datasources.streaming import JSONDeserializer

deserializer = JSONDeserializer(encoding="utf-8")

# Deserialize bytes
message = deserializer.deserialize(b'{"user": "alice", "action": "login"}')
# {'user': 'alice', 'action': 'login'}
```

### AvroDeserializer

```python
from truthound.datasources.streaming import AvroDeserializer

# With schema
schema = {
    "type": "record",
    "name": "UserEvent",
    "fields": [
        {"name": "user_id", "type": "int"},
        {"name": "action", "type": "string"},
    ],
}

deserializer = AvroDeserializer(schema=schema)
message = deserializer.deserialize(avro_bytes)
```

## 검증 예제

Kafka 소스를 validation API와 함께 사용하기:

```python
import truthound as th
from truthound.datasources.streaming import KafkaDataSource, KafkaDataSourceConfig

async def validate_kafka_topic():
    config = KafkaDataSourceConfig(
        bootstrap_servers="localhost:9092",
        topic="user-events",
        max_messages=10000,
    )

    source = KafkaDataSource(config)

    async with source:
        # Get LazyFrame
        lf = await source.to_polars_lazyframe_async()
        df = lf.collect()

        # Validate with truthound
        report = th.check(
            df,
            validators=["null", "type"],
            columns=["user_id", "action", "timestamp"],
        )

        # Or with rules
        report = th.check(
            df,
            rules={
                "user_id": ["not_null"],
                "action": [{"type": "allowed_values", "values": ["login", "logout", "purchase"]}],
                "timestamp": ["not_null", {"type": "datetime"}],
            },
        )

        print(f"Validated {len(df)} messages, found {len(report.issues)} issues")

# Run
import asyncio
asyncio.run(validate_kafka_topic())
```

## 오류 처리

```python
from truthound.datasources.streaming import (
    KafkaDataSource,
    KafkaDataSourceConfig,
    KafkaDataSourceError,
    KafkaConnectionError,
    DeserializationError,
)

config = KafkaDataSourceConfig(
    bootstrap_servers="localhost:9092",
    topic="my-topic",
)

try:
    source = KafkaDataSource(config)
    async with source:
        lf = await source.to_polars_lazyframe_async()
except KafkaConnectionError as e:
    print(f"Connection failed: {e}")
    print(f"Bootstrap servers: {e.bootstrap_servers}")
except DeserializationError as e:
    print(f"Failed to deserialize message: {e}")
    print(f"Offset: {e.offset}")
except KafkaDataSourceError as e:
    print(f"Kafka error: {e}")
```

## 팩토리 함수

```python
from truthound.datasources import from_kafka

# Create Kafka source
source = await from_kafka(
    bootstrap_servers="localhost:9092",
    topic="my-topic",
    max_messages=10000,
)

async with source:
    lf = await source.to_polars_lazyframe_async()
```

## 기본 클래스

사용자 지정 스트리밍 소스를 구현하려면:

```python
from truthound.datasources.streaming import (
    BaseStreamingDataSource,
    StreamingDataSourceConfig,
    MessageDeserializer,
    JSONDeserializer,
    AvroDeserializer,
    StreamingDataSourceError,
    DeserializationError,
)
```

## 권장 사항

1. **적절한 `max_messages` 설정** - 데이터 범위와 메모리 간의 균형
2. **사용 `consume_timeout`** - 빈 주제에 매달려 방지
3. **`auto_offset_reset` 구성** - 전체 주제 스캔에 "가장 빠른"사용, 최근의 경우에만 "최신"
4. **프로덕션에서 SSL/SASL 사용** - 인증으로 보안 연결
5. **스키마 추론을 위한 샘플** - 작은 샘플이 더 빠릅니다. 스키마가 복잡한 경우 증가
6. **일렬화 오류 처리**: 형식이 잘못된 메시지는 기본적으로 건너뜁니다.
7. **처리 후 오프셋 커밋** - 후속 실행에 대한 트랙 진행률

## 5단계 vs 10단계

| 기능 | 단계 5 (DataSources) | 10 단계 (실시간) |
|---------|----------------------|---------------------|
| 목적 | 일괄 검증 | 지속적인 모니터링 |
| 소비 | 경계 (max_messages) | 지속성 (Continuous) |
| API | 비동기 DataSource | 스트림 어댑터 |
| 사용 사례 | 데이터 품질 검사 | 실시간 경보 |
| 모듈 | `truthound.datasources.streaming` | `truthound.realtime.streaming` |

최신 메시지의 주기적인 배치 검증을 위해 5단계 스트리밍 소스를 사용합니다. 윈도우 및 마이크로 배치 처리를 통해 연속적이고 이벤트 중심의 검증을 위해 10단계 실시간 스트리밍을 사용하십시오.

## MCP의 브로커 메시지 처리

브로커 어댑터는 별도의 `truthound.realtime` 네임스페이스를 사용합니다. `ExactlyOnceProcessor.process_message(message)`은 동일한 기본 중복 제거, 트랜잭션, 소스 커밋, 싱크 출력 및 통계 경로를 통해 `run()`와 같은 이미 소비된 메시지를 처리합니다. 구성된 백엔드 의미 체계를 유지합니다. `recover()`은 보류 중인 트랜잭션을 롤백하고 외부에서 정확히 한 번 전달되는 증거가 아닙니다. 개발 MCP 프로파일은 [MCP 가이드](../mcp.md#native-broker-adapters-and-processing)에서 승인된 브로커 소유자, 배치, ack, 창 및 복구 제어를 제공합니다.


## 네이티브 검증 pipeline과 Flight

`StreamingValidationPipeline.validate_source(source)`는 네이티브 파일·Arrow Flight
청크를 공유 검증기 상태로 처리한 뒤 완료된 전체 행 수로 한 번 최종 집계합니다.
닫힌 소스는 호출이 열고 실패를 포함해 항상 닫습니다. 이미 열린 소스는 빌려 쓰며
호출자가 계속 소유합니다. 실패를 숨기지 않습니다.

Arrow Flight는 `FlightStreamChunk.data`을 읽고 남은 배치와 슬라이스 오프셋을 보존하며, 열 선택과 행 수 제한을 적용합니다. 클라이언트를 닫기 전에 리더를 취소합니다. 데이터를 모두 읽기 전까지 행 수는 알 수 없습니다(`len`에서 `TypeError` 반환). 스트림 요청에는 네이티브 RPC 시간 제한과 인증 헤더가 적용됩니다. [MCP 스트리밍 세션 승인](../mcp.md#native-stream-and-async-stream-validation-sessions)을 통해서도 이 API를 사용할 수 있습니다.
