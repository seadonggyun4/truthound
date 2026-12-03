# 실시간 명령

실시간 데이터 품질 모니터링을 위한 스트리밍 검증 명령.

## 개요

| 명령 | 설명 | 주요 사용 사례 |
|---------|-------------|------------------|
| [`validate`](validate.md) | 스트리밍 데이터 검증 | 실시간 품질 검사 |
| [`monitor`](monitor.md) | 검증 지표 모니터링 | 지속적인 모니터링 |
| [`checkpoint`](checkpoint/index.md) | 검증 체크포인트 관리 | 상태 관리 |

### 체크포인트 하위 명령

| 하위 명령 | 설명 |
|------------|-------------|
| [`checkpoint list`](checkpoint/list.md) | 사용 가능한 체크포인트 목록 |
| [`checkpoint show`](checkpoint/show.md) | 체크포인트 상세 정보 표시 |
| [`checkpoint delete`](checkpoint/delete.md) | 체크포인트 삭제 |

## 실시간 검증이란 무엇입니까?

실시간 검증을 통해 스트리밍 소스에 대한 지속적인 데이터 품질 모니터링이 가능합니다.

- **스트리밍 검증** - 파이프라인을 통해 흐르는 데이터를 확인합니다.
- **지표 모니터링** - 시간에 따른 품질 지표 추적
- **체크포인트 복구** - 저장된 상태에서 유효성 검사 다시 시작
- **여러 출처** - Kafka, Kinesis, 테스트용 모의 소스

## 지원되는 스트리밍 소스

| 소스 | 형식 | 설명 | 의존성 |
|--------|--------|-------------|------------|
| 모의 | `mock` | 테스트용 모의 데이터 소스 | 내장 |
| Kafka | `kafka:topic_name` | Apache Kafka | `aiokafka` |
| Kinesis | `kinesis:stream_name` | AWS Kinesis 스트림 | `aiobotocore` |

### 설치

```bash
# For Kafka support
pip install truthound[kafka]

# For Kinesis support
pip install truthound[kinesis]

# For all streaming sources
pip install truthound[streaming]
```

## 워크플로우

```mermaid
graph LR
    A[Streaming Source] --> B[realtime validate]
    B --> C[Validation Results]
    B --> D[Checkpoints]
    A --> E[realtime monitor]
    E --> F[Metrics Dashboard]
    D --> G[realtime checkpoint]
```

## 간단한 예제

### 스트리밍 데이터 검증

```bash
# Mock source for testing
truthound realtime validate mock

# Kafka topic
truthound realtime validate kafka:my_topic --batch-size 500

# Kinesis stream
truthound realtime validate kinesis:my_stream --max-batches 100
```

### 모니터 측정치

```bash
# Basic monitoring
truthound realtime monitor mock

# Custom interval and duration
truthound realtime monitor kafka:my_topic --interval 10 --duration 300
```

### 체크포인트 관리

```bash
# List checkpoints
truthound realtime checkpoint list

# Show checkpoint details
truthound realtime checkpoint show abc12345

# Delete checkpoint
truthound realtime checkpoint delete abc12345 --force
```

## 아키텍처

### 검증 흐름

1. Kafka, Kinesis 또는 모의 소스에 **연결**합니다.
2. 수신한 레코드를 설정한 크기의 **배치**로 묶습니다.
3. 지정한 검증기로 각 배치를 **검사**합니다.
4. 각 배치를 처리한 후 체크포인트를 **저장**합니다.
5. 검증 결과와 지표를 **보고**합니다.

### 체크포인트 시스템

체크포인트를 사용하면 다음 작업을 수행할 수 있습니다.

- **복구** - 마지막 성공적인 배치에서 재개
- **진행 추적** - 유효성 검사가 중단된 위치를 정확히 알 수 있음
- **상태 저장** - 프로세스를 다시 시작해도 저장된 상태가 유지됩니다.

```bash
# Checkpoints are saved automatically
./checkpoints/
├── abc12345.json
├── def67890.json
└── ...
```

## 사용 사례

### 1. Kafka 파이프라인 모니터링

```bash
# Validate Kafka messages
truthound realtime validate kafka:orders --validators null,range --batch-size 1000

# Monitor continuously
truthound realtime monitor kafka:orders --interval 5 --duration 0
```

### 2. Kinesis 스트림 검증 {#2}

```bash
# Validate Kinesis records
truthound realtime validate kinesis:events --max-batches 50

# Check validation status
truthound realtime checkpoint list --format json
```

### 3. 개발 테스트

```bash
# Use mock source for testing
truthound realtime validate mock --validators null,unique --batch-size 100

# Monitor mock metrics
truthound realtime monitor mock --interval 2 --duration 30
```

### 4. CI/CD 통합

```yaml
# GitHub Actions
- name: Validate Streaming Pipeline
  run: |
    truthound realtime validate kafka:test_topic \
      --validators null,range \
      --max-batches 10 \
      -o results.json

    # Check results
    python -c "
    import json
    with open('results.json') as f:
        data = json.load(f)
    if data['failed_batches'] > 0:
        exit(1)
    "
```

## 성능 고려 사항

| 매개변수 | 영향 | 추천 |
|-----------|--------|----------------|
| `--batch-size` | 메모리 사용량, 지연 시간 | 대부분의 경우 500-2000 |
| `--max-batches` | 총 처리 시간 | 테스트 범위에 따라 설정 |
| `--interval` | 모니터링 오버헤드 | 5-30 초 |

## 명령 참조

- [validate](validate.md) - 스트리밍 데이터 검증
- [monitor](monitor.md) - 검증 메트릭 모니터링
- [checkpoint](checkpoint/index.md) - 체크포인트 관리

## 관련 문서

- [Kafka 통합](../../guides/datasources.md)
- [CI/CD 연동](../../guides/ci-cd.md)
- [고급 기능](../../concepts/advanced.md)
