# truthound realtime validate

실시간 소스에서 스트리밍 데이터 검증

## 명령 구문

```bash
truthound realtime validate <source> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `source` | 예 | 스트리밍 소스 (`mock`, `kafka:topic_name`, `kinesis:stream_name`) |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--validators` | `-v` | None | 사용 검증기(comma-separated) |
| `--batch-size` | `-b` | `1000` | 가공을 위한 배치 크기 |
| `--max-batches` | | `10` | 프로세스에 대한 최대 일괄 처리 수 (0=unlimited) |
| `--output` | `-o` | None | 유효성 검사 결과를 위한 출력 파일 |
| `--checkpoint-dir` | `-c` | `./checkpoints` | 체크포인트을 저장할 디렉터리 |
| `--checkpoint-interval` | | `0` | 배치 N개마다 체크포인트 저장(0이면 마지막에만 저장) |

## 설명

`realtime validate` 명령은 스트리밍 데이터를 실시간으로 검증합니다.

1. **연결** 스트리밍 소스
2. **배치** 들어오는 기록
3. 지정한 검증기로 각 배치를 **검사**합니다.
4. **저장** 복구를위한 체크포인트
5. **보고서** 확인 결과

## 지원되는 소스

| 소스 | 형식 | 설명 | 의존성 |
|--------|--------|-------------|------------|
| 모의 | `mock` | 테스트용 모의 데이터 소스 | 내장 |
| Kafka | `kafka:topic_name` | Apache Kafka | `aiokafka` |
| Kinesis | `kinesis:stream_name` | AWS Kinesis 스트림 | `aiobotocore` |

## 예제

### 모의 소스를 사용한 기본 검증

```bash
truthound realtime validate mock
```

출력:
```
Starting streaming validation...
  Source: mock
  Batch size: 1000
  Validators: all

Batch 1: 1000 records, 5 issues [ISSUES]
Batch 2: 1000 records, 3 issues [ISSUES]
...
Batch 10: 1000 records, 2 issues [ISSUES]

Summary
========================================
Batches processed: 10
Total records: 10000
Total issues: 42
Pass rate: 99.58%
========================================
```

### 검증기 지정

```bash
truthound realtime validate mock --validators null,range
```

스트리밍 데이터에서 `null` 및 `range` 검증자만 실행합니다.

### 사용자 정의 일괄 크기

```bash
# Smaller batches for lower latency
truthound realtime validate mock --batch-size 500

# Larger batches for higher throughput
truthound realtime validate mock --batch-size 2000
```

### 제한 배치 수

```bash
# Process only 5 batches
truthound realtime validate mock --max-batches 5

# Unlimited processing (run until stopped)
truthound realtime validate mock --max-batches 0
```

### Kafka 주제 검증

```bash
# Basic Kafka validation
truthound realtime validate kafka:my_topic

# With custom settings
truthound realtime validate kafka:orders \
  --validators null,range,unique \
  --batch-size 500 \
  --max-batches 100
```

!!! note "카프카 의존성"
    Kafka 지원은 aiokafka가 필요합니다 :
    ```bash
    pip install truthound[kafka]
    ```

### Kinesis 스트림 유효성 검사

```bash
# Basic Kinesis validation
truthound realtime validate kinesis:my_stream

# With custom settings
truthound realtime validate kinesis:events \
  --batch-size 2000 \
  --max-batches 50
```

!!! note "Kinesis 의존성"
    Kinesis를 사용하려면 aiobotocore를 설치합니다.
    ```bash
    pip install truthound[kinesis]
    ```

### 결과를 파일로 저장

```bash
truthound realtime validate mock -o results.json
```

출력 파일(`results.json`):
```json
{
  "batches": [
    {
      "batch_number": 1,
      "records": 1000,
      "issues": 5
    },
    {
      "batch_number": 2,
      "records": 1000,
      "issues": 3
    }
  ],
  "stats": {
    "total_batches": 10,
    "total_records": 10000,
    "total_issues": 42,
    "pass_rate": 0.9958
  }
}
```

## 검증기

스트리밍 데이터의 일반적인 검증자:

| 검증기 | 설명 | 사용 사례 |
|-----------|-------------|----------|
| `null` | null 값 확인 | 필수 필드 |
| `range` | 숫자 범위 확인 | 값 범위 |
| `unique` | 유일성 확인 | 중복 감지 |
| `pattern` | 문자열 패턴 검사 | 형식 유효성 검사 |
| `type` | 데이터 형식 확인 | Schema 준수 |

```bash
# Multiple validators
truthound realtime validate kafka:orders --validators null,range,unique,pattern
```

## 배치 크기 지침

| 배치 크기 | 지연 시간 | 처리량 | 메모리 |
|------------|---------|------------|--------|
| 100-500 | 낮음 | 아래쪽 | 낮음 |
| 500-1000 | 중간 | 중간 | 중간 |
| 1000-5000 | 더 높은 | 더 높은 | 더 높은 |

**추천:**
- **낮은 지연 시간**: 100-500 배치 크기 사용
- **높은 처리량**: 1000-5000 배치 크기를 사용하십시오
- **메모리 제한됨**: 작은 배치 사용

## 사용 사례

### 1. 개발 테스트

```bash
# Test validation logic with mock data
truthound realtime validate mock \
  --validators null,range \
  --batch-size 100 \
  --max-batches 5
```

### 2. 운영 Kafka 파이프라인

```bash
# Validate production Kafka messages
truthound realtime validate kafka:orders \
  --validators null,range,unique \
  --batch-size 1000 \
  --max-batches 0 \
  -o /logs/validation_$(date +%Y%m%d).json
```

### 3. CI/CD 통합

```yaml
# GitHub Actions
- name: Validate Streaming Data
  run: |
    truthound realtime validate kafka:test_topic \
      --max-batches 10 \
      -o results.json

    # Check results
    python -c "
    import json
    with open('results.json') as f:
        data = json.load(f)
    if data['pass_rate'] < 0.99:
        print(f'Pass rate too low: {data[\"pass_rate\"]}')
        exit(1)
    "
```

### 4. Kinesis 분석 {#4}

```bash
# Validate Kinesis stream before analytics
truthound realtime validate kinesis:clickstream \
  --validators null,type \
  --batch-size 2000 \
  --max-batches 100 \
  -o kinesis_validation.json
```

## 체크포인트

체크포인트는 자동으로 `./checkpoints` 디렉토리에 저장됩니다.

### 체크포인트 저장

```bash
# Default: saves to ./checkpoints
truthound realtime validate mock

# Custom checkpoint directory
truthound realtime validate mock -c ./my_checkpoints

# Save checkpoint every 5 batches
truthound realtime validate mock --checkpoint-interval 5
```

출력:
```
Starting streaming validation...
  Source: mock
  Batch size: 1000
  Validators: all
  Checkpoint dir: checkpoints
  Checkpoint interval: every 5 batches

Batch 1b95bd0e: 1000 records, 0 issues [OK]
Batch 70fe5925: 1000 records, 0 issues [OK]
Batch 4ccadf60: 1000 records, 0 issues [OK]
Batch 8a2e1f3b: 1000 records, 0 issues [OK]
Batch 9c4d2e5a: 1000 records, 0 issues [OK]
  [Checkpoint saved: a1b2c3d4]
...

Final checkpoint saved: e5f6g7h8
```

### 체크포인트 관리

```bash
# List checkpoints (default: ./checkpoints)
truthound realtime checkpoint list

# View checkpoint details
truthound realtime checkpoint show a1b2c3d4

# Delete checkpoint
truthound realtime checkpoint delete a1b2c3d4

# Use custom directory
truthound realtime checkpoint list --dir ./my_checkpoints
```

### 체크포인트 파일 구조

```
./checkpoints/
├── checkpoint_a1b2c3d4.json
├── checkpoint_e5f6g7h8.json
└── ...
```

각 체크포인트는 다음을 포함합니다:

- `checkpoint_id`: 고유 식별자
- `created_at`: 생성 타임스탬프
- `batch_count`: 처리되는 배치의 수
- `total_records`: 총 레코드 검증됨
- `total_issues`: 총 발견 된 문제
- `state_snapshot`: 복구에 대한 유효성 검사 상태

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류(잘못된 인수, 연결 오류 또는 기타 오류) |

> **참고**: 출력에서 유효성 검사 문제가 보고되지만 종료 코드에는 영향을 주지 않습니다. CI/CD 결정을 위해 `--output`을 사용하고 JSON 파일을 구문 분석하십시오.

## 관련 명령

- [`realtime monitor`](monitor.md) - 검증 메트릭 모니터링
- [`realtime checkpoint`](checkpoint.md) - 체크포인트 관리
- [`check`](../core/check.md) - 배치 검증

## 관련 문서

- [실시간 개요](index.md)
- [CI/CD 연동](../../guides/ci-cd.md)
- [Kafka 통합](../../guides/datasources.md)
