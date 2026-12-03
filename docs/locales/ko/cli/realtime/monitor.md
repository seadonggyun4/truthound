# truthound realtime monitor

스트리밍 검증 메트릭을 지속적으로 모니터링합니다.

## 명령 구문

```bash
truthound realtime monitor <source> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `source` | 예 | 스트리밍 소스 (`mock`, `kafka:topic_name`, `kinesis:stream_name`) |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--interval` | `-i` | `5` | 초 단위의 모니터링 간격 |
| `--duration` | `-d` | `60` | 모니터링 시간(초) (0=무제한) |

## 설명

`realtime monitor` 명령은 연속적인 지표 모니터링을 제공합니다.

1. **연결** 스트리밍 소스
2. 간격에서 **수집** 검증 메트릭
3. **표시** 실시간 통계
4. **트랙** 시간의 흐름

## 지원되는 소스

| 소스 | 형식 | 설명 | 의존성 |
|--------|--------|-------------|------------|
| 모의 | `mock` | 테스트용 모의 데이터 소스 | 내장 |
| Kafka | `kafka:topic_name` | Apache Kafka | `aiokafka` |
| Kinesis | `kinesis:stream_name` | AWS Kinesis 스트림 | `aiobotocore` |

## 예제

### 기본 모니터링

```bash
truthound realtime monitor mock
```

출력:
```
Realtime Monitoring
===================
Source: mock
Interval: 5s
Duration: 60s

Time        Records/s    Issues/s    Pass Rate    Lag
─────────────────────────────────────────────────────────────
00:00:05    1,234        12          99.03%       0
00:00:10    1,456        8           99.45%       0
00:00:15    1,389        15          98.92%       0
00:00:20    1,502        6           99.60%       0
...

Summary (60s)
─────────────────────────────────────────────────────────────
Total Records: 84,234
Total Issues: 523
Average Pass Rate: 99.38%
Peak Throughput: 1,567 records/s
─────────────────────────────────────────────────────────────
```

### 사용자 정의 간격

```bash
# Monitor every 10 seconds
truthound realtime monitor mock --interval 10

# Monitor every 2 seconds for higher resolution
truthound realtime monitor mock --interval 2
```

### 사용자 정의 기간

```bash
# Monitor for 5 minutes
truthound realtime monitor mock --duration 300

# Monitor for 1 hour
truthound realtime monitor mock --duration 3600

# Monitor indefinitely (Ctrl+C to stop)
truthound realtime monitor mock --duration 0
```

### Kafka 주제 모니터링

```bash
# Basic Kafka monitoring
truthound realtime monitor kafka:my_topic

# Custom interval and duration
truthound realtime monitor kafka:orders --interval 10 --duration 300
```

Kafka를 가진 산출:
```
Realtime Monitoring
===================
Source: kafka:orders
Interval: 10s
Duration: 300s

Time        Records/s    Issues/s    Pass Rate    Lag       Partitions
──────────────────────────────────────────────────────────────────────────
00:00:10    2,456        24          99.02%       1,234     3/3
00:00:20    2,789        18          99.35%       987       3/3
00:00:30    2,634        31          98.82%       1,567     3/3
...
```

### Kinesis 스트림 모니터링

```bash
# Basic Kinesis monitoring
truthound realtime monitor kinesis:my_stream

# Extended monitoring
truthound realtime monitor kinesis:events --interval 5 --duration 600
```

## 표시 되는 통계

| 지표 | 설명 |
|--------|-------------|
| `Records/s` | 초당 처리되는 기록 |
| `Issues/s` | 초당 검사 문제 |
| `Pass Rate` | 유효성 검사에 통과된 레코드의 비율 |
| `Lag` | 소비자 지연 (Kafka/Kinesis 전용) |
| `Partitions` | 활성 파티션 (Kafka만 해당) |
| `Shards` | 활성 샤드 (Kinesis 전용) |

## 간격 지침

| 간격 | 사용 사례 | 오버헤드 |
|----------|----------|----------|
| 1-2s | 고해상도 디버깅 | 더 높은 |
| 5-10s | 정상적인 모니터링 | 중간 |
| 30-60s | 장기 추세 | 아래쪽 |

**추천:**
- **디버깅**: 1-2초 간격
- **정상 작동**: 5-10초 간격
- **장기 모니터링**: 30-60 초 간격

## 사용 사례

### 1. 개발 디버깅

```bash
# High-resolution monitoring for debugging
truthound realtime monitor mock --interval 2 --duration 60
```

### 2. 운영 감시

```bash
# Standard production monitoring
truthound realtime monitor kafka:orders --interval 10 --duration 0
```

### 3. 성능 테스트

```bash
# Monitor during load test
truthound realtime monitor kafka:test_topic --interval 5 --duration 300
```

### 4. 경보 통합

```bash
#!/bin/bash
# monitor_with_alerts.sh

truthound realtime monitor kafka:orders --interval 10 --duration 0 | while read line; do
  pass_rate=$(echo "$line" | awk '{print $4}' | tr -d '%')
  if [ ! -z "$pass_rate" ] && [ "$pass_rate" -lt 95 ]; then
    echo "ALERT: Pass rate dropped to ${pass_rate}%"
    # Send alert notification
  fi
done
```

### 5. CI/CD 건강 검사

```yaml
# GitHub Actions
- name: Monitor Streaming Health
  run: |
    timeout 60 truthound realtime monitor kafka:test_topic \
      --interval 5 \
      --duration 30 || true
```

## 표시 모드

### 콘솔 모드 (기본값)

색상 및 서식으로 디스플레이를 실시간으로 업데이트합니다.

### JSON 출력 (미래)

```bash
# JSON output for programmatic parsing (planned)
truthound realtime monitor mock --format json
```

## 키보드 단축키

| 키 | 작업 |
|-----|--------|
| `Ctrl+C` | 모니터링 중지 |

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 모니터링이 완료되거나 정상적으로 중지되었습니다. |
| 1 | 모니터링 오류 |
| 2 | 유효하지 않은 인수 또는 연결 오류 |

## 관련 명령

- [`realtime validate`](validate.md) - 스트리밍 데이터 검증
- [`realtime checkpoint`](checkpoint/index.md) - 체크포인트 관리

## 관련 문서

- [실시간 개요](index.md)
- [프로메테우스](../../concepts/advanced.md)
- [CI/CD 연동](../../guides/ci-cd.md)
