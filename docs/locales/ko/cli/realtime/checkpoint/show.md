# 실시간 체크포인트 쇼

특정 체크포인트의 세부 정보를 표시합니다.

## 명령 구문

```bash
truthound realtime checkpoint show <CHECKPOINT_ID> [OPTIONS]
```

## 설명

스트림 위치 및 상태 스냅샷을 포함한 특정 스트리밍 유효성 체크포인트에 대한 자세한 정보를 표시합니다.

## 인수

| 인수 | 유형 | 필수 | 설명 |
|----------|------|----------|-------------|
| `CHECKPOINT_ID` | TEXT | 예 | 표시할 체크포인트 ID |

## 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `--dir`, `-d` | PATH | `./checkpoints` | 체크포인트 디렉터리 |

## 예제

### 체크포인트 상세 정보 표시

```bash
$ truthound realtime checkpoint show abc12345

Checkpoint: abc12345
========================================
Created: 2026-01-15 10:30:00
Batches processed: 50
Total records: 50000
Total issues: 125

Stream Position:
  offset: 125000
  partition: 0
  topic: my_topic

State snapshot keys: ['validator_state', 'metrics', 'last_batch_id']
```

### 사용자 정의 디렉토리에 체크포인트 보이기

```bash
truthound realtime checkpoint show abc12345 --dir ./my_checkpoints
```

## 출력 필드

| 필드 | 설명 |
|-------|-------------|
| 체크포인트 | 고유 체크포인트 식별자 |
| 생성일 | 체크포인트을 만들 때 타임스탬프 |
| 가공되는 배치 | 검증 된 일괄 처리 수 |
| 총 레코드 수 | 전체 레코드 수 확인됨 |
| 총 문제 | 총 유효성 검사 문제 수 검색됨 |
| 스트림 위치 | 스트림의 현재 위치(오프셋, 파티션, 주제) |
| 스냅샷 키 상태 | 체크포인트 상태에 저장된 키 |

## 오류 처리

체크포인트가 발견되지 않는 경우:

```bash
$ truthound realtime checkpoint show nonexistent
Error: Checkpoint 'nonexistent' not found
```

## 관련 명령

- [`realtime checkpoint list`](list.md) - 모든 체크포인트 목록
- [`realtime checkpoint delete`](delete.md) - 체크포인트 삭제
