# 실시간 체크포인트 명령

스트리밍 유효성 체크포인트을 관리합니다.

## 개요

체크포인트를 사용하면 스트리밍 유효성 검사 파이프라인의 상태를 저장하고 복원할 수 있습니다. 다음 용도로 유용합니다.

- 실패 후 유효성 검사 다시 시작
- 검사 기록 감사
- 스트리밍 파이프라인 디버깅

## 명령

| 명령 | 설명 |
|---------|-------------|
| [`list`](list.md) | 사용 가능한 스트리밍 체크포인트 목록 |
| [`show`](show.md) | 특정 체크포인트의 상세 정보 보기 |
| [`delete`](delete.md) | 체크포인트 삭제 |

## 빠른 참조

```bash
# List all checkpoints
truthound realtime checkpoint list

# List checkpoints in a specific directory
truthound realtime checkpoint list --dir ./my_checkpoints

# Show checkpoint details
truthound realtime checkpoint show abc12345

# Delete a checkpoint
truthound realtime checkpoint delete abc12345

# Delete without confirmation
truthound realtime checkpoint delete abc12345 --force
```

## 체크포인트 저장소

기본적으로 체크포인트는 `./checkpoints/` 디렉토리에 저장됩니다. 각 체크포인트는 명명 규칙 `checkpoint_{id}.json`이있는 JSON 파일로 저장됩니다.

## 관련 명령

- [`realtime validate`](../validate.md) - 스트리밍 데이터 검증
- [`realtime monitor`](../monitor.md) - 스트리밍 파이프라인 모니터링
