# 실시간 체크포인트 삭제

체크포인트를 삭제합니다.

## 명령 구문

```bash
truthound realtime checkpoint delete <CHECKPOINT_ID> [OPTIONS]
```

## 설명

스트리밍 검증 체크포인트를 삭제합니다. 기본적으로 삭제 전 확인을 요청합니다.

## 인수

| 인수 | 유형 | 필수 | 설명 |
|----------|------|----------|-------------|
| `CHECKPOINT_ID` | TEXT | 예 | 삭제할 체크포인트 ID |

## 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `--dir`, `-d` | PATH | `./checkpoints` | 체크포인트 디렉터리 |
| `--force`, `-f` | FLAG | `false` | 확인 프롬프트 건너뛰기 |

## 예제

### 확인 후 삭제

```bash
$ truthound realtime checkpoint delete abc12345
Delete checkpoint 'abc12345'? [y/N]: y
Checkpoint 'abc12345' deleted.
```

### 확인 없이 삭제

```bash
$ truthound realtime checkpoint delete abc12345 --force
Checkpoint 'abc12345' deleted.
```

### 사용자 정의 디렉터리에서 삭제

```bash
truthound realtime checkpoint delete abc12345 --dir ./my_checkpoints
```

## 경고

!!! warning "돌이킬 수 없는 가동"
    체크포인트를 삭제하는 것은 되돌릴 수 없습니다. 삭제된 후에는 체크포인트에서 유효성 검사를 다시 시작할 수 없습니다. `--force` 플래그를 주의해서 사용하십시오.

## 오류 처리

체크포인트가 발견되지 않는 경우:

```bash
$ truthound realtime checkpoint delete nonexistent
Error: Checkpoint 'nonexistent' not found
```

체크포인트 디렉터리가 존재하지 않는 경우:

```bash
$ truthound realtime checkpoint delete abc12345 --dir ./missing
Error: Checkpoint directory not found: ./missing
```

## 관련 명령

- [`realtime checkpoint list`](list.md) - 모든 체크포인트 목록
- [`realtime checkpoint show`](show.md) - 체크포인트 상세 정보 표시
