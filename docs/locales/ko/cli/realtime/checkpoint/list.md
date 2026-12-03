# 실시간 체크포인트 목록

사용 가능한 스트리밍 체크포인트을 나열합니다.

## 명령 구문

```bash
truthound realtime checkpoint list [OPTIONS]
```

## 설명

체크포인트 디렉토리에 저장된 모든 사용 가능한 스트리밍 검사점을 표시합니다. 검사점 ID, 생성 시간, 처리한 일괄 처리 횟수, 총 레코드 및 총 문제를 표시합니다.

## 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `--dir`, `-d` | PATH | `./checkpoints` | 체크포인트 디렉터리 |
| `--format`, `-f` | TEXT | `console` | 출력 형식 (`console`, `json`) |

## 예제

### 기본 디렉터리에 체크포인트 목록

```bash
$ truthound realtime checkpoint list

Checkpoints in ./checkpoints
============================================================
ID           Created              Batches   Records    Issues
------------------------------------------------------------
abc12345     2026-01-15 10:30:00       50     50000       125
def67890     2026-01-15 11:45:00       30     30000        89
ghi11111     2026-01-15 14:20:00      100    100000       312

Total: 3 checkpoint(s)
```

### 사용자 정의 디렉터리에 체크포인트 목록

```bash
truthound realtime checkpoint list --dir ./my_checkpoints
```

### JSON으로 출력

```bash
$ truthound realtime checkpoint list --format json
[
  {
    "checkpoint_id": "abc12345",
    "created_at": "2026-01-15T10:30:00",
    "batch_count": 50,
    "total_records": 50000,
    "total_issues": 125
  },
  ...
]
```

## 출력 필드

| 필드 | 설명 |
|-------|-------------|
| ID | 고유 체크포인트 식별자 |
| 생성일 | 체크포인트을 만들 때 타임스탬프 |
| 배치 | 처리 된 일괄 처리 수 |
| 레코드 | 전체 레코드 수 확인됨 |
| 문제 | 총 유효성 검사 문제 수 검색됨 |

## 관련 명령

- [`realtime checkpoint show`](show.md) - 체크포인트 상세 정보 표시
- [`realtime checkpoint delete`](delete.md) - 체크포인트 삭제
- [`realtime validate`](../validate.md) - 스트리밍 데이터 검증
