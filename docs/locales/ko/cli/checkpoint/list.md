# truthound checkpoint list

구성 파일에서 사용 가능한 모든 체크포인트를 나열합니다.

## 명령 구문

```bash
truthound checkpoint list [OPTIONS]
```

## 인수

이 명령은 필수 인수가 없습니다.

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--config` | `-c` | None | 체크포인트 설정 파일 |
| `--format` | `-f` | `console` | 출력 형식(console, json) |

## 설명

`checkpoint list` 명령은 구성 파일에 정의된 모든 체크포인트을 표시합니다.

1. **목록** 모든 체크포인트 이름
2. **표시 내용** 설명 및 데이터 자산
3. **표시** 검증기 수
4. **보고서** 알림 설정

## 예제

### 기본 사용법

```bash
truthound checkpoint list --config truthound.yaml
```

출력:
```
Checkpoints (2):
  - daily_data_validation
      Data: data/production.csv
      Actions: 3
      Triggers: 1
  - hourly_metrics_check
      Data: data/metrics.parquet
      Actions: 1
      Triggers: 1
```

### 사용자 설정 파일

```bash
truthound checkpoint list --config production.yaml
```

### JSON 출력

```bash
truthound checkpoint list --config truthound.yaml --format json
```

출력:
```json
[
  {
    "name": "daily_data_validation",
    "config": {
      "data_source": "data/production.csv",
      "validators": ["null", "duplicate", "range", "regex"]
    },
    "actions": [...],
    "triggers": [...]
  },
  {
    "name": "hourly_metrics_check",
    "config": {
      "data_source": "data/metrics.parquet",
      "validators": ["null", "range"]
    },
    "actions": [...],
    "triggers": [...]
  }
]
```

참고: JSON 출력은 체크포인트 객체의 배열을 직접 반환합니다(외부 객체에 래핑되지 않음).

### 자세히 보기

콘솔 출력은 요약을 보여줍니다. 자세한 체크포인트 정보는 JSON 형식을 사용하고 파이프를 `jq`으로 사용하십시오.

```bash
truthound checkpoint list --format json | jq '.[] | select(.name == "daily_data_validation")'
```

## 사용 사례

### 1. 발견

프로젝트에서 사용 가능한 체크포인트를 찾습니다.

```bash
truthound checkpoint list -c truthound.yaml
```

### 2. CI/CD 스크립트

자동 실행을 위한 목록 체크포인트:

```bash
# Run all checkpoints
for checkpoint in $(truthound checkpoint list --format json | jq -r '.[].name'); do
  truthound checkpoint run $checkpoint --strict
done
```

### 3. 문서

체크포인트 문서 생성:

```bash
truthound checkpoint list --format json > docs/checkpoints.json
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류 (구성 파일을 찾을 수 없습니다, 잘못된, 또는 다른 오류) |

## 관련 명령

- [`checkpoint run`](run.md) - 체크포인트 실행
- [`checkpoint validate`](validate.md) - 구성 확인
- [`checkpoint init`](init.md) - 구성 초기화

## 관련 문서

- [CI/CD 통합 가이드](../../guides/ci-cd.md)
