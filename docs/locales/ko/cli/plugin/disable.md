# truthound plugins disable

활성 플러그인을 비활성화(비활성화)합니다.

## 명령 구문

```bash
truthound plugins disable <NAME>
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `NAME` | 예 | 비활성화할 플러그인 이름 |

## 설명

`plugins disable` 명령은 활성 플러그인을 비활성화합니다.

1. **비활성화** 플러그인
2. **유지** 로드되었지만 비활성
3. **보존** 다시 활성화 구성

## 상태 전환

```
active → inactive
```

## 예제

### 플러그인 비활성화

```bash
truthound plugins disable my-validator
```

출력:
```
Disabled plugin: my-validator
```

### 사용 안 함 후 확인

```bash
# Disable the plugin
truthound plugins disable my-validator

# Verify state changed
truthound plugins list
```

출력:
```
┏━━━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━┓
┃ Name            ┃ Version ┃ Type      ┃ State    ┃
┡━━━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━┩
│ my-validator    │ 0.1.0   │ validator │ inactive │
└─────────────────┴─────────┴───────────┴──────────┘
```

### 비활성화 및 다시 활성화

```bash
# Disable temporarily
truthound plugins disable my-validator

# Re-enable when needed
truthound plugins enable my-validator
```

## 사용 사례

### 1. 임시 비활성화

```bash
# Disable for testing without the plugin
truthound plugins disable my-validator

# Run validation without the plugin
truthound check data.csv

# Re-enable when done
truthound plugins enable my-validator
```

### 2. 문제 해결

```bash
# Disable suspected problematic plugin
truthound plugins disable buggy-plugin

# Check if issue persists
truthound check data.csv

# If issue resolved, plugin was the cause
```

### 3. 선택적 검증

```bash
# Disable plugins not needed for this run
truthound plugins disable extra-validator

# Run validation with fewer plugins
truthound check data.csv

# Re-enable after
truthound plugins enable extra-validator
```

### 4. A/B 테스트

```bash
# Test with plugin
truthound check data.csv --output with-plugin.json

# Disable plugin
truthound plugins disable my-validator

# Test without plugin
truthound check data.csv --output without-plugin.json

# Compare results
```

## 오류 처리

### 플러그인을 찾을 수 없거나 오류

```bash
truthound plugins disable unknown-plugin
```

출력:
```
Error disabling plugin: Plugin 'unknown-plugin' not found.
```

## Unload와의 차이점

| 작업 | disable | unload |
|--------|---------|--------|
| 상태 이후 | inactive | discovered |
| 메모리에 로드됨 | 예 | 아니요 |
| 빠른 재 활성화 | 예 | 아니다 (짐을 요구합니다) |
| 사용 사례 | 임시 | 청소 |

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류 (플러그인을 찾을 수 없습니다, 비활성화 실패) |

## 관련 명령

- [`plugins enable`](enable.md) - 플러그인 활성화
- [`plugins unload`](unload.md) - 플러그인 언로드
- [`plugins list`](list.md) - 모든 플러그인 목록

## 관련 문서

- [플러그인 명령 개요](index.md)
- [플러그인 시스템](../../concepts/plugins.md)
