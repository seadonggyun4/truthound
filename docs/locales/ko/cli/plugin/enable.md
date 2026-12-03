# truthound plugins enable

로드된 플러그인을 활성화(활성화)합니다.

## 명령 구문

```bash
truthound plugins enable <NAME>
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `NAME` | 예 | 활성화할 플러그인 이름 |

## 설명

`plugins enable` 명령은 로드된 플러그인을 활성화합니다.

1. 이미로드되지 않은 경우 플러그인이 자동으로 **로드**
2. **활성화** 플러그인 사용
3. **만들기** 그것은 유효성 검사에 사용할 수
4. **변경** 로드/비활성 상태부터 활성 상태까지

## 상태 전환

```
loaded → active
inactive → active
```

## 예제

### 플러그인 활성화

```bash
truthound plugins enable my-validator
```

출력:
```
Enabled plugin: my-validator
```

### 활성화하지 않고 후로드 사용

```bash
# Load without activating
truthound plugins load my-validator --no-activate

# Enable when ready
truthound plugins enable my-validator
```

### 비활성화된 플러그인 다시 활성화

```bash
# Plugin was disabled
truthound plugins enable my-validator
```

출력:
```
Enabled plugin: my-validator
```

### 활성화 후 확인

```bash
# Enable the plugin
truthound plugins enable my-validator

# Verify it's active
truthound plugins list --state active
```

## 사용 사례

### 1. 검사 후에 활성화하십시오

```bash
# Load without activating
truthound plugins load my-validator --no-activate

# Inspect plugin
truthound plugins info my-validator

# Enable if satisfied
truthound plugins enable my-validator
```

### 2. 일시적으로 비활성화된 플러그인 다시 활성화

```bash
# Previously disabled for testing
truthound plugins enable my-validator

# Use in validation
truthound check data.csv --validators my-validator
```

### 3. 선택적 플러그인 활성화

```bash
# Load multiple plugins
truthound plugins load validator-a --no-activate
truthound plugins load validator-b --no-activate
truthound plugins load validator-c --no-activate

# Enable only what's needed
truthound plugins enable validator-a
truthound plugins enable validator-c
```

## 오류 처리

### 플러그인을 찾을 수 없음

```bash
truthound plugins enable unknown-plugin
```

출력:
```
Error enabling plugin: Plugin 'unknown-plugin' not found.
```

> **참고**: 플러그인을 찾았지만 로드되지 않은 경우, `enable` 명령은 활성화하기 전에 자동으로 로드합니다.

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류 (플러그인을 찾을 수 없습니다, 사용 실패) |

## 관련 명령

- [`plugins disable`](disable.md) - 플러그인 사용안함
- [`plugins load`](load.md) - 플러그인 불러오기
- [`plugins list`](list.md) - 모든 플러그인 목록

## 관련 문서

- [플러그인 명령 개요](index.md)
- [플러그인 시스템](../../concepts/plugins.md)
