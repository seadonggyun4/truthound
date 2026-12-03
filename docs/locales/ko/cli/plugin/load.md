# truthound plugins load

발견된 플러그인을 불러옵니다.

## 명령 구문

```bash
truthound plugins load <NAME> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `NAME` | 예 | 불러올 플러그인 이름 |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--activate/--no-activate` | | `--activate` | 불러오는 후 활성화 |

## 설명

`plugins load` 명령은 발견된 플러그인을 로드합니다:

1. **로드** 플러그인 메모리로
2. **활성화** 플러그인 기본 설정
3. **검사** 의존성과 호환성

## 상태 전환

```
discovered → loading → loaded → active
```

`--no-activate`의 경우:
```
discovered → loading → loaded
```

## 예제

### 불러오고 활성화 (기본값)

```bash
truthound plugins load my-validator
```

출력:
```
Loaded plugin: my-validator v0.1.0
Plugin is now active.
```

### 활성화하지 않고 로드

```bash
truthound plugins load my-validator --no-activate
```

출력:
```
Loaded plugin: my-validator v0.1.0
```

### 로드 후 확인

```bash
# Load the plugin
truthound plugins load my-validator

# Verify it's active
truthound plugins list --state active
```

## 사용 사례

### 1. 테스트용 로드 플러그인

```bash
# Load plugin
truthound plugins load my-validator

# Test with validation
truthound check data.csv --validators my-validator
```

### 2. 활성화 없는 짐

```bash
# Load but don't activate yet
truthound plugins load my-validator --no-activate

# Inspect the loaded plugin
truthound plugins info my-validator

# Activate when ready
truthound plugins enable my-validator
```

### 3. 여러 플러그인 불러오기

```bash
# Load several plugins
truthound plugins load validator-a
truthound plugins load validator-b
truthound plugins load custom-reporter
```

## 오류 처리

### 플러그인을 찾을 수 없음

```bash
truthound plugins load unknown-plugin
```

출력:
```
Error: Plugin 'unknown-plugin' not found.
```

### 의존성 오류

```bash
truthound plugins load my-validator
```

출력:
```
Error: Plugin 'my-validator' requires 'pandas>=2.0' which is not installed.
```

### 호환성 오류

```bash
truthound plugins load my-validator
```

출력:
```
Error: Plugin 'my-validator' requires Truthound >=2.0.0 (current: 1.0.0).
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 플러그인을 찾을 수 없음 |
| 2 | 로드 오류 (의존성, 호환성) |

## 관련 명령

- [`plugins list`](list.md) - 모든 플러그인 목록
- [`plugins unload`](unload.md) - 플러그인 언로드
- [`plugins enable`](enable.md) - 플러그인 활성화

## 관련 문서

- [플러그인 명령 개요](index.md)
- [플러그인 시스템](../../concepts/plugins.md)
