# truthound plugins unload

로딩된 플러그인을 언로드합니다.

## 명령 구문

```bash
truthound plugins unload <NAME>
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `NAME` | 예 | 불러올 플러그인 이름 |

## 설명

`plugins unload` 명령은 로드된 플러그인을 언로드합니다.

1. **비활성화** 플러그인이 활성화 된 경우
2. **언로드** 메모리
3. **반환** 발견 된 상태

## 상태 전환

```
active → inactive → unloading → discovered
loaded → unloading → discovered
```

## 예제

### 플러그인 언로드

```bash
truthound plugins unload my-validator
```

출력:
```
Unloaded plugin: my-validator
```

### 활성 플러그인 언로드

```bash
# Plugin is currently active
truthound plugins unload my-validator
```

출력:
```
Unloaded plugin: my-validator
```

### 언로드 후 확인

```bash
# Unload the plugin
truthound plugins unload my-validator

# Verify state changed to discovered
truthound plugins list
```

출력:
```
┏━━━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━┓
┃ Name            ┃ Version ┃ Type      ┃ State      ┃
┡━━━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━┩
│ my-validator    │ 0.1.0   │ validator │ discovered │
└─────────────────┴─────────┴───────────┴────────────┘
```

## 사용 사례

### 1. 시험 후에 정리

```bash
# Done testing plugin
truthound plugins unload my-validator
```

### 2. 플러그인 새로 고침 (업데이트)

```bash
# Unload current version
truthound plugins unload my-validator

# Install update
pip install --upgrade truthound-plugin-my-validator

# Reload
truthound plugins load my-validator
```

### 3. 문제 해결

```bash
# Unload problematic plugin
truthound plugins unload buggy-plugin

# Check validation works without it
truthound check data.csv
```

## 오류 처리

### 플러그인을 찾을 수 없거나 오류

```bash
truthound plugins unload unknown-plugin
```

출력:
```
Error unloading plugin: Plugin 'unknown-plugin' not found.
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류 (플러그인을 찾을 수 없습니다, 언로드 실패) |

## 관련 명령

- [`plugins load`](load.md) - 플러그인 불러오기
- [`plugins disable`](disable.md) - 플러그인 사용안함
- [`plugins list`](list.md) - 모든 플러그인 목록

## 관련 문서

- [플러그인 명령 개요](index.md)
- [플러그인 시스템](../../concepts/plugins.md)
