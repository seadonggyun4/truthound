# truthound plugins list

발견된 모든 플러그인을 나열합니다.

## 명령 구문

```bash
truthound plugins list [OPTIONS]
```

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--type` | `-t` | None | 플러그인 유형별로 필터링(validator/reporter/hook/datasource/action/custom) |
| `--state` | `-s` | None | 필터 상태 (discovered/loading/loaded/active/inactive/error/unloading) |
| `--verbose` | `-v` | `False` | 자세한 정보 보기 (설명, 저자) |
| `--json` | | `False` | JSON 형식으로 출력 |

## 설명

`plugins list` 명령은 발견된 모든 플러그인을 표시합니다.

1. **표시 내용** 플러그인 이름, 버전, 유형 및 상태
2. 플러그인 유형이나 상태에 따라 **필터링**합니다.
3. **표시** 자세한 정보 verbose 모드

## 플러그인 종류

| 유형 | 설명 |
|------|-------------|
| `validator` | 사용자 정의 검증기 플러그인 |
| `reporter` | 사용자 지정 리포터 플러그인 |
| `hook` | 이벤트 훅 플러그인 |
| `datasource` | 데이터 소스 연결 플러그인 |
| `action` | 알림/액션 플러그인 |
| `custom` | 일반용 플러그인 |

## 플러그인 상태

| 상태 | 설명 | 색상 |
|-------|-------------|-------|
| `discovered` | 발견 (로드되지 않음) | 노란색 |
| `loading` | 로드 중 | 청록색 |
| `loaded` | 로드 완료 | 파란색 |
| `active` | 활성화됨 | 녹색 |
| `inactive` | 비활성화됨 | 회색 |
| `error` | 오류 발생 | 빨간색 |
| `unloading` | 불러오는 중 | 노란색 |

## 예제

### 모든 플러그인 목록

```bash
truthound plugins list
```

출력:
```
┏━━━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━┓
┃ Name            ┃ Version ┃ Type      ┃ State      ┃
┡━━━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━┩
│ my-validator    │ 0.1.0   │ validator │ active     │
│ custom-reporter │ 1.0.0   │ reporter  │ loaded     │
│ audit-hook      │ 0.2.0   │ hook      │ discovered │
└─────────────────┴─────────┴───────────┴────────────┘
```

### 유형별 필터

```bash
truthound plugins list --type validator
```

출력:
```
┏━━━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━┓
┃ Name            ┃ Version ┃ Type      ┃ State  ┃
┡━━━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━┩
│ my-validator    │ 0.1.0   │ validator │ active │
│ email-validator │ 0.2.0   │ validator │ loaded │
└─────────────────┴─────────┴───────────┴────────┘
```

### 상태별 필터

```bash
truthound plugins list --state active
```

### 동사 출력

```bash
truthound plugins list --verbose
```

출력:
```
┏━━━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┓
┃ Name            ┃ Version ┃ Type      ┃ State  ┃ Description               ┃ Author   ┃
┡━━━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━┩
│ my-validator    │ 0.1.0   │ validator │ active │ Custom data validators    │ John Doe │
│ custom-reporter │ 1.0.0   │ reporter  │ loaded │ Custom report formats     │ Jane Doe │
└─────────────────┴─────────┴───────────┴────────┴───────────────────────────┴──────────┘
```

### JSON 출력

```bash
truthound plugins list --json
```

출력:
```json
[
  {
    "name": "my-validator",
    "version": "0.1.0",
    "type": "validator",
    "state": "active",
    "description": "Custom data validators",
    "author": "John Doe"
  }
]
```

### 결합된 필터

```bash
truthound plugins list --type validator --state active --verbose
```

## 사용 사례

### 1. 플러그인 상태 확인

```bash
# See all plugins and their states
truthound plugins list

# Check which plugins are active
truthound plugins list --state active
```

### 2. 특정 플러그인 유형 찾기

```bash
# Find all validator plugins
truthound plugins list --type validator

# Find all reporter plugins
truthound plugins list --type reporter
```

### 3. 플러그인 목록 내보내기

```bash
# Export to JSON for automation
truthound plugins list --json > plugins.json
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류 |

## 관련 명령

- [`plugins info`](info.md) - 플러그인 세부 정보 표시
- [`plugins load`](load.md) - 플러그인 불러오기
- [`plugins enable`](enable.md) - 플러그인 활성화

## 관련 문서

- [플러그인 명령 개요](index.md)
- [플러그인 시스템](../../concepts/plugins.md)
