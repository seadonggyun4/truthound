# truthound new templates

지정한 유형에서 사용할 수 있는 템플릿을 나열합니다.

## 명령 구문

```bash
truthound new templates <SCAFFOLD_TYPE>
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `SCAFFOLD_TYPE` | 예 | 템플릿 유형(검증기, 리포터, 플러그인) |

## 설명

`new templates` 명령은 지정한 유형에서 사용할 수 있는 템플릿을 보여줍니다:

1. **목록** 템플릿 이름과 설명
2. **표시 내용** 템플릿별 기능
3. **도움말** 올바른 템플릿 선택

## 예제

### 검증기 템플릿

```bash
truthound new templates validator
```

출력:
```
Available Templates for 'validator':

  basic       Minimal validator structure
  column      Column-level validator with target column support
  pattern     Regex pattern matching validator
  range       Numeric range validator with min/max bounds
  comparison  Cross-column comparison validator
  composite   Multiple validator combination
  full        All features included (production-ready)
```

### 보고서 템플릿

```bash
truthound new templates reporter
```

출력:
```
Available Templates for 'reporter':

  basic  Minimal reporter structure
  full   All features (filtering, sorting, configuration)
```

### 플러그인 템플릿

```bash
truthound new templates plugin
```

출력:
```
Available Plugin Types:

  validator   Plugin with custom validators
  reporter    Plugin with custom reporters
  hook        Plugin with event hooks
  datasource  Plugin with data source connectors
  action      Plugin with checkpoint actions
  full        Plugin with all components
```

## 템플릿 정보

### 검증기 템플릿

| 템플릿 | 설명 | 권장 용도 |
|----------|-------------|----------|
| `basic` | 최소 구조 | 간단한 검사 |
| `column` | 열 수준 유효성 검사 | 대상 열 유효성 검사 |
| `pattern` | Regex 패턴 매칭 | 형식 유효성 검사 |
| `range` | 숫자 범위 검사 | 범위 검증 |
| `comparison` | 교차 열 비교 | 열 관계 |
| `composite` | 다중 검증기 | 복잡한 규칙 |
| `full` | 모든 기능 | 운영 검증자 |

### 보고서 템플릿

| 템플릿 | 설명 | 권장 용도 |
|----------|-------------|----------|
| `basic` | 최소 구조 | 간단한 출력 |
| `full` | 모든 기능 | 운영용 리포터 |

### 플러그인 종류

| 유형 | 설명 | 구성 요소 |
|------|-------------|------------|
| `validator` | 검증기 플러그인 | 검증기 클래스 |
| `reporter` | 리포터 플러그인 | 리포터 수업 |
| `hook` | 훅 플러그인 | 훅 핸들러 |
| `datasource` | DataSource 플러그인 | DataSource 클래스 |
| `action` | 동작 플러그인 | 액션 클래스 |
| `full` | 전체 플러그인 | 모든 구성 요소 |

## 워크플로우

```bash
# 1. List available scaffolds
truthound new list

# 2. Check available templates for your chosen scaffold type
truthound new templates validator

# 3. Create using a specific template
truthound new validator email_check --template pattern
```

## 사용 사례

### 1. 검증기 템플릿 선택

```bash
# See what validator templates are available
truthound new templates validator

# Choose pattern template for email validation
truthound new validator email_format --template pattern --pattern "^[a-z@.]+$"
```

### 2. Reporter 템플릿 선택

```bash
# See reporter templates
truthound new templates reporter

# Choose full template for production reporter
truthound new reporter detailed_report --template full
```

### 3. 플러그인 종류 선택

```bash
# See plugin types
truthound new templates plugin

# Choose validator type for validator-only plugin
truthound new plugin my_validators --type validator
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류 |
| 2 | 잘못된 발판 형식 |

## 관련 명령

- [`new validator`](new-validator.md) - 사용자 정의 검증기 만들기
- [`new reporter`](new-reporter.md) - 사용자 지정 리포터 만들기
- [`new plugin`](new-plugin.md) - 플러그인 패키지 만들기
- [`new list`](new-list.md) - 템플릿 유형 나열

## 관련 문서

- [스캐폴딩 개요](index.md)
- [사용자 정의 검증기 튜토리얼](../../tutorials/custom-validator.md)
