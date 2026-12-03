# 기본 파일 생성 명령

사용자 지정 검증자, 리포터 및 플러그인을 만드는 코드 생성 명령입니다.

## 개요

| 명령 | 설명 | 주요 사용 사례 |
|---------|-------------|------------------|
| [`new validator`](new-validator.md) | 사용자 정의 검증기 만들기 | 검증 논리 |
| [`new reporter`](new-reporter.md) | 사용자 지정 리포터 만들기 | 출력 포맷 |
| [`new plugin`](new-plugin.md) | 플러그인 패키지 만들기 | 확장 기능 개발 |
| [`new list`](new-list.md) | 생성할 수 있는 템플릿 유형 나열 | 발견 |
| [`new templates`](new-templates.md) | 목록 템플릿 | 템플릿 선택 |

## Scaffolding이란 무엇입니까?

템플릿을 사용해 Truthound 확장에 필요한 기본 코드를 생성합니다:

- **검증기** - 사용자 정의 데이터 품질 검사
- **리포터** - 사용자 정의 출력 형식
- **플러그인** - 여러 구성 요소가 있는 패키지형 확장 기능

## 간단한 예제

### 검증기 만들기

```bash
# Basic validator
truthound new validator my_validator

# Pattern validator with regex
truthound new validator email_format --template pattern --pattern "^[a-z@.]+$"

# Range validator
truthound new validator percentage --template range --min 0 --max 100
```

### 보고서 만들기

```bash
# Basic reporter
truthound new reporter my_reporter

# JSON reporter
truthound new reporter json_export --extension .json --content-type application/json
```

### 플러그인 만들기

```bash
# Validator plugin
truthound new plugin my_validators --type validator

# Full plugin with all components
truthound new plugin enterprise --type full
```

### 옵션 발견

```bash
# List available scaffolds
truthound new list --verbose

# List validator templates
truthound new templates validator
```

## 워크플로우

```mermaid
graph LR
    A[new list] --> B[Choose Type]
    B --> C[new templates]
    C --> D[Choose Template]
    D --> E[new validator/reporter/plugin]
    E --> F[Generated Code]
    F --> G[Customize]
    G --> H[Test & Use]
```

## 생성 된 구조

### 검증기

```
my_validator/
├── __init__.py
├── my_validator.py      # Validator implementation
└── tests/
    └── test_my_validator.py
```

### 리포터

```
my_reporter/
├── __init__.py
├── my_reporter.py       # Reporter implementation
└── tests/
    └── test_my_reporter.py
```

### 플러그인

```
my_plugin/
├── pyproject.toml       # Package configuration
├── README.md
├── src/
│   └── my_plugin/
│       ├── __init__.py
│       ├── validators/  # (if type=validator)
│       ├── reporters/   # (if type=reporter)
│       └── hooks/       # (if type=hook)
└── tests/
```

## 일반적인 옵션

| 옵션 | 설명 | 사용 가능 |
|--------|-------------|--------------|
| `--output, -o` | 출력 디렉터리 | 전체 |
| `--author, -a` | 작성자 이름 | 전체 |
| `--description, -d` | 설명 | 전체 |
| `--tests/--no-tests` | 테스트 생성 | 전체 |
| `--docs/--no-docs` | 문서 생성 | 검증기, 리포터 |

## 사용 사례

### 1. 사용자 정의 검증 논리

```bash
# Create validator for business rules
truthound new validator customer_age \
  --template range \
  --min 18 \
  --max 120 \
  --description "Validate customer age range"
```

### 2. 주문 산출 체재

```bash
# Create XML reporter
truthound new reporter xml_export \
  --template full \
  --extension .xml \
  --content-type application/xml
```

### 3. 재사용 가능한 플러그인 패키지

```bash
# Create distributable plugin
truthound new plugin company_validators \
  --type validator \
  --author "Data Team" \
  --min-version 1.0.0
```

### 4. 통합 개발

```bash
# Create datasource connector
truthound new plugin custom_db \
  --type datasource \
  --description "Custom database connector"
```

## 명령 참조

- [new validator](new-validator.md) - 사용자 정의 검증기 만들기
- [new reporter](new-reporter.md) - 사용자 지정 리포터 만들기
- [새 플러그인](new-plugin.md) - 플러그인 패키지 만들기
- [새 목록](new-list.md) - 템플릿 유형 나열
- [새 템플릿](new-templates.md) - 사용 가능한 템플릿 목록

## 관련 문서

- [사용자 정의 검증기 튜토리얼](../../tutorials/custom-validator.md)
- [플러그인 시스템](../../concepts/plugins.md)
- [검증기 가이드](../../guides/validators.md)

생성된 Python 코드와 패키지 메타데이터는 설명·작성자의 따옴표, 역슬래시, 줄바꿈을 보존합니다. 컴포넌트 이름은 import 가능한 식별자여야 하며 Python 예약어를 사용할 수 없습니다. 플러그인 패키지는 Python 3.11 이상이 필요하며 더 낮거나 잘못된 `--python` 버전은 파일 생성 전에 거부합니다. 생성된 테스트와 예제는 현재 Core 계약을 사용합니다.

스캐폴딩은 잘못된 severity, 유한하지 않거나 역전된 범위, 잘못되거나 지원하지 않는 정규식, 잘못된 컬럼 목록 및 템플릿에 맞지 않는 옵션을 파일 생성 전에 거부합니다. Reporter 확장자는 파일명 접미사여야 하며 content type에 제어 문자를 넣을 수 없습니다. 생성된 reporter는 `include_passed=True`와 `max_issues=0`을 적용합니다.
