# truthound new plugin

Truthound 플러그인 패키지를 만들 boilerplate 코드입니다.

## 명령 구문

```bash
truthound new plugin <name> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `name` | 예 | 플러그인 이름 (snake_case) |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--output` | `-o` | `.` | 출력 디렉터리 |
| `--type` | `-t` | `validator` | 플러그인 종류 |
| `--author` | `-a` | None | 작성자 이름 |
| `--description` | `-d` | None | 플러그인 설명 |
| `--tests/--no-tests` | | `--tests` | 테스트 코드 생성 |
| `--install/--no-install` | `-i` | `--no-install` | 생성 후 플러그인 자동 설치 |
| `--min-version` | | `3.0.0` | 최소 Truthound 버전 (현재 Truthound 릴리스로 기본값) |
| `--python` | | `3.11` | 최소 Python 버전 |

## 설명

`new plugin` 명령은 완전한 플러그인 패키지를 생성합니다.

1. **생성** 패키지 구조, `pyproject.toml`
2. 유형에 맞는 **생성** 구성요소 템플릿
3. **설정** 시험 및 서류
4. **설정** 자동 발견을위한 진입 점
5. 편집 가능한 모드에서 **설치** 플러그인 (`--install` 플래그)

## 플러그인 종류

| 유형 | 설명 | 구성 요소 |
|------|-------------|------------|
| `validator` | 사용자 정의 검증기 | 검증기 클래스 |
| `reporter` | 사용자 정의 리포터 | 리포터 수업 |
| `hook` | 이벤트 훅 | 훅 핸들러 |
| `datasource` | 데이터 소스 커넥터 | DataSource 클래스 |
| `action` | 체크포인트 동작 | 액션 클래스 |
| `full` | 모든 구성 요소 | 모든 |

## 예제

### 빠른 시작 (권장)

하나의 명령으로 플러그인을 만들고 설치합니다.

```bash
# Create and immediately install
truthound new plugin my_validators --install

# Short form
truthound new plugin my_validators -i
```

출력:
```
Creating plugin 'my_validators'...

Successfully generated 6 files:
  ./truthound-plugin-my_validators/pyproject.toml
  ./truthound-plugin-my_validators/README.md
  ./truthound-plugin-my_validators/my_validators/__init__.py
  ./truthound-plugin-my_validators/my_validators/plugin.py
  ./truthound-plugin-my_validators/tests/__init__.py
  ./truthound-plugin-my_validators/tests/test_plugin.py

Installing plugin from ./truthound-plugin-my_validators...
✓ Plugin installed successfully!

Next steps:
  1. Edit ./truthound-plugin-my_validators/my_validators/plugin.py to implement your plugin
  2. truthound plugins list
```

### 검증기 플러그인

```bash
truthound new plugin my_validators --type validator
```

생성 된 구조:
```
truthound-plugin-my_validators/
├── pyproject.toml
├── README.md
├── my_validators/
│   ├── __init__.py
│   └── validators/
│       ├── __init__.py
│       └── sample_validator.py
└── tests/
    └── test_plugin.py
```

생성 된 `pyproject.toml`:
```toml
[project]
name = "truthound-my-validators"
version = "0.1.0"
description = "Custom validators for Truthound"
requires-python = ">=3.11"
dependencies = [
    "truthound>=3.0.0",
]
classifiers = [
    "Development Status :: 5 - Production/Stable",
]

[project.entry-points."truthound.plugins"]
my_validators = "my_validators:MyValidatorsPlugin"

[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"
```

### 리포터 플러그인

```bash
truthound new plugin custom_reports --type reporter
```

생성 된 구조:
```
custom_reports/
├── pyproject.toml
├── README.md
├── src/
│   └── custom_reports/
│       ├── __init__.py
│       └── reporters/
│           ├── __init__.py
│           └── sample_reporter.py
└── tests/
    └── test_reporters.py
```

### 훅 플러그인

```bash
truthound new plugin my_hooks --type hook
```

생성 된 구조:
```
my_hooks/
├── pyproject.toml
├── README.md
├── src/
│   └── my_hooks/
│       ├── __init__.py
│       └── hooks/
│           ├── __init__.py
│           └── sample_hook.py
└── tests/
    └── test_hooks.py
```

생성 된 후크 코드 :
```python
from truthound.plugins.hooks import HookRegistry, HookType

@HookRegistry.register(HookType.PRE_VALIDATION)
def pre_validation_hook(context):
    """Called before validation starts."""
    print(f"Starting validation on {context.file_path}")

@HookRegistry.register(HookType.POST_VALIDATION)
def post_validation_hook(context, report):
    """Called after validation completes."""
    print(f"Validation complete: {len(report.issues)} issues found")
```

### DataSource 플러그인

```bash
truthound new plugin custom_db --type datasource --description "Custom database connector"
```

생성된 데이터소스는 `BaseDataSource`를 확장하며 네이티브 `schema`,
`to_polars_lazyframe`, `get_execution_engine`, `sample`, 연결 및 컨텍스트 관리
포트를 제공합니다. 실제 공급자를 사용하기 전에 `schema`와 `read`를 구현해야
합니다. 생성된 자리표시자는 `NotImplementedError`를 발생시킵니다.

### 동작 플러그인

```bash
truthound new plugin my_actions --type action
```

생성된 액션은 `BaseAction`과 `ActionConfig` 하위 클래스를 사용합니다.
`_execute(checkpoint_result)`를 구현하여 네이티브 `ActionResult`를 반환해야
합니다. 자리표시자의 `NotImplementedError`는 네이티브 실행에서 오류 결과로
기록됩니다. 플러그인은 관리자 capability 포트에 액션 클래스를 등록하며 setup
자체는 외부 액션을 수행하지 않습니다.

### 전체 플러그인

```bash
truthound new plugin enterprise \
  --type full \
  --author "Company Inc." \
  --description "Enterprise validation suite" \
  --install
```

생성된 구조:
```text
enterprise/
├── pyproject.toml
├── README.md
├── enterprise/
│   ├── __init__.py
│   └── plugin.py
└── tests/
    ├── __init__.py
    └── test_plugin.py
```

### 버전 요구 사항

```bash
truthound new plugin my_plugin --min-version 1.0.0 --python 3.11
```

생성 된 `pyproject.toml`:
```toml
[project]
requires-python = ">=3.11"
dependencies = [
    "truthound>=1.0.0",
]
```

### 사용자 정의 출력 디렉터리

```bash
truthound new plugin my_plugin -o ./plugins/
```

`./plugins/my_plugin/` 디렉토리에 플러그인을 만듭니다.

## 플러그인 유형 비교

| 유형 | 검증기 | 리포터 | 훅 | DataSources | 동작 |
|------|------------|-----------|-------|-------------|---------|
| 검증기 | 예 | - | - | - | - |
| 리포터 | - | 예 | - | - | - |
| hook | - | - | 예 | - | - |
| datasource | - | - | - | 예 | - |
| action | - | - | - | - | 예 |
| full | 예 | 예 | 예 | 예 | 예 |

## 엔트리 포인트

플러그인은 자동 검색을 위해 진입점을 사용합니다:

```toml
# Validators
[project.entry-points."truthound.validators"]
my_validators = "my_plugin.validators:register"

# Reporters
[project.entry-points."truthound.reporters"]
my_reporters = "my_plugin.reporters:register"

# Hooks
[project.entry-points."truthound.hooks"]
my_hooks = "my_plugin.hooks:register"

# DataSources
[project.entry-points."truthound.datasources"]
my_datasources = "my_plugin.datasources:register"

# Actions
[project.entry-points."truthound.actions"]
my_actions = "my_plugin.actions:register"
```

## 사용 사례

### 1. 회사별 검증자

```bash
truthound new plugin company_validators \
  --type validator \
  --author "Data Team" \
  --min-version 1.0.0
```

### 2. 사용자 지정 출력 형식

```bash
truthound new plugin custom_formats \
  --type reporter \
  --description "Company-specific report formats"
```

### 3. 통합 훅

```bash
truthound new plugin ci_integration \
  --type hook \
  --description "CI/CD pipeline integration hooks"
```

### 4. 사용자 지정 데이터 소스

```bash
truthound new plugin internal_db \
  --type datasource \
  --description "Internal database connectors"
```

### 5. 알림 동작

```bash
truthound new plugin notifications \
  --type action \
  --description "Custom notification channels"
```

## 플러그인 설치

### 옵션 1 : 자동 설치 (권장)

`--install` 플래그를 사용하여 생성 후 자동으로 설치:

```bash
truthound new plugin my_plugin --install
```

이것은 플러그인 파일을 만든 후에 자동으로 `pip install -e .`을 실행합니다.

### 선택권 2: 수동 설치

`--install`을 사용하지 않았다면, 수동으로 설치하세요:

```bash
cd truthound-plugin-my_plugin
pip install -e .
```

### 설치 확인

```bash
truthound plugins list
```

### 빌드 및 게시

```bash
cd truthound-plugin-my_plugin
pip install build
python -m build
pip install dist/*.whl

# Publish to PyPI
pip install twine
twine upload dist/*
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 생성 오류 |
| 2 | 유효하지 않은 인자 |

## 관련 명령

- [`new validator`](new-validator.md) - 단일 검증자 만들기
- [`new reporter`](new-reporter.md) - 단일 리포터 만들기
- [`new list`](new-list.md) - 템플릿 유형 나열

## 관련 문서

- [스캐폴딩 개요](index.md)
- [플러그인 시스템](../../concepts/plugins.md)
