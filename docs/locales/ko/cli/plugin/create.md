# truthound plugins create

새 플러그인 템플릿을 만듭니다.

## 명령 구문

```bash
truthound plugins create <NAME> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `NAME` | 예 | 플러그인 이름 (문자, 숫자, 하이픈, 밑줄 소문자부터 시작해야 함) |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--output` | `-o` | `.` | 출력 디렉터리 |
| `--type` | `-t` | `validator` | 플러그인 유형 (검증자, 리포터, 훅, 또는 사용자 정의에 대한 다른 값) |
| `--author` | | None | 작성자 이름 |

## 설명

`plugins create` 명령은 새로운 플러그인 템플릿을 생성합니다:

1. **생성** 패키지 구조, `pyproject.toml`
2. **생성** 플러그인 구현 파일
3. **설정** 자동 발견을위한 진입 점
4. **생성** README 설명서

## 플러그인 종류

| 유형 | 설명 | 생성된 코드 |
|------|-------------|----------------|
| `validator` | 사용자 정의 검증기 플러그인 | 검증자 클래스 |
| `reporter` | 사용자 지정 리포터 플러그인 | 리포터 클래스 |
| `hook` | 이벤트 훅 플러그인 | 훅 기능 |
| `custom` | 일반 목적 플러그인 | 기본 플러그인 클래스 |

## 예제

### 검증기 플러그인 생성

```bash
truthound plugins create my-validator
```

생성 된 구조:
```
truthound-plugin-my-validator/
├── my_validator/
│   ├── __init__.py
│   └── plugin.py
├── pyproject.toml
└── README.md
```

### 리포터 플러그인 만들기

```bash
truthound plugins create my-reporter --type reporter
```

### Hook 플러그인 생성

```bash
truthound plugins create audit-hook --type hook
```

### 작성자 정보

```bash
truthound plugins create my-validator --author "John Doe"
```

### 사용자 정의 출력 디렉터리

```bash
truthound plugins create my-validator --output ./plugins
```

`./plugins/truthound-plugin-my-validator/`에서 생성됩니다.

## 생성된 파일

### pyproject.toml

```toml
[project]
name = "truthound-plugin-my-validator"
version = "0.1.0"
description = "Custom validator plugin for Truthound"
requires-python = ">=3.10"
dependencies = [
    "truthound>=3.0.0",
]
classifiers = [
    "Development Status :: 5 - Production/Stable",
]

[project.entry-points."truthound.plugins"]
my-validator = "my_validator.plugin:MyValidatorPlugin"

[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"
```

### 검증기 플러그인 (plugin.py)

```python
from truthound.plugins import Plugin, PluginType
from truthound.validators.base import Validator
from truthound.validators.report import ValidationIssue

class MyValidatorPlugin(Plugin):
    """Custom validator plugin."""

    name = "my-validator"
    version = "0.1.0"
    type = PluginType.VALIDATOR

    def get_validators(self):
        return [MyValidator()]

class MyValidator(Validator):
    """Custom validator implementation."""

    name = "my_validator"
    severity = "MEDIUM"

    def validate(self, df, columns=None):
        issues = []
        # Add validation logic here
        return issues
```

### 리포터 플러그인 (plugin.py)

```python
from truthound.plugins import Plugin, PluginType
from truthound.reporters.base import Reporter

class MyReporterPlugin(Plugin):
    """Custom reporter plugin."""

    name = "my-reporter"
    version = "0.1.0"
    type = PluginType.REPORTER

    def get_reporters(self):
        return [MyReporter()]

class MyReporter(Reporter):
    """Custom reporter implementation."""

    name = "my_reporter"
    extension = ".txt"
    content_type = "text/plain"

    def render(self, report):
        # Add rendering logic here
        return str(report)
```

### 훅 플러그인 (plugin.py)

```python
from truthound.plugins import Plugin, PluginType
from truthound.plugins.hooks import HookType

class AuditHookPlugin(Plugin):
    """Event hook plugin."""

    name = "audit-hook"
    version = "0.1.0"
    type = PluginType.HOOK

    def get_hooks(self):
        return {
            HookType.BEFORE_VALIDATION.value: self.on_validation_start,
            HookType.AFTER_VALIDATION.value: self.on_validation_complete,
        }

    def on_validation_start(self, context):
        """Called before validation starts."""
        print(f"Starting validation on {context.file_path}")

    def on_validation_complete(self, context, report):
        """Called after validation completes."""
        print(f"Validation complete: {len(report.issues)} issues found")
```

## 개발 워크플로우

```bash
# 1. Create plugin template
truthound plugins create my-validator --type validator

# 2. Navigate to plugin directory
cd truthound-plugin-my-validator

# 3. Edit plugin implementation
# Edit my_validator/plugin.py

# 4. Install in development mode
pip install -e .

# 5. Verify plugin is discovered
truthound plugins list

# 6. Load and test
truthound plugins load my-validator
truthound check data.csv --validators my-validator

# 7. Build for distribution
pip install build
python -m build

# 8. Publish (optional)
pip install twine
twine upload dist/*
```

## 사용 사례

### 1. 회사별 검증자

```bash
truthound plugins create company-validators \
  --type validator \
  --author "Data Team"
```

### 2. 사용자 지정 보고서 형식

```bash
truthound plugins create slack-reporter \
  --type reporter \
  --author "DevOps Team"
```

### 3. 감사 로깅 후크

```bash
truthound plugins create compliance-audit \
  --type hook \
  --author "Compliance Team"
```

### 4. 다목적 플러그인

```bash
truthound plugins create enterprise-suite \
  --type custom \
  --author "Enterprise Team"
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 잘못된 플러그인 이름 (소문자로 시작해야합니다, 소문자 포함, 숫자, 하이픈, 밑줄) |

## 관련 명령

- [`plugins list`](list.md) - 플러그인 목록
- [`plugins load`](load.md) - 플러그인 불러오기
- [`new plugin`](../scaffolding/new-plugin.md) - 기본 파일을 생성하는 대체 명령

## 관련 문서

- [플러그인 명령 개요](index.md)
- [플러그인 시스템](../../concepts/plugins.md)
- [기본 파일 생성 명령](../scaffolding/index.md)

생성된 reporter 플러그인은 표준 `ValidationRunResult`와 공유 Core 표시 포트를 사용하며 통과한 검사도 선택적으로 표시합니다. 작성자 이름은 Python·TOML 문자열로 안전하게 인코딩합니다. 패키지는 Python 3.11 이상이 필요합니다. 생성 대상 파일이나 심볼릭 링크가 이미 있으면 쓰기 전에 거부하여 기존 사용자 코드를 보존합니다. 개별 파일 쓰기는 원자적이며 전체 파일 묶음의 단일 트랜잭션은 아닙니다.
