# CI/CD 리포터

Truthound은 주요 CI/CD 플랫폼에 최적화된 리포터를 제공합니다.

CI 리포터들은 여전히 Truthound 3.0에 사용되는 `ValidationRunResult` 계약에서 시작합니다. 내부적으로는 공유 `RunPresentation`를 구축하고 `LegacyValidationResultView` 호환성 프로젝션을 포맷하므로 공급자별 이미터가 평평한 행과 요약 도우미를 계속 사용할 수 있습니다.

이 분할은 의도적입니다 :

- 외부 호출자 입력: `ValidationRunResult`
- 공유 렌더링 프로젝션: `RunPresentation`
- CI 서식 레이어 : `LegacyValidationResultView`

일반 JSON, Markdown 또는 HTML 아티팩트만 필요한 경우 CI 제품군 대신 기본 제공 유효성 검사 리포터를 사용하십시오.

## 지원되는 플랫폼

| 플랫폼 | 리포터 | 주요 특징 |
|----------|----------|--------------|
| GitHub 액션 | `GitHubActionsReporter` | 주석, 단계 요약, 출력 변수 |
| GitLab CI는이 | `GitLabCIReporter` | 코드 품질 JSON, JUnit XML, 접을 수 있는 섹션 |
| 젠킨스 | `JenkinsReporter` | JUnit XML, 경고 - ng JSON 파일 |
| Azure DevOps은 다음을 | `AzureDevOpsReporter` | VSO 명령, 변수, 작업 결과 |
| CircleCI | `CircleCIReporter` | 테스트 메타데이터 및 산출물 |
| Bitbucket 파이프라인 | `BitbucketPipelinesReporter` | 보고서, 주석 |

## 자동 감지

CI 플랫폼을 자동으로 감지하고 적절한 리포터를 생성합니다.

```python
from truthound.reporters.ci import get_ci_reporter, detect_ci_platform

# Auto-detect
platform = detect_ci_platform()
reporter = get_ci_reporter()  # Reporter for detected platform

# Explicit specification
reporter = get_ci_reporter("github")
reporter = get_ci_reporter("gitlab")
reporter = get_ci_reporter("jenkins")
```

### 환경 정보 검색

```python
from truthound.reporters.ci import get_ci_environment

env = get_ci_environment()
print(f"Platform: {env.platform}")
print(f"Is PR: {env.is_pr}")
print(f"Branch: {env.branch}")
print(f"Commit: {env.commit}")
print(f"Build ID: {env.build_id}")
print(f"Build URL: {env.build_url}")
```

---

## GitHub 액션

### 기본 사용법

```python
from truthound.reporters.ci import GitHubActionsReporter

reporter = GitHubActionsReporter()
exit_code = reporter.report_to_ci(run_result)
```

### 설정 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `step_summary` | `bool` | `True` | GITHUB_STEP_SUMMARY 파일에 요약 쓰기 |
| `use_groups` | `bool` | `True` | `::group::` 명령 사용 |
| `emoji_enabled` | `bool` | `True` | 이모티콘 포함 |
| `set_output` | `bool` | `False` | 워크플로 출력 변수 설정 |
| `output_name` | `str` | `"validation_result"` | 출력 변수 이름 접두사 |

### 워크플로 예제

```yaml
# .github/workflows/validate.yml
name: Data Validation
on: [push, pull_request]

jobs:
  validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Install dependencies
        run: pip install truthound

      - name: Run validation
        run: |
          python -c "
          import truthound as th
          from truthound.reporters.ci import GitHubActionsReporter

          result = th.check('data/*.csv')
          reporter = GitHubActionsReporter(set_output=True)
          exit_code = reporter.report_to_ci(result)
          exit(exit_code)
          "

      # Use output variables (when set_output=True)
      - name: Use output
        if: always()
        run: |
          echo "Success: ${{ steps.validate.outputs.validation_result_success }}"
          echo "Issues: ${{ steps.validate.outputs.validation_result_issues }}"
```

### 출력 형식

**주석** (코드 코멘트):
```
::error file=data.csv,line=10,title=NullValidator::Found 5 null values (5 occurrences)
::warning file=data.csv,line=20,title=RangeValidator::3 values out of range
```

**단계 요약** (작업 요약에 표시):
```markdown
## ✅ Truthound Validation Report

### Summary

| Metric | Value |
|--------|-------|
| **Status** | PASSED |
| **Data Asset** | `customer_data.csv` |
| **Total Validators** | 10 |
...
```

---

## GitLab CI는이

### 기본 사용법

```python
from truthound.reporters.ci import GitLabCIReporter

reporter = GitLabCIReporter(
    code_quality_path="gl-code-quality-report.json",
    output_format="both"  # code_quality + junit
)
exit_code = reporter.report_to_ci(run_result)
```

### 설정 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `code_quality_path` | `str` | `"gl-code-quality-report.json"` | 코드 품질 보고서 경로 |
| `junit_path` | `str` | `"gl-junit-report.xml"` | JUnit 보고서 경로 |
| `output_format` | `str` | `"code_quality"` | `"code_quality"`, `"junit"`, `"both"` |
| `include_fingerprint` | `bool` | `True` | 중복 제거를 위한 지문 포함 |
| `collapse_sections` | `bool` | `True` | 접을 수 있는 섹션 사용 |

### .gitlab-ci.yml 예제

```yaml
validate:
  stage: test
  script:
    - pip install truthound
    - python -c "
        import truthound as th
        from truthound.reporters.ci import GitLabCIReporter

        result = th.check('data/')
        reporter = GitLabCIReporter(output_format='both')
        exit_code = reporter.report_to_ci(result)
        exit(exit_code)
      "
  artifacts:
    reports:
      codequality: gl-code-quality-report.json
      junit: gl-junit-report.xml
    when: always
```

### 코드 품질 보고서 형식

```json
[
  {
    "description": "Found 5 null values",
    "check_name": "NullValidator",
    "severity": "critical",
    "categories": ["Data Quality"],
    "location": {
      "path": "data.csv",
      "lines": { "begin": 1 }
    },
    "fingerprint": "abc123def456..."
  }
]
```

---

## 젠킨스

### 기본 사용법

```python
from truthound.reporters.ci import JenkinsReporter

reporter = JenkinsReporter(
    junit_path="junit-report.xml",
    output_format="junit"
)
exit_code = reporter.report_to_ci(run_result)
```

### 설정 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `junit_path` | `str` | `"junit-report.xml"` | JUnit XML 경로 |
| `warnings_path` | `str` | `"warnings-report.json"` | warnings-ng JSON 경로로 이동 |
| `output_format` | `str` | `"junit"` | `"junit"`, `"warnings"`, `"both"` |
| `testsuite_name` | `str` | `"Truthound Validation"` | 테스트 스위트 이름 |
| `include_stdout` | `bool` | `True` | 시스템 아웃 포함 |
| `use_pipeline_steps` | `bool` | `True` | 파이프라인 단계 주석 사용 |

### Jenkins파일 예제

```groovy
pipeline {
    agent any

    stages {
        stage('Validate') {
            steps {
                sh '''
                    pip install truthound
                    python -c "
import truthound as th
from truthound.reporters.ci import JenkinsReporter

result = th.check('data/')
reporter = JenkinsReporter(output_format='junit')
exit_code = reporter.report_to_ci(result)
exit(exit_code)
"
                '''
            }
            post {
                always {
                    junit 'junit-report.xml'
                }
            }
        }
    }
}
```

### JUnit XML 출력

```xml
<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="Truthound Validation Results" tests="10" failures="2" errors="0">
  <testsuite name="Truthound Validation" tests="10" failures="2" timestamp="2024-01-15T10:30:45">
    <properties>
      <property name="data_asset" value="customer_data.csv"/>
      <property name="run_id" value="abc123"/>
    </properties>
    <testcase classname="truthound.email" name="NullValidator" time="0.001">
      <failure type="null_values" message="Found 5 null values">
        Validator: NullValidator
        Severity: critical
        Issue Count: 5
      </failure>
    </testcase>
  </testsuite>
</testsuites>
```

---

## Azure DevOps은 다음을

### 기본 사용법

```python
from truthound.reporters.ci import AzureDevOpsReporter

reporter = AzureDevOpsReporter(
    variable_prefix="TRUTHOUND",
    upload_summary=True
)
exit_code = reporter.report_to_ci(run_result)
```

### 설정 옵션

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `set_variable` | `bool` | `True` | 파이프라인 변수 설정 |
| `variable_prefix` | `str` | `"TRUTHOUND"` | 변수 이름 접두사 |
| `upload_summary` | `bool` | `True` | 마크다운 요약 업로드 |
| `summary_path` | `str` | `"truthound-summary.md"` | 요약 파일 경로 |
| `use_task_commands` | `bool` | `True` | task.complete 명령 사용 |
| `timeline_records` | `bool` | `False` | 타임라인 레코드 만들기 |

### azure-pipelines.yml 예제

```yaml
trigger:
  - main

pool:
  vmImage: 'ubuntu-latest'

steps:
  - task: UsePythonVersion@0
    inputs:
      versionSpec: '3.11'

  - script: |
      pip install truthound
      python -c "
      import truthound as th
      from truthound.reporters.ci import AzureDevOpsReporter

      result = th.check('data/')
      reporter = AzureDevOpsReporter()
      exit_code = reporter.report_to_ci(result)
      exit(exit_code)
      "
    displayName: 'Run validation'

  # Use set variables
  - script: |
      echo "Success: $(TRUTHOUND_SUCCESS)"
      echo "Total Issues: $(TRUTHOUND_TOTAL_ISSUES)"
    condition: always()
    displayName: 'Check results'
```

### VSO 명령 출력

```
##vso[task.logissue type=error;sourcepath=data.csv;linenumber=10;code=NullValidator]Found 5 null values
##vso[task.setvariable variable=TRUTHOUND_SUCCESS;isOutput=true;]false
##vso[task.setvariable variable=TRUTHOUND_TOTAL_ISSUES;isOutput=true;]5
##vso[task.uploadsummary]truthound-summary.md
##vso[task.complete result=Failed;]Validation failed with critical issues
```

---

## CircleCI

### 기본 사용법

```python
from truthound.reporters.ci import CircleCIReporter

reporter = CircleCIReporter()
exit_code = reporter.report_to_ci(run_result)
```

### config.yml 예

```yaml
version: 2.1

jobs:
  validate:
    docker:
      - image: cimg/python:3.11
    steps:
      - checkout
      - run:
          name: Install dependencies
          command: pip install truthound
      - run:
          name: Run validation
          command: |
            python -c "
            import truthound as th
            from truthound.reporters.ci import CircleCIReporter

            result = th.check('data/')
            reporter = CircleCIReporter()
            exit_code = reporter.report_to_ci(result)
            exit(exit_code)
            "
      - store_test_results:
          path: test-results
```

---

## Bitbucket 파이프라인

### 기본 사용법

```python
from truthound.reporters.ci import BitbucketPipelinesReporter

reporter = BitbucketPipelinesReporter()
exit_code = reporter.report_to_ci(run_result)
```

### bitbucket-pipelines.yml 예제

```yaml
pipelines:
  default:
    - step:
        name: Validate data
        script:
          - pip install truthound
          - python -c "
              import truthound as th
              from truthound.reporters.ci import BitbucketPipelinesReporter

              result = th.check('data/')
              reporter = BitbucketPipelinesReporter()
              exit_code = reporter.report_to_ci(result)
              exit(exit_code)
            "
```

---

## 공통 설정 (CIReporterConfig)

모든 CI 리포터는 `CIReporterConfig` 기반 설정을 공유합니다:

| 옵션 | 유형 | 기본값 | 설명 |
|--------|------|---------|-------------|
| `fail_on_error` | `bool` | `True` | 오류 발생 시 0이 아닌 종료 코드 반환 |
| `fail_on_warning` | `bool` | `False` | 경고 발생 시 0이 아닌 종료 코드 반환 |
| `annotations_enabled` | `bool` | `True` | 코드 주석 생성 |
| `summary_enabled` | `bool` | `True` | 요약 보고서 생성 |
| `max_annotations` | `int` | `50` | 최대 주석 수 |
| `group_by_file` | `bool` | `True` | 파일에 의한 그룹 주석 |
| `include_passed` | `bool` | `False` | 전달된 항목 포함 |
| `artifact_path` | `str \| None` | `None` | 아티팩트 경로 |
| `custom_properties` | `dict` | `{}` | 플랫폼별 사용자 정의 속성 |

---

## 주석 시스템

### AnnotationLevel

유효성을 CI 플랫폼 주석 수준으로 변환합니다.

```python
from truthound.reporters.ci import AnnotationLevel

# Severity → Level conversion
level = AnnotationLevel.from_severity("critical")  # ERROR
level = AnnotationLevel.from_severity("high")      # ERROR
level = AnnotationLevel.from_severity("medium")    # WARNING
level = AnnotationLevel.from_severity("low")       # NOTICE
```

| 심각도 | 주석 수준 |
|----------|------------------|
| `critical`, `high` | `ERROR` |
| `medium` | `WARNING` |
| `low` | `NOTICE` |
| 기타 | `INFO` |

### CIAnnotation

플랫폼 독립적인 주석 표현:

```python
from truthound.reporters.ci import CIAnnotation, AnnotationLevel

annotation = CIAnnotation(
    message="Found 5 null values",
    level=AnnotationLevel.ERROR,
    file="data.csv",
    line=10,
    column=5,
    title="NullValidator",
    validator_name="NullValidator",
    raw_severity="critical"
)
```

---

## 사용자 정의 CI 리포터 등록

```python
from truthound.reporters.ci import BaseCIReporter, register_ci_reporter, CIPlatform

@register_ci_reporter("my_ci")
class MyCIReporter(BaseCIReporter):
    platform = CIPlatform.GENERIC
    name = "my_ci"

    def format_annotation(self, annotation):
        return f"[{annotation.level.value}] {annotation.message}"

    def format_summary(self, result):
        return f"Validation: {result.status.value}"

# Usage
reporter = get_ci_reporter("my_ci")
```

## API 레퍼런스

### BaseCIReporter

```python
class BaseCIReporter(ValidationReporter[CIReporterConfig]):
    """Base class for CI reporters."""

    platform: CIPlatform = CIPlatform.GENERIC
    supports_annotations: bool = True
    supports_summary: bool = True
    max_annotations_limit: int = 50

    @abstractmethod
    def format_annotation(self, annotation: CIAnnotation) -> str:
        """Platform-specific annotation format."""
        ...

    @abstractmethod
    def format_summary(self, result: LegacyValidationResultView) -> str:
        """Platform-specific summary format."""
        ...

    def report_to_ci(self, result: Any) -> int:
        """Output to CI and return exit code."""
        ...

    def get_exit_code(self, result: LegacyValidationResultView) -> int:
        """Determine exit code based on result."""
        ...
```
