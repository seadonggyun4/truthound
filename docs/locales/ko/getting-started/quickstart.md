# 빠른 시작

Python API나 명령줄에서 작은 데이터셋을 검사해 봅니다. 검증 결과와 로컬에 저장된 파일을 확인한 뒤, 규칙이나 실행 계획을 직접 지정하는 방법을 살펴봅니다.

## 실습 결과

- 설정 파일 없이 첫 검증을 실행합니다.
- 기준 데이터와 실행 결과를 다시 사용할 수 있는 로컬 작업 공간 `.truthound/`를 확인합니다.
- 기본 설정으로 충분한 경우와 검증 규칙을 직접 구성해야 하는 경우를 구분합니다.

## Python으로 실행

### 1단계. 기본 설정으로 검증

```python
import truthound as th

run = th.check(
    {"customer_id": [1, 2, 2], "email": ["a@example.com", None, "c@example.com"]},
)

print(run.execution_mode)
print(run.planned_execution_mode)
print([issue.issue_type for issue in run.issues])
print(run.metadata["context_root"])
```

`th.check()`는 `ValidationRunResult`를 반환합니다. 첫 실행에서는 기준 데이터를 학습하거나 기존 기준을 읽고, 데이터에 맞는 검사 모음을 구성해 실행합니다. 현재 컨텍스트가 로컬 저장을 허용하면 `.truthound/`를 만들고 실행 결과와 문서를 저장합니다.

### 2단계. 결과 확인

```python
print(run.source)
print(run.execution_mode)
print(run.planned_execution_mode)
print([check.name for check in run.checks])
print([issue.issue_type for issue in run.issues])
print(run.metadata.get("context_run_artifact"))
```

체크포인트, 리포터, 검증 문서, 플러그인은 모두 `ValidationRunResult`를 사용합니다. `planned_execution_mode`는 계획한 전략을, `execution_mode`는 실제 실행 방식을 나타냅니다. 큰 순차 계획의 경우 계획은 `"sequential"`이고 실제 실행은 `"threadpool"`일 수 있습니다.

### 3단계. 프로젝트 컨텍스트 확인

```python
import truthound as th

context = th.get_context()

print(context.workspace_dir)
print(context.baselines_dir)
print(context.docs_dir)
```

다음과 같은 경우에 `TruthoundContext`를 사용합니다.

- 프로젝트의 루트 디렉터리를 직접 지정할 때
- 기준 데이터와 실행 결과 파일을 직접 읽을 때
- 로컬 저장 위치와 동작을 실행마다 일관되게 관리할 때

## 명령줄에서 실행 { #cli-workflow }

터미널에서는 `check`, `profile`, `scan`으로 검증, 프로파일링, 개인정보 탐지를 실행합니다.

```bash
truthound check customers.csv
truthound profile customers.csv
truthound scan customers.csv
```

CLI가 적합한 작업은 다음과 같습니다.

- 셸에서 같은 검사를 반복 실행
- CI 작업에서 데이터 검증
- Python 코드를 작성하지 않고 프로파일링, 보고서 생성, 벤치마크 실행

명령 그룹과 전체 옵션은 [CLI 레퍼런스](../cli/index.md)를 참고하세요.

## 기본 설정 확장

### 검증 규칙과 실행 계획 직접 구성

```python
from truthound.core import ScanPlanner, ValidationRuntime, ValidationSuite, build_validation_asset
from truthound.context import TruthoundContext

data = {"id": [1, 2, 2], "email": ["a@example.com", None, "c@example.com"]}
context = TruthoundContext.discover()
suite = ValidationSuite.from_legacy(context=context, validators=["null", "unique"], data=data)
asset = build_validation_asset(data)
plan = ScanPlanner().plan(suite=suite, asset=asset, parallel=True)
run = ValidationRuntime().execute(asset=asset, plan=plan)
```

검사 모음이나 백엔드별 실행 계획을 명시하거나 엔진을 확장할 때는 커널을 직접 사용할 수 있습니다.

### 문서와 보고서 생성

```python
from truthound.datadocs import generate_validation_report
from truthound.reporters import get_reporter

html = generate_validation_report(run, title="Customer Quality Overview")
json_payload = get_reporter("json").render(run)
run.write("quality-report.json")
run.write("quality-report.html")
```

### 플러그인 관리

```bash
truthound plugins list
truthound plugins list --json
```

플러그인의 수명주기는 `PluginManager`가 관리합니다. `EnterprisePluginManager`는 이 관리자의 기능을 비동기 인터페이스로 제공합니다.

## 문제 해결

### `.truthound/`가 보이지 않을 때

현재 컨텍스트가 로컬 저장을 허용하면 작업 공간이 생성됩니다. 반환된 `run.metadata`와 컨텍스트가 가리키는 실제 경로를 확인하세요.

### 더 엄격한 검사가 필요할 때

기본 검사 결과를 확인한 뒤 필요한 규칙과 데이터 소스, 반복 실행 정책을 선택하세요.

- [첫 데이터 검증](first-validation.md)
- [검증기 가이드](../guides/validators/index.md)
- [데이터 소스 가이드](../guides/datasources/index.md)
- [체크포인트 가이드](../guides/checkpoints.md)

### 2.x 코드에서 업그레이드할 때

마이그레이션 가이드와 함께 다음 진단 명령을 실행하세요.

```bash
truthound doctor . --migrate-2to3
truthound doctor . --workspace
```

`doctor`는 `truthound.compare`, `Report`, `report.validation_run`, `CheckpointResult.validation_result` 등 2.x 동작에 의존하는 코드를 찾습니다. 로컬 `.truthound/` 작업 공간의 구조도 확인할 수 있습니다.

## 다음 단계

- [첫 데이터 검증](first-validation.md)
- [튜토리얼](../tutorials/index.md)
- [아키텍처](../concepts/architecture.md)
- [기본 설정과 컨텍스트](../concepts/zero-config.md)
- [레퍼런스](../reference/index.md)
- [3.0으로 마이그레이션](../guides/migration-3.0.md)
