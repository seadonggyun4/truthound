# Truthound 2.0으로 마이그레이션

## 무엇 그대로

- `th.check()`, `th.scan()`, `th.mask()`, `th.profile()` 및 `th.learn()`는 계속 사용 가능
- CLI 데이터 유효성 검사는 여전히 `truthound check`으로 시작됩니다.
- legacy `Report` 산출은 쓸모 있는 남아 있습니다

## 무엇이 바뀌었는가

- 유효성 검사 실행이 `truthound.core`을 통해 라우팅됨
- `report.validation_run` 구조화 된 `ValidationRunResult`을 노출합니다.
- 이제 내장 리포터와 검증 Data Docs가 `ValidationRunResult`을 직접 사용합니다
- 수출이 의도적으로 더 작은
- `PluginManager`은 단일 수명 주기 런타임입니다.
- `EnterprisePluginManager`는 동일한 관리자에 비동기 인터페이스를 제공합니다.
- `use_engine`과 `--use-engine`은 제거됩니다.
- CLI 플러그인 그룹은 `plugins`입니다.

## 권장 업그레이드 경로

### 1. 기존 파사드 유지

```python
import truthound as th

report = th.check(data, validators=["null", "unique"])
```

이것은 여전히 권장되는 기본값입니다.

### 2. 구조화된 결과 읽기 시작

```python
run = report.validation_run
print(run.planned_execution_mode)
print(run.execution_mode)
print(run.to_dict())
```

### 3. 보고서 및 유효성 검사 문서의 결과 모델로 이동

```python
from truthound.datadocs import generate_validation_report
from truthound.reporters import get_reporter

run = report.validation_run
json_report = get_reporter("json").render(run)
validation_docs = generate_validation_report(run)
```

`generate_html_report(report)`과 같은 레거시 도우미는 여전히 작동하지만 `Report`을 통과하거나 유효성 검사를 리포터에게 직접 전달하는 것은 이제 기본 계약이 아닌 호환성 경로입니다.

### 4. 커널로 확장 코드 이동

```python
from truthound.core import ScanPlanner, ValidationRuntime, ValidationSuite, build_validation_asset

suite = ValidationSuite.from_legacy(validators=["null", "unique"])
asset = build_validation_asset(data)
plan = ScanPlanner().plan(suite=suite, asset=asset, parallel=True)
run = ValidationRuntime().execute(asset=asset, plan=plan)
```

### 5. 플러그인 통합 업데이트

다음과 같은 관리자 포트를 선호합니다:

- `register_check_factory()`
- `register_data_asset_provider()`
- `register_reporter()`
- `register_hook()`

리포터 플러그인은 `ValidationRunResult`을 표준 입력 계약으로 지정해야 합니다.

## 속보 변경

- `use_engine` 인자가 `th.check()`에서 제거됨
- `--use-engine` 에서 제거 `truthound check`
- 메인 파사드와 커널 결과 타입에 좁혀진 루트 내보내기
- 리포터의 표준 입력이 `truthound.stores.results.ValidationResult`에서 변경됐습니다

## 추천 읽기

- [아키텍처](../concepts/architecture.md)
- [플러그인 플랫폼](../concepts/plugins.md)
- [Truthound 2.0 릴리즈 노트](../releases/truthound-2.0.md)
