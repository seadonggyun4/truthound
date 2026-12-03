# Truthound 3.x 아키텍처

## 설계 목표

Truthound 3.0은 기존 호출과의 호환성에 중점을 둔 2.x 인터페이스를 개편해, 별도 설정 없이 검증할 수 있는 플랫폼을 제공합니다. 운영 환경에서도 정확성을 유지하고 코드를 관리·확장할 수 있도록 설계했습니다.

설계에는 네 가지 시스템의 사례를 참고했습니다.

- Great Expectations에서 검증 모음의 실행과 결과 저장·표시를 분리하는 방식
- Soda에서 스캔을 계획하고 백엔드 특성에 맞게 실행하는 방식
- Deequ에서 분석기, 제약 조건, 검증, 지표 저장소를 각각 독립된 개념으로 다루는 방식
- Pandera에서 스키마를 중심으로 검증하고 데이터를 지연 처리하는 방식

## 구성 원칙

Truthound 3.0의 주요 구성 요소와 실행 원칙은 다음과 같습니다.

- 작은 검증 커널
- 프로젝트 단위의 `TruthoundContext`
- 정해진 규칙에 따른 검증 모음 자동 구성
- 정확한 검증을 기본값으로 사용
- 커널 외부 기능을 위한 선택형 네임스페이스

공개 문서에서는 검증 커널과 함께 AI 검토 기능, 실행 연동 계층 및 저장소 콘솔을 다룹니다.

| 계층 | 저장소 또는 네임스페이스 | 책임 |
| --- | --- | --- |
| `Truthound Core` | `truthound` | 데이터 검증 커널, 기본 작업 공간, 결과 모델, 리포터, 체크포인트 런타임, 프로파일링 |
| `Truthound AI` | `truthound.ai` | 제안 컴파일, 실행 분석, 승인 이력, 승인된 제안 적용을 위한 검토 API |
| `Truthound Orchestration` | `truthound-orchestration` | Airflow, Dagster, Prefect, dbt, Mage, Kestra 실행 환경 연동 |
| `Truthound` | `truthound` | 브랜치, 푸시, 비교, 병합 요청, 품질 게이트, 릴리스, 롤백, 증거, 접근 권한, 관측 기능을 제공하는 데이터셋 저장소 콘솔 |

같은 문서 사이트에서 각 계층을 안내하더라도 검증 실행의 의미는 커널이 정의합니다. AI 네임스페이스, 오케스트레이션 계층, Workflow는 커널의 실행 계약을 사용합니다.

## 커널의 패키지 구성

커널 내부의 계약은 다음 다섯 패키지로 나뉩니다.

| 패키지 | 역할 | 대표 타입 |
| --- | --- | --- |
| `truthound.core.contracts` | 안정적인 확장 인터페이스와 기능 계약 | `DataAsset`, `ExecutionBackend`, `MetricRepository`, `ArtifactStore`, `PluginCapability` |
| `truthound.core.suite` | 검증할 내용의 선언적 정의 | `ValidationSuite`, `CheckSpec`, `SchemaSpec`, `EvidencePolicy`, `SeverityPolicy` |
| `truthound.core.planning` | 검증 모음을 실행 가능한 계획으로 컴파일 | `ScanPlanner`, `ScanPlan`, `PlanStep` |
| `truthound.core.runtime` | 실행 조정과 실패 격리 | `ValidationRuntime` |
| `truthound.core.results` | 표준 실행 결과 모델 | `ValidationRunResult`, `CheckResult`, `ExecutionIssue` |

컨텍스트와 체크포인트는 커널 밖에서 다음 기능을 제공합니다.

- `truthound.context`는 `.truthound/` 작업 공간, 기준 데이터, 실행·문서 산출물과 플러그인 관리자 접근을 관리합니다.
- `truthound.checkpoint`는 표준 결과 타입 `ValidationRunResult`를 사용해 검증을 실행합니다.

다음 공식 기능도 커널 밖에 있습니다.

- `truthound.ai`는 프롬프트와 실행 증거로 검토용 산출물을 만듭니다. 제공자 호출과 민감 정보 제거 로직은 커널의 기본 실행 경로에서 분리됩니다.
- `truthound-orchestration`은 `ValidationRunResult`의 정의를 유지하면서 호스트 실행 환경에서 커널을 사용할 수 있게 합니다.
- Truthound 저장소 콘솔은 검증 산출물과 운영 상태를 읽고 저장소 업무 상태와 운영자의 결정을 관리합니다. 검증을 직접 재구현하지 않습니다.

## 런타임 실행 흐름

```mermaid
flowchart LR
    A["th.check(data)"] --> B["TruthoundContext"]
    B --> C["AutoSuiteBuilder / ValidationSuite"]
    C --> D["ScanPlanner"]
    D --> E["ValidationRuntime"]
    E --> F["ValidationRunResult"]
    F --> G["RunPresentation"]
    G --> H["reporters / validation datadocs"]
    F --> I["checkpoint / persistence / docs artifacts"]
```

사용자는 하나의 진입점을 호출합니다. 내부에서는 위 순서에 따라 검증 모음 구성, 계획, 실행, 결과 처리가 명시적으로 이어집니다.

## 포트와 어댑터

데이터 검증에 포트와 어댑터 구조를 다음과 같이 적용합니다.

- 포트는 `DataAsset`, `ExecutionBackend`, 플러그인 기능처럼 장기간 유지할 계약을 정의합니다.
- 어댑터는 Polars나 SQL 기반 자산 등 실제 데이터소스를 이 계약에 맞춥니다.
- 계획 단계에서는 순차·병렬·SQL 푸시다운 중 실행 방식을 정하고 함께 처리할 수 있는 지표 계산을 고려합니다.
- 런타임은 계획을 실행하고 검증기 실패를 `ExecutionIssue`로 격리합니다.
- 실행 전략이 달라도 같은 결과 계약을 유지합니다.

이 구조에서 플래너나 백엔드의 전략을 바꿔도 사용자가 호출하는 계약은 유지됩니다.

## TruthoundContext와 기본 작업 공간

`TruthoundContext`는 프로젝트 루트를 자동으로 찾고 `.truthound/`를 만듭니다. 다음 항목을 관리합니다.

- `truthound.yaml`이 있으면 그 설정을 반영한 기본값
- 자산 카탈로그의 지문
- 기준 스키마와 지표 이력
- 저장된 검증 결과
- 검증 문서 산출물
- 플러그인 관리자 접근

작업 공간의 고정 경로는 다음과 같습니다.

- `.truthound/config.yaml`
- `.truthound/catalog/`
- `.truthound/baselines/`
- `.truthound/runs/`
- `.truthound/docs/`
- `.truthound/plugins/`

## 주변 시스템의 책임

주변 시스템과 외부 계층은 같은 커널 계약을 사용합니다.

- 체크포인트는 메모리에서 `CheckpointResult.validation_run`을 실행 결과로 사용합니다.
- 체크포인트의 출력 형식 변환에는 별도 결과 모델 대신 `CheckpointResult.validation_view`를 사용합니다.
- 프로파일러 연동은 보고서 렌더링 계층을 직접 가져오지 않고 검증 모음과 결과 계약을 사용합니다.
- 실시간 처리, 머신러닝, 계보 연동은 표시 계층이나 CLI 대신 `truthound.core` 계약 또는 해당 시스템의 어댑터에 의존합니다.
- 오케스트레이션 계층은 커널 결과의 의미를 유지하면서 호스트가 받는 형식으로 변환합니다.
- AI 계층은 제안, 분석, 승인 이벤트, 적용된 검증 모음을 기록합니다. `truthound.core`가 `truthound.ai`를 가져오지 않습니다.
- 대시보드는 기존 실행 모델에서 나온 산출물, 소유권, 관측 상태를 사용합니다.

각 시스템에서 기능을 확장해도 실행 결과와 표시의 기준을 공유할 수 있습니다.

## 공개 계약

Truthound 3.0의 주요 공개 인터페이스는 다음과 같습니다.

- `th.check()`는 `ValidationRunResult`를 반환합니다.
- `compare`의 전체 경로는 `truthound.drift.compare`입니다.
- 최상위 패키지는 `TruthoundContext`, `ValidationSuite`, `CheckSpec`, `SchemaSpec`, `ValidationRunResult`, `CheckResult`를 제공합니다.
- 고급 기능은 `truthound.ml`, `truthound.realtime` 등 해당 네임스페이스에서 가져옵니다.

공개 인터페이스가 실제 런타임에서 사용하는 모델을 그대로 반영하도록 구성했습니다.

## 검증 모음 자동 구성과 플래너의 책임

`validators=None`이면 `AutoSuiteBuilder`가 다음 규칙에 따라 검사를 선택합니다.

- `SchemaSpec`이 있으면 스키마 검사를 포함합니다.
- 발견된 열에는 항상 결측값 허용 여부 검사를 포함합니다.
- 스키마 정보가 있으면 문자열로 보이는 열의 타입 검사를 추가합니다.
- 프로파일과 이름으로 키 후보로 판별한 열에만 고유성 검사를 추가합니다.
- 스키마에서 수치형으로 확인된 열에 범위 검사를 추가합니다.
- 명시적으로 실행 조건을 만족하지 않으면 비용이 큰 확률적 검사는 포함하지 않습니다.

`ScanPlanner`는 API나 검증기 기반 클래스에서 다루던 다음 실행 계획 정보를 관리합니다.

- 중복 검사 집계
- 전체 실행 방식 선택
- 병렬 실행 가능 여부
- 푸시다운 가능 여부
- 백엔드 라우팅 메타데이터
- 실행 메타데이터

<!--
FACT-CHECK LOCK, 2026-07-01:
ScanPlanner only builds ScanPlan steps and selects coarse execution mode.
It does not collect validator metric requirements or precompute shared metrics.
ExpressionBatchExecutor/SharedMetricStore live in validators/base.py and
validators/metrics.py; the default local th.check() runtime does not call that
batch executor.
-->

중복 지표 제거와 집계 연산 통합은 플래너 아래의 검증기 실행 유틸리티와 최적화 도구에서 처리합니다. 이 기능이 있다고 해서 모든 `th.check()` 호출이 전체 검증기를 하나의 데이터 수집 연산으로 합치는 것은 아닙니다. 플래너는 검증 모음의 실행 방식을 정하고 실제 검증은 런타임에 맡깁니다.

## 런타임의 책임

`ValidationRuntime`은 다음 실행 동작을 담당합니다.

- `CheckSpec`으로 검증기 생성
- 시간 제한과 재시도를 고려한 실행
- 로컬 기본 경로에서 순차 실행
- 명시적으로 요청하고 조건을 만족할 경우 DAG 기반 병렬 실행
- SQL 자산에서 푸시다운 위임
- 런타임 실패를 `ExecutionIssue`로 변환
- 일관된 결과 순서 보장
- 정확한 검사에 근거한 기본 판정

검증 모음을 정의하거나 검증기를 작성할 때 이 실행 로직을 직접 구현할 필요가 없습니다.

## 백엔드 전략

Truthound 3.0은 Polars를 기준 백엔드와 최적화 대상으로 삼습니다.

- `PolarsBackend`는 기본 로컬 실행 경로입니다.
- 플래너는 SQL 푸시다운을 실행 방식 중 하나로 선택할 수 있습니다.
- pandas와 Spark 입력은 데이터소스 어댑터를 통해 같은 백엔드 계약에 맞게 변환합니다.

결정적 Core 검사는 기본적으로 정확한 값을 계산합니다. 표본이나 스케치는 프로파일링, 드리프트, 이상 탐지 또는 근사 계산을 명시한 작업에서만 허용합니다. 스케치 결과로 문제가 의심되면 최종 실패로 판정하기 전에 정확한 검사로 확인해야 합니다.

## 결과 모델

3.0 커널의 표준 출력은 `ValidationRunResult`입니다. 다음 정보를 구분합니다.

- `CheckResult`로 표현하는 검사별 판정
- `ValidationIssue`에 담긴 검증 문제의 증거
- `ExecutionIssue`에 기록된 런타임 실패
- `execution_mode`에 기록된 실제 실행 방식
- `planned_execution_mode`에 기록된 플래너의 전략

결과 객체의 `render()`, `write()`, `build_docs()`는 호출할 때 리포터와 Data Docs 서비스를 불러오는 편의 메서드입니다. 결과 모델은 커널의 모델 하나를 사용합니다.

## 표시 계층

리포터와 검증 문서 생성기는 커널 결과 모델을 직접 사용합니다.

- 리포터의 표준 입력은 `ValidationRunResult`입니다.
- `RunPresentation`은 리포터와 검증 문서가 공유하는 불변 출력 모델입니다.
- `ReporterContext`는 렌더링에 필요한 메타데이터를 전달해 렌더러와 런타임 내부 구현을 분리합니다.
- `truthound.stores.results.ValidationResult`는 저장용 데이터 전송 객체(DTO)입니다.

하나의 실행 모델을 사용하면서 여러 렌더러가 집계·서식 로직을 공유할 수 있습니다.

## 플러그인 아키텍처

플러그인의 수명주기는 하나의 런타임이 관리합니다. 세부 계약은 [플러그인 플랫폼](plugins.md)에 있습니다.

- `PluginManager`가 등록, 활성화, 종료를 관리합니다.
- `EnterprisePluginManager`는 같은 관리자의 기능을 호출하는 인터페이스입니다.

공개 확장 계약은 다음과 같습니다.

- `CheckSpecFactory`
- `Reporter.render(run_result, *, context)`
- `DataAssetProvider`
- 안정적인 커널 계약에만 접근하는 수명주기 훅

보안, 신뢰, 핫 리로드, 버전 관리는 수명주기 로직을 복제하지 않고 선택형 서비스로 연결합니다.

## 의존성 규칙

`truthound.core`는 다음 모듈에 의존할 수 없습니다.

- `truthound.reporters`
- `truthound.plugins`
- `truthound.datadocs`
- `truthound.cli_modules`

아키텍처 테스트가 이 규칙을 검사해 외부 계층이 다시 커널과 결합하는 것을 방지합니다.

리포터와 검증 문서 계층에서도 `truthound.stores.results`를 직접 가져올 수 없습니다. 저장 형식 변환은 경계에 있는 어댑터 모듈에서만 수행합니다.

체크포인트, 프로파일러, 실시간 처리, ML, 계보에도 같은 규칙을 적용합니다. 출력이나 저장 기능이 필요하면 해당 시스템의 어댑터를 사용합니다.

## 안정성

다음 안정성 요구 사항을 아키텍처에 반영했습니다.

- 검사별 시간 제한
- 예외 격리와 기록
- 결정적인 재시도 동작
- 반복 저장해도 같은 결과를 보장하는 실행 산출물 저장
- 손상된 기준 데이터와 캐시 격리
- 안정적인 직렬화와 순서 유지

## 마이그레이션

3.0에서는 다음과 같이 기존 계약을 변경했습니다.

1. Core 런타임에서 기존 `Report` 타입에 대한 의존을 제거합니다.
2. `TruthoundContext`와 검증 모음 자동 구성을 기본 경로로 만듭니다.
3. 플러그인과 리포터를 표준 3.0 계약에 맞춥니다.
4. 선택형 네임스페이스를 커널과 분리합니다.
5. 업그레이드에 필요한 작업을 확인할 수 있도록 마이그레이션 도구를 제공합니다.

사용자에게 영향을 주는 변경은 [마이그레이션 가이드](../guides/migration-3.0.md)에 정리되어 있습니다. 관련 결정은 [ADR 001](../adr/001-validation-kernel.md), [ADR 002](../adr/002-plugin-platform.md), [ADR 003](../adr/003-result-model.md), [ADR 004](../adr/004-migration-compatibility.md)에 기록되어 있습니다.

표준 문서는 MkDocs의 기본 메뉴에서 찾을 수 있습니다. 예전 경로는 [이전 문서 보관소](../legacy/index.md)와 호환용 별칭 페이지를 통해 확인할 수 있습니다.
