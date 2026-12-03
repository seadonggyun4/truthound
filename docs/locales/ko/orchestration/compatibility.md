---
title: "호환성"
---

# 호환성

이 페이지는 `truthound-orchestration 3.x`에 대한 공식 호환성 계약을 정의합니다. CI에서 어떤 Truthound 라인을 지원하고, 어떤 호스트 버전을 행사하며, "최소 지원"과 "기본 지원" 호스트 레인을 해석하는 방법을 설명합니다.

## 버전

`truthound-orchestration 3.x`은 `Truthound 3.x`만 지원합니다.

| 패키지 계열 | 지원된 Truthound 범위 | 상태 |
|--------------|---------------------------|--------|
| `truthound-orchestration 3.x` | `>=3.0,<4.0` | 활성 퍼스트 파티 라인 |
| `truthound-orchestration 1.x` | 전 Truthound-3의 선 | 레거시 |

## 호환성 기준을 읽는 방법

- "최소 지원"은 CI에서 여전히 행사된 릴리스 차단 호스트 플러스 파이썬 튜플을 의미합니다.
- "기본 지원"은 기본 문서를 의미하며 기본 예제는 튜플을 추적합니다.
- 호환성은 패키지 버전 이름뿐만 아니라 표면 수준에서 정의됩니다.
- `truthound-orchestration[all]`과 같은 편의 집계는 카나리아에 유용하지만 기본 릴리스 계약은 아닙니다.

## 플랫폼 기대

| 플랫폼 | 런타임 기대값 |
|----------|---------------------|
| Airflow | `truthound-orchestration[airflow]` 와 `Truthound 3.x` |
| Dagster | `truthound-orchestration[dagster]` 와 `Truthound 3.x` |
| Prefect | `truthound-orchestration[prefect]` 와 `Truthound 3.x` |
| Mage | `mage-ai`를 이미 제공하는 Mage 런타임 내부 `truthound-orchestration[mage]` |
| Kestra | `truthound-orchestration[kestra]` 와 `Truthound 3.x` |
| dbt | 번들된 첫 번째 파티 `truthound_dbt` 패키지와 함께 `truthound-orchestration[dbt]` |

이러한 표면별 설치에는 릴리스 차단 호환성 및 보안 보장이 적용됩니다. `truthound-orchestration[all]`은 편리한 집계 및 야간 카나리 표면으로 계속 사용할 수 있습니다.

<!-- BEGIN GENERATED SUPPORT MATRIX -->
## 생성 된 CI 지원 매트릭스

Truthound 릴리즈 라인: `>=3.0,<4.0`

| 레인 | Airflow | Prefect | Dagster | Mage / Kestra | dbt 컴파일 | dbt 실행 |
|------|---------|---------|---------|----------------|-------------|-------------|
| PR | `3.1.8` 에 `Python 3.12` | `3.6.22` 에 `Python 3.12` | `1.12.18` 에 `Python 3.12` | 흡연 호스트 | `postgres` | 아니요 |
| 큰 가슴 | `2.6.0` 에 `Python 3.11`, `3.1.8` 에 `Python 3.12` | `2.14.0` 에 `Python 3.11`, `3.6.22` 에 `Python 3.12` | `1.5.0` 에 `Python 3.11`, `1.12.18` 에 `Python 3.12` | 흡연 호스트 | `postgres`, `snowflake`, `bigquery`, `redshift`, `databricks` | 예 (`postgres`) |
| 릴리스 | `2.6.0` 에 `Python 3.11`, `3.1.8` 에 `Python 3.12` | `2.14.0` 에 `Python 3.11`, `3.6.22` 에 `Python 3.12` | `1.5.0` 에 `Python 3.11`, `1.12.18` 에 `Python 3.12` | 흡연 호스트 | `postgres`, `snowflake`, `bigquery`, `redshift`, `databricks` | 예 (`postgres`) |
| 나이틀리 | `3.1.8` 에 `Python 3.12` | `3.6.22` 에 `Python 3.12` | `1.12.18` 에 `Python 3.12` | 주 호스트 연기 + 고급 계층 카나리아 | `postgres`, `snowflake`, `bigquery`, `redshift`, `databricks` | 예 (`postgres`) |

## 지원되는 호스트 버전 앵커

| 플랫폼 | 최소 지원 | 기본 지원 |
|----------|-------------------|-------------------|
| Airflow | `2.6.0` 에 `Python 3.11` | `3.1.8` 에 `Python 3.12` |
| Prefect | `2.14.0` 에 `Python 3.11` | `3.6.22` 에 `Python 3.12` |
| Dagster | `1.5.0` 에 `Python 3.11` | `1.12.18` 에 `Python 3.12` |
| Kestra | `1.3.0` 에 `Python 3.12` | `1.3.0` 에 `Python 3.12` |
| dbt | `dbt-core>=1.10.0,<1.11.0` + `dbt-postgres>=1.10.0,<1.11.0` | `dbt-core 1.10.20` + `dbt-postgres 1.10.0` |

## 보안 감사 표면

| 표면 | 설치 경로 | 출시 차단 |
|---------|-----------------|------------------|
| `base` | `truthound-orchestration` | 예 |
| `airflow` | `truthound-orchestration[airflow]` | 예 |
| `prefect` | `truthound-orchestration[prefect]` | 예 |
| `dagster` | `truthound-orchestration[dagster]` | 예 |
| `dbt` | `truthound-orchestration[dbt]` | 예 |
| `kestra` | `truthound-orchestration[kestra]` | 예 |
| `opentelemetry` | `truthound-orchestration[opentelemetry]` | 예 |
| `all` | `truthound-orchestration[all]` | 나이틀리 카나리 Only |

타사 릴리스 보증은 각 표면 설치에 적용됩니다. `truthound-orchestration[all]`은 편의 집계 및 야간 카나리 표면으로 계속 사용할 수 있습니다. 최소 호환성 보증은 테스트 된 호스트 플러스 Python 튜플으로 검증되며 모든 Python 런타임의 호스트 버전으로는 적용되지 않습니다. Airflow 보안 감사는 고정 버전 및 Python 버전에 대한 공식 Airflow 제약 파일과 함께 설치됩니다.
<!-- END GENERATED SUPPORT MATRIX -->

## 이것이 실제로 의미하는 것

출시 전:

- 호스트 패키지를 문서화된 튜플 중 하나에 고정
- 배포 환경에서 동일한 튜플 테스트
- 최신 업스트림 릴리스가 지원된다고 가정하는 대신 각 플랫폼 섹션에서 호스트별 설치 지침을 사용하십시오.

업그레이드할 때:

- 테스트된 쌍으로 호스트 런타임 및 Python 버전 업그레이드
- 지원되는 코어 라인과 정렬 된 dbt 어댑터 버전 유지
- 최소 레인을 호환성 앵커로 취급하며, 이는 모든 새로운 transpient 의존성이 안전하다는 암시가 아닙니다.

## 지원 범위

이 릴리스 라인은 의도적으로 범위가 지정됩니다.

- Truthound 3.x 런타임/결과 계약
- 이 저장소의 퍼스트 파티 플랫폼 패키지
- 고급 계층 Great Expectations 및 팬더 어댑터

그것은 약속하지 않습니다 :

- Truthound 1.x 또는 2.x와의 이전 런타임 호환성
- 고급 엔진에 대한 동등한 문서의 중요성
- 오래된 작업 공간 또는 결과 형식의 숨겨진 자동 마이그레이션

## 호환성 API

플랫폼 코드 또는 배포 검사에서 명시적인 유효성 검사가 필요할 때 공유 런타임 도우미를 사용하십시오.

```python
from common.engines import (
    EngineCreationRequest,
    normalize_runtime_context,
    resolve_data_source,
    run_preflight,
)

runtime_context = normalize_runtime_context(platform="prefect")
resolved_source = resolve_data_source("users.parquet")

report = run_preflight(
    EngineCreationRequest(
        engine_name="truthound",
        runtime_context=runtime_context.with_source(resolved_source),
    )
)
```

`run_preflight(...)`은 엔진 결정, 직렬화 준비 상태, 소스 정규화 및 정상화된 소스에 연결 또는 프로파일이 필요한지 여부를 확인합니다.

## 함께 읽을 문서

- [시작하기](getting-started.md)
- [플랫폼 선택](choose-a-platform.md)
- [공유 런타임: 실행 전 검사 및 호환성](common/preflight-compatibility.md)
- 플랫폼별 설치 및 호환성 페이지
