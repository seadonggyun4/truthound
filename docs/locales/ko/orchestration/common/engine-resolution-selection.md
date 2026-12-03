---
title: "엔진 결정 및 선택"
---

# 엔진 결정 및 선택

공유 런타임은 의도적으로 호스트 네이티브 오케스트레이션 경계를 엔진 생성과 분리합니다. Airflow 연산자, Dagster 리소스, Prefect 블록, Mage 블록, Kestra 스크립트 및 dbt 매크로는 모두 동일한 엔진 결정 모델로 수렴합니다.

## 대상 독자

- Truthound, 판데라 및 Great Expectations 중에서 선택
- 왜 호스트가 다른 엔진 대신 하나의 엔진을 생성했는지 디버깅하는 연산자
- 공유 런타임에 새 어댑터를 연결하는 기여자

## 사용 시점

`create_engine(...)`, `EngineCreationRequest` 및 `PlatformRuntimeContext`가 어떻게 상호 작용하는지 이해 해야 할 때이 페이지를 사용 합니다.

## 사전 요구 사항

- [공유 런타임](index.md)의 인기
- 선택한 엔진 구성의 위치를 호스트 수준 이해
  adapter
- 원하는 실행 엔진 이름

## 최소 구성으로 시작하기

공통 리졸버는 베어 엔진 이름 또는 런타임 메타데이터가 있는 `EngineCreationRequest`을 허용합니다.

```python
from common.engines import EngineCreationRequest, create_engine
from common.runtime import normalize_runtime_context

runtime_context = normalize_runtime_context(
    platform="prefect",
    host_metadata={"deployment": "daily-quality"},
)

engine = create_engine(
    EngineCreationRequest(
        engine_name="truthound",
        runtime_context=runtime_context,
    )
)
```

순수 기본 경로의 경우 대부분의 어댑터는 기본 엔진에 의존합니다.

```python
from common.engines import create_engine

engine = create_engine("truthound")
```

## 해결 방법

리졸버는 이러한 원시적인 것들에 중심을 두고 있습니다:

| 원시 | 책임 |
|-----------|----------------|
| `EngineCreationRequest` | 엔진 이름, 런타임 컨텍스트, 관찰성 구성 및 소스 인텐트를 캡처합니다. |
| `PlatformRuntimeContext` | 어떤 호스트가 런타임을 호출하고 어떤 자동 구성 정책이 적용되는지 기록합니다. |
| `create_engine(...)` | 레지스트리 및 요청에서 콘크리트 엔진 인스턴스를 만듭니다. |
| `build_compatibility_report(...)` | 작업을 실행하지 않고 호스트-엔진 호환성 확인 |
| `run_preflight(...)` | 데이터 소스 해석 및 직렬화 준비로 호환성 검사 확장 |

이 저장소의 기본 동작은 다음과 같습니다.

- Truthound은 기본 엔진입니다.
- 런타임 컨텍스트는 호스트 어댑터가 이를 제공할 때 호스트에 특정됩니다.
- 호스트 네이티브 어댑터에서 실행 전에 실행 전 검사 실행
- host packages는 엔진 생성을 재구현이 아닌 공유 코드로 유지한다.
  로컬에서 해결자 로직

## 선택사항

| 만약 당신이... | 선호... | 이유 |
|----------------|-----------|-----|
| 기본 퍼스트 파티 경로 | `truthound` | docs, CI 튜플 및 릴리스 보장과 가장 잘 정렬 |
| 스키마 우선 서페이스를 사용한 데이터 프레임 모델 검증 | `pandera` | Python 데이터 프레임 계약에 대한 강력한 적합 |
| 기대 스타일 검증 모델 또는 GE 재사용 | `great_expectations` | 이미 GE 컨셉을 추진하고 있는 팀에게 가장 적합 |
| 하나 이상의 엔진 | 체인 또는 사용자 정의 라우팅 | 호스트 통합을 안정적으로 유지하고 공유 런타임에서 라우팅 |

## 운영 환경 적용 방식

- 기본 설정과 일치하더라도 프로덕션 구성에서 엔진을 명시적으로 설정합니다.
- 호스트 수준 구성 표면을 작게 유지하고 풍부한 컨텍스트를 전달합니다.
  `EngineCreationRequest`.
- `run_preflight(...)`을 디버깅 도우미가 아닌 릴리스 게이트로 취급하십시오.
- 실제 운영상 필요가 있을 때만 체인 또는 레지스트리 확장을 사용합니다.

## 실패 모드 및 문제 해결

| 증상 | 예상 원인 | 무엇을 확인 |
|---------|--------------|---------------|
| 잘못된 엔진 생성 | 엔진 이름이 생략되었기 때문에 호스트 기본값 적용됨 | 호스트 설정 서페이스와 요청 객체를 검사합니다. |
| 실행 전 사전 점검 실패 | 기능 불일치 또는 지원되지 않는 작동 | 엔진의 기능 매트릭스에 요청된 작업을 비교 |
| 호스트마다 동작이 다릅니다. | 런타임 컨텍스트가 자동 구성 또는 소스 기대치를 변경합니다. | 비교 `PlatformRuntimeContext` 값 |

## 관련 페이지

- [사전 점검과 호환성](preflight-compatibility.md)
- [기능 비교표](../engines/capability-matrix.md)
- [엔진 선택 가이드](../engines/selection-guide.md)
- [사용자 정의 엔진](../engines/custom-engines.md)
