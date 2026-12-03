---
title: "데이터 품질 엔진"
---

# 데이터 품질 엔진

이 저장소의 오케스트레이션 어댑터는 호스트에 따라 다르지만 엔진 레이어는 호스트에 따라 다릅니다. Truthound, 판데라, Great Expectations 및 사용자 정의 엔진 구현을 통해 동일한 오케스트레이션 서페이스를 실행할 수 있습니다.

## 엔진 레이어가 하는 일

- 공유 프로토콜의 검증 기능 정규화
- 레지스트리와 리졸버를 통해 엔진을 확인하고 생성
- 실행 전에 실행 전 검사 호환성 검사를 실행합니다.
- 일괄 실행, 수명 주기 후크 및
  성능 인식 라우팅

## 핵심 개념

### 프로토콜

공유 계약은 `DataQualityEngine`과 `common/engines/base.py`에 정의된 관련 기능 메타데이터에서 시작합니다.

### 등록 및 해결사

엔진 이름을 나열, 가져오기 또는 재정의해야 할 때 레지스트리를 사용합니다.

```python
from common.engines import get_engine, list_engines, register_engine

engine = get_engine("truthound")
available = list_engines()
```

런타임 인식 엔진 생성 경로가 필요할 때 이 확인자를 사용하십시오.

```python
from common.engines import EngineCreationRequest, create_engine, run_preflight
from common.runtime import normalize_runtime_context

runtime_context = normalize_runtime_context(platform="prefect")
request = EngineCreationRequest(engine_name="truthound", runtime_context=runtime_context)
preflight = run_preflight(request)

if preflight.compatible:
    engine = create_engine(request)
```

## 선택 기준

| 요구 사항 | 추천 페이지 |
|------|------------------|
| 지원되는 기능 비교 | [기능 비교표](capability-matrix.md) |
| 작업 부하에 대 한 하나의 엔진을 선택 | [선택 가이드](selection-guide.md) |
| Truthound 투자금이 아닌 | [판데라](pandera.md) 또는 [Great Expectations](great-expectations.md) |
| 작성자: new engine | [사용자 정의 엔진 개발](custom-engines.md) |
| 오류 행동 이해하기 | [오류 보고](error-reporting.md) |

## 엔진을 교체할 때

대부분의 팀은 이미 강력한 팬더 또는 Great Expectations 투자를하지 않는 한 기본 Truthound 엔진을 유지해야합니다. 스위칭 엔진은 다음과 같은 경우에 유용합니다.

- 팀이 기존 스키마 자산을 보존하고자 할 때
- 보다 엄격한 계약 우선 워크플로가 필요한 프로젝트
- 여러 검증 스택에서 점진적으로 마이그레이션이 이루어집니다.

## 고급 기능

엔진 층은 또한 다음을 포함합니다:

- [기능 비교표](capability-matrix.md)
- [선택 가이드](selection-guide.md)
- [Truthound 엔진](truthound.md)
- [판데라](pandera.md)
- [Great Expectations](great-expectations.md)
- [사용자 정의 엔진 개발](custom-engines.md)
- [배치 처리](batch.md)
- [스트리밍 검증](streaming.md)
- [엔진 체인](chain.md)
- [라이프사이클 관리](lifecycle.md)
- [드리프트 감지](drift-detection.md)
- [이상 탐지](anomaly-detection.md)
- [오류 보고](error-reporting.md)

## 운영 지침

- 프리플라이트 실패를 런타임뿐만 아니라 구성 또는 호환성 실패로 처리합니다.
  noise
- 운영 환경에서 엔진 선택을 명확하게 유지
- 오케스트레이션 패턴과 엔진 문서를 검증하기 위해 호스트 수준 문서 사용
  semantics

## 관련 페이지

- [공유 런타임 개요](../common/index.md)
- [사전 점검과 호환성](../common/preflight-compatibility.md)
