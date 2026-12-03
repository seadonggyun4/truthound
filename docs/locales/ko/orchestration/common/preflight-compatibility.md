---
title: "사전 점검 및 호환성"
---

# 사전 점검 및 호환성

프리플라이트는 실제 실행 전에 실행되는 공유 런타임 체크포인트입니다. 이는 호스트별 래퍼가 다른 호환성 동작을 즉흥적으로 수행하지 못하도록 일찍 실패하고 명확하게 설명하며 유지하도록 존재합니다.

## 사전 점검

`run_preflight(...)` 및 관련 도우미의 유효성 확인:

- 엔진 결정
- 요청된 작업에 대한 엔진 기능 지원
- 소스 정규화
- 원본에 호스트 연결 또는 프로파일이 필요한지 여부
- serializer 준비완료상태
- 일관된 런타임 컨텍스트에 필요한 호스트 메타데이터

## 주요 계약

이러한 공공 계약은 실행 전 검사 이야기의 핵심입니다.

| 유형 | 목적 |
|------|---------|
| `EngineCreationRequest` | 엔진 이름과 런타임 컨텍스트 선언 |
| `PlatformRuntimeContext` | 호스트 및 제로 구성 정책을 설명합니다. |
| `CompatibilityCheck` | pass, warning, failure state를 가진 이름있는 체크 |
| `CompatibilityReport` | 엔진 및 호스트 호환성 요약 |
| `PreflightReport` | 호환성과 소스 및 직렬화 준비 |

## 왜 이 레이어가 중요한가

실행 전 검사을 공유하지 않으면 각 호스트는 동일한 질문의 다른 버전에 응답합니다.

- Airflow이 런타임에 소스를 거부할 수 있음
- Prefect은 블록을 만들고 나중에 실패할 수 있습니다.
- Dagster은 다른 의미론으로 리소스 오류를 표시할 수 있습니다.
- dbt이 올바르게 컴파일되어 나중에 실행에 실패할 수 있습니다.

공유 실행 전 검사은 실패 클래스를 정렬 유지합니다.

## 전형적인 실패 클래스

## 지원하지 않는 동작

예:

- 선택한 엔진에 체크/프로필/학습만 지원하는 경우 드리프트 감지, 변칙 감지 또는 스트리밍을 수행하도록 요청

무엇을 해야 하나요:

- [엔진](../engines/index.md)의 엔진 기능 확인
- 첫 번째 파티 기본 경로를 예상하면 Truthound으로 전환하십시오.
- 요청된 작업을 플랫폼 문서에서 명시적으로 수행

## 원본에 연결이 필요함

예:

- Airflow은 연결 없이 SQL을 수신합니다.
- dbt 일치하는 프로필이 없습니다.
- 원격 URI는 호스트 관리 비밀 또는 연결 계약을 통해서만 연결할 수 있습니다.

무엇을 해야 하나요:

- 원본을 명시적으로 유지
- 호스트가 연결/프로필을 제공하도록 합니다.
- 제로 설정은 로컬 경로로 시작할 때 사용합니다. 연결 정보는 직접 구성해야 합니다.

## 시리얼라이저 준비

예:

- 호스트가 공유 serializer 경로가 노출되지 않는 결과 모양을 원한다.
- custom metadata는 일관성 없는 출력 계약을 생성한다.

무엇을 해야 하나요:

- 호스트를 일차 직렬화 경로에 유지
- 리뷰 [결과 직렬화](result-serialization.md)

## 권장된 사용 패턴

재사용 가능한 배포 코드, CI 검사 또는 사용자 지정 래퍼를 빌드할 때 명시적 사전 전달을 사용합니다.

```python
from common.engines import EngineCreationRequest, normalize_runtime_context, run_preflight

request = EngineCreationRequest(
    engine_name="truthound",
    runtime_context=normalize_runtime_context(platform="airflow"),
)

report = run_preflight(request)
```

오류를 실행 가능한 구성 피드백으로 취급하며, 내부 오류는 불투명하지 않습니다.

## 함께 읽을 문서

- [호환성](../compatibility.md)
- [데이터 소스 결정](source-resolution.md)
- [문제 해결](../troubleshooting.md)
