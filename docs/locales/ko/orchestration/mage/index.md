---
title: "Truthound 에 대한 Mage"
---

# Truthound 에 대한 Mage

Truthound의 Mage 통합은 별도의 오케스트레이션 제어기를 도입하지 않고 파이프라인에 통합되는 데이터 품질 블록을 원하는 팀을 위해 설계되었습니다. 이 패키지는 맞춤형 런타임 모델을 강제하는 대신 변환 블록, 센서, 조건 및 `io_config` 발견과 같은 Mage 규칙을 따릅니다.

## 대상 독자

- Mage 팀 구축 파이프라인-지역 품질 검사
- 데이터 소스 검색 및 출력 처리를 표준화하는 플랫폼 엔지니어
- Mage 블록 내에서 SLA 인식 게이팅을 원하는 운영자

## Mage를 사용할 경우

Mage를 때 선택하십시오:

- 검증은 파이프라인 블록에 직접 속한다.
- 귀사의 팀은 이미 `io_config.yaml`과 같은 Mage 프로젝트 협약에 의존하고 있습니다.
- 원시 추출물에서 품질 게이트, 다운스트림 부하까지 간단한 핸드오프를 원합니다.

보다 풍부한 스케줄러 의미 체계, 광범위한 배포 제어 또는 호스트 네이티브 오케스트레이션 추상화가 필요한 경우 Airflow, Dagster 또는 Prefect를 선택합니다.

## 사전 요구 사항

- `truthound-orchestration[mage]` 설치됨
- Mage 파이프라인 블록 및 프로젝트 구성 프로젝트
- 공유 런타임에 대해 지원되는 소스 모양

## 패키지가 제공하는 것

- 검사, 프로파일링 및 학습 워크플로우를 위한 변환 블록
- 게이트 스타일 분기용 센서 및 상태 블록
- `io_config.yaml` 발견과 소스 정규화
- 공유 런타임 사전 전달, 관찰 가능성 및 직렬화 동작
- SLA 모니터링 후크 및 사전 설정

## 최소 구성으로 시작하기

```python
from truthound_mage import CheckBlockConfig, CheckTransformer

transformer = CheckTransformer(
    config=CheckBlockConfig(
        rules=[
            {"column": "id", "check": "not_null"},
            {"column": "email", "check": "email_format"},
        ]
    )
)

result = transformer.execute(dataframe)
```

필요한 경우 조건 또는 센서로 나중에 단계를 게이트:

```python
from truthound_mage import DataQualityCondition
```

## 선택 기준

| 요구 사항 | 추천된 Mage 표면 | 이유 |
|------|--------------------------|-----|
| 활성 검증 단계 | 변환 블록 | 파이프라인 로컬 실행에 가장 적합 |
| 패스/실패 또는 분기 논리 | 조건 블록 | 분기를 명시적으로 유지 |
| wait/gate 의미론 | 센서 블록 | 실행과 준비성을 분리 |
| 프로젝트 범위 소스 검색 | `io_config.yaml` 및 로더 유틸리티 | Mage 프로젝트 |

## 실행 수명 주기

```mermaid
flowchart LR
    A["Mage block starts"] --> B["Block config and context resolved"]
    B --> C["Shared runtime resolves source and preflight"]
    C --> D["Engine executes check/profile/learn"]
    D --> E["Shared result serialized"]
    E --> F["Mage block metadata, branching, and SLA hooks consume the result"]
```

## 결과 형식

- 변환 블록, 센서 및 조건은 모두 동일한 공유 결과 의미에 의존합니다.
- Mage 특정 래퍼는 품질 결과 자체를 재정의하지 않고 블록 메타데이터 및 제어 흐름 의미를 추가합니다.
- 롤아웃 결정은 성공/실패를 차단하는 것만이 아니라 직렬화된 결과를 소비해야 합니다.

## 서페이스 설정

| 설정 영역 | Mage 경계 |
|-------------|---------------|
| 검증 규칙 | 블록 설정 |
| 런타임 메타데이터 | `BlockExecutionContext` |
| 소스 설정 | `io_config.yaml` 및 프로젝트 프로필 선택 |
| 경고/SLA | 공유 후크 및 Mage 통합 포인트 |

## 운영 환경 적용 방식

가장 유지 보수가 가능한 Mage 레이아웃은 다음과 같습니다.

- 프로젝트의 일반 Mage 로더로 데이터를 추출하거나 로드
- 전용 변환 블록에서 `CheckTransformer` 또는 `ProfileTransformer` 실행
- `DataQualitySensor` 또는 `DataQualityCondition`로 게이트 다운스트림 작업
- `io_config.yaml` 또는 환경 기반 값의 소스 연결 세부 정보
- 운영자 가시성을 위해 SLA 훅 활성화

## 공유 런타임 동작

Mage은 다른 어댑터와 동일한 공유 런타임 보증을 상속합니다.

- Source Resolution 관련 규칙
- 호환성 사전 점검
- 정규화된 결과 직렬화
- 관찰성과 회복력 도우미

시작:

- [공유 런타임 개요](../common/index.md)
- [데이터 소스 결정](../common/source-resolution.md)
- [관측성과 복원력](../common/observability-resilience.md)

## 운영 체크리스트

- 검증을 전용 변환 블록으로 분리
- 계속 분기 논리 상태 또는 센서 블록
- 환경 전반에 걸쳐 `io_config.yaml` 프로파일 사용 표준화
- 여러 환경에 운영 배포하기 전에 SLA 훅 추가

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 품질 행동은 파이프 라인에 따라 다릅니다. | 블록 설정과 컨텍스트가 일치하지 않습니다. | 공유 블록 패턴 표준화 |
| 프로젝트 설정에 대한 유출 | 런타임 값은 비밀 기반 입력 대신 `io_config.yaml`에 있습니다. | 커밋된 설정에서 비밀을 이동 |
| 응답이 느린 경우 | 결과는 존재하지만 후크 또는 게이트를 통해 표면화되지 않습니다. | 상태/센서 및 SLA 배선 추가 |

## 추천 읽기 순서

- [프로젝트 레이아웃](project-layout.md)
- [블록 유형과 런타임 컨텍스트](block-runtime-context.md)
- [`io_config.yaml`](io-config.md)
- [변수, 시크릿 및 프로파일](variables-secrets.md)
- [활용 예제](recipes.md)
- [운영 배포](production-rollout.md)
- [문제 해결](troubleshooting.md)
