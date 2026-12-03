---
title: "아키텍처"
---

# 아키텍처

Truthound Orchestration 3.x는 각 플랫폼에서 지원되는 Truthound 버전을 사용할 수 있도록 프로젝트가 직접 관리하는 연동 패키지입니다. 이 아키텍처는 의도적으로 호스트 네이티브 어댑터와 공유 런타임으로 분할되어 각 플랫폼의 익숙한 사용 방식을 살리면서 공통 기준으로 릴리스를 검증합니다.

## 디자인 자세

Truthound 오케스트레이션 3.x는 중립적인 멀티 엔진 쉘로 먼저 배치되지 않습니다. Truthound 3.x의 공식 오케스트레이션 라인이며, 공유된 `common` 런타임 뒤에 고급 확장 포인트가 보존되어 있습니다.

## 한눈에 보는 아키텍처

```text
Host package
  -> host-native boundary (operator / resource / block / macro / script)
  -> shared runtime normalization
  -> engine creation and capability checks
  -> execution
  -> shared wire serialization
  -> host-specific metadata wrapping
```

## 공유 런타임 경계

`common`는 결정해야 하는 유일한 층입니다:

- 엔진 생성 및 별칭 정규화
- Truthound 3.x 버전 적용
- 제로 설정 정책 기본값
- 소스 정규화
- 호환성 및 사전 점검
- 공유 와이어 직렬화

키 공개 런타임 유형:

- `EngineCreationRequest`
- `PlatformRuntimeContext`
- `AutoConfigPolicy`
- `CompatibilityReport`
- `PreflightReport`

## 각 플랫폼이 소유하고 있는 것

각 호스트 패키지는 사용자가 네이티브로 남아있을 것으로 기대하는 부분에 대한 책임이 있습니다.

| 플랫폼 | Object 경계 | What's native 호스트가 되는 방법 |
|----------|-----------------|------------------------|
| Airflow | 오퍼레이터, 센서, 후크 | DAG 작성, XCom 사용, 연결, 작업 의미 |
| Dagster | `ConfigurableResource`, 작전, 자산 | 정의, 메타데이터 방출, 자산/운영 배선 |
| Prefect | 블록, 작업, 흐름 | 블록 수명주기, 플로우 사용 방식, 배포 재사용 |
| dbt | 일반 테스트, 매크로, 실행 작업 | YAML 제작, 어댑터 디스패치, 모델/테스트 컴파일 |
| Mage | 변환 블록, 상태 및 센서 블록 | 프로젝트 협약, `io_config.yaml` 발견 |
| Kestra | 스크립트 및 흐름 생성기 | YAML 흐름, 작업 출력, Kestra 런타임 규칙 |

## 플랫폼 경계

| 플랫폼 | Object 경계 | 플랫폼 네이티브를 유지 |
|----------|-----------------|----------------------------|
| Airflow | 운영자 및 센서 | DAG 작성, 후크, XCom 메타데이터 |
| Dagster | `ConfigurableResource` | 자산/op 배선, 메타 데이터 방출 |
| Prefect | 블록 | 저장된 블록 수명주기, 태스크·플로우 사용 방식 |
| dbt | 매크로 및 일반 테스트 | 어댑터 디스패치, YAML 테스트 작성 |
| Mage | 변환 블록 및 센서 블록 | 블록 의미론, 프로젝트 설정 규칙 |
| Kestra | 스크립트 및 흐름 템플릿 | YAML 흐름 구성 및 작업 출력 |

## 런타임 수명 주기

대부분의 호스트 흐름은 다음과 같은 순서를 따릅니다.

1. 호스트 경계는 로컬 경로, DataFrame, SQL 문자열 또는 규칙 목록과 같은 사용자 입력을 수신합니다.
2. 공유 런타임은 호스트 컨텍스트를 `PlatformRuntimeContext`으로 정규화합니다.
3. 이 소스는 `ResolvedDataSource`으로 정규화됩니다.
4. 런타임은 `create_engine(...)` 또는 `EngineCreationRequest`에서 엔진을 구축합니다.
5. `run_preflight(...)`은 엔진 지원, 소스 모양 및 직렬화 준비 상태를 검증합니다.
6. 이 작업은 엔진을 통해 실행됩니다.
7. 결과는 공유 와이어 계약을 통해 직렬화됩니다.
8. 호스트 패키지는 호스트 메타데이터 또는 렌더링 래퍼를 추가합니다.

이것이 플랫폼 패키지가 여전히 일관되게 행동하면서 얇게 유지 될 수있는 핵심 이유입니다.

## 제로 설정 계약

런타임 기본값은 의도적으로 엄격합니다.

- 기본 엔진: `truthound`
- 기본 정책: `safe_auto`
- 기본값 Truthound 컨텍스트: `ephemeral`
- 기본 저장 설정: `persist_runs=False`, `persist_docs=False`
- 기본 작업 공간 생성: `auto_create_workspace=False`

이 조합은 사용자 프로젝트에 숨겨진 쓰기를 피하면서 첫 번째 실행을 쉽게 유지합니다.

## 능력 실행

성능 검사는 호스트 패키지가 아닌 공유 런타임에서 실행됩니다. 이렇게 하면 모든 어댑터에 다음과 같은 질문에 대한 동일한 답변을 제공할 수 있습니다.

- 이 엔진은 스트리밍을 지원합니까?
- 이 엔진은 드리프트 또는 변칙 탐지를 수행 할 수 있습니까?
- 이 문제는 호스트 연결 없이 해결할 수 있습니까?
- 이 호스트 출력면에 serializer 계약이 안전합니까?

그 층에 대한 공개 엔트리 포인트는 [공유 런타임](common/index.md), 특히 [사전 점검과 호환성](common/preflight-compatibility.md)에 설명되어 있다.

## 플러그인 및 고급 엔진 스토리

내장 엔진은 이제 손으로 작성한 브랜치 체인 대신 공유 팩토리 사양을 통해 설명됩니다. 타사 엔진은 여전히 플러그인 또는 레지스트리 경로를 통해 입력되지만, 자사 플랫폼 패키지는 Truthound 특정 내부 정보에 직접 의존하지 않습니다.

## 결과 계약

지원되는 모든 플랫폼은 공유 직렬화기가 방출하는 공유 와이어 형식을 사용해야 합니다. 플랫폼 래퍼는 해당 페이로드 주위에 호스트 메타데이터를 추가할 수 있지만 상태, 카운트, 규칙 의미 또는 실행 메타데이터를 재정의해서는 안 됩니다.

## 결과 계약

지원되는 모든 플랫폼은 `common.serializers.serialize_result_wire(...)`에서 방출되는 공유 와이어 형식을 사용해야 합니다. 플랫폼 래퍼는 해당 페이로드 주위에 호스트 메타데이터를 추가할 수 있지만 결과 의미 체계를 재정의해서는 안 됩니다.

## 왜 이 분열 이 운영 상 중요 한가?

이 아키텍처는 세 가지 중요한 이점을 제공합니다.

- 플랫폼별 문서는 엔진 규칙이나 호환성 논리를 복제하지 않고도 실용적이고 기본으로 유지될 수 있습니다.
- CI는 공유 런타임 계층에서 호환성을 한 번 검증한 다음 각 플랫폼이 여전히 이를 존중한다는 것을 증명할 수 있습니다.
- 어떤 것이 실패할 때, 문서로 설명 가능: 호스트 배선, 공유 런타임, 엔진 지원 또는 직렬화 계약

## 함께 읽을 문서

- [시작하기](getting-started.md)
- [플랫폼 선택](choose-a-platform.md)
- [제로 설정](zero-config.md)
- [공유 런타임](common/index.md)
- [엔진](engines/index.md)
