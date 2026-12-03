---
title: Truthound Orchestration
---

# Truthound Orchestration

Truthound Orchestration은 Airflow, Dagster, Prefect, dbt, Mage, Kestra 같은 실행 환경에서 Truthound 데이터 품질 검증을 자연스럽게 실행하기 위한 오픈소스 연동 계층입니다. 각 플랫폼의 작업 단위와 설정 방식을 존중하면서도, 품질 검증 결과와 실행 계약은 Truthound Core와 같은 기준으로 유지합니다.

## 이 문서가 필요한 사람

- 스케줄러나 워크플로우 시스템 안에서 Truthound 검증을 반복 실행하려는 데이터 엔지니어
- Airflow DAG, Dagster asset, Prefect flow, dbt test, Mage block, Kestra task에 품질 검증을 붙이려는 팀
- 실행 결과를 CI, 알림, 아티팩트, 관측성 시스템으로 연결해야 하는 운영 담당자
- 플랫폼별 코드는 다르지만 품질 검증 계약은 하나로 유지하고 싶은 팀

## 설계 원칙

Truthound 3.x를 기본 엔진으로 사용합니다. 각 어댑터는 해당 플랫폼의 API를 따르며,
엔진 생성, 실행 전 검사, 결과 직렬화, 호환성 보고, 데이터 소스 정규화는
공유 모듈 `common`에서 처리합니다. 기본 설정으로 시작해도 작업 공간에 몰래 파일을 쓰거나
상태를 저장하지 않습니다. CI에서는 지원 대상 호스트와 Python 버전의 조합별로 검증합니다.

## 지원하는 플랫폼

| 플랫폼 | 연동 방식 | 적합한 작업 | 기본 설정으로 실행할 때 |
| --- | --- | --- | --- |
| Airflow | Operator, Sensor, Hook | DAG에서 배치 검증과 품질 게이트 실행 | 로컬 파일은 연결 설정 없이 읽습니다. SQL에는 연결 설정이 필요합니다. |
| Dagster | `DataQualityResource`, op, asset 도우미 | 자산 단위 검증과 메타데이터 기록 | `DataQualityResource()`가 Truthound의 안전한 자동 설정을 선택합니다. |
| Prefect | Block, task, flow | Python 흐름에서 검증 실행 | Block을 생략하면 메모리에서 Truthound를 사용합니다. |
| dbt | Generic test, macro, operation | YAML로 정의한 규칙을 웨어하우스에서 검증 | 패키지를 설치하고 테스트를 추가하면 어댑터가 실행 대상을 선택합니다. |
| Mage | Block, `io_config.yaml` 탐색 | 블록별 데이터 품질 검사 | 프로젝트 설정을 읽기만 하며, 설정이 없으면 안전한 자동 설정을 적용합니다. |
| Kestra | Python 스크립트, YAML 템플릿 | 태스크 실행기 및 검증 흐름 생성 | 스크립트와 템플릿은 Truthound의 안전한 자동 설정을 사용합니다. |

## 공유 런타임 경계

모든 플랫폼 연동은 같은 공유 런타임 개념을 사용합니다.

- `create_engine(...)`과 `EngineCreationRequest`로 실행 엔진을 선택합니다.
- `PlatformRuntimeContext`와 `AutoConfigPolicy`로 플랫폼별 기본값을 정리합니다.
- `resolve_data_source(...)`로 DataFrame, 로컬 경로, URI, SQL 문자열, 스트림과 호출 가능한 객체를 해석합니다.
- `run_preflight(...)`와 `build_compatibility_report(...)`로 실행 전 호환성을 확인합니다.
- 결과 payload는 XCom, Prefect artifact, Dagster metadata, Kestra output 같은 플랫폼별 표면으로 변환됩니다.
- 관측 이벤트와 OpenLineage 호환 실행 메타데이터를 플랫폼 간에 공유합니다.

## 먼저 읽을 문서

1. [시작하기](getting-started.md)
2. [플랫폼 선택](choose-a-platform.md)
3. [아키텍처](architecture.md)
4. [제로 설정](zero-config.md)
5. [호환성](compatibility.md)
6. [도입 가이드](adoption-playbook.md)
7. [운영 준비](production-readiness.md)

[공유 런타임](common/index.md)은 소스 해석, 직렬화, 재시도를 다룹니다.
[엔진](engines/index.md)에서는 Pandera와 Great Expectations 연동, 스트리밍과 드리프트 탐지를,
[엔터프라이즈 운영](enterprise/index.md)에서는 비밀 값 관리, 알림과 테넌트 격리를 확인할 수 있습니다.

## 운영 배포 전 확인 사항

- 호스트 패키지와 Python 버전이 지원하는 조합인지 확인합니다.
- 공유 런타임이 실제 입력 소스를 해석하고 실행 전 검사에 통과하는지 확인합니다.
- 작업 결과를 호스트에 문서화된 형식으로 읽을 수 있어야 합니다.
- 영속 저장, 비밀 값, SLA 임계값과 알림이 필요한 경우 명시적으로 설정합니다.
