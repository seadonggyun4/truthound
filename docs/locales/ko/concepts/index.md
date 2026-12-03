# 개념과 아키텍처

이 섹션은 Truthound 제품 계층 간의 관계를 설명합니다. 문서 포털에서 Core, AI, Orchestration, 데이터셋 저장소 콘솔의 개요를 함께 볼 수 있습니다. 각 계층이 담당하는 기능과 계약은 다음과 같이 구분됩니다.

다음 내용을 다룹니다.

- Truthound Core가 데이터를 읽고 검증하는 커널의 역할
- 선택형 AI 검토 계층이 기본 커널 상태를 수정하지 않고 연결되는 방식
- 실행 환경 연동 계층과 저장소 콘솔이 Core를 사용하는 방식
- 드리프트, 프로파일러, 실시간 처리, 계보, 머신러닝 등 선택형 기능이 커널과 연결되는 지점
- Core에 콘솔의 업무 상태 관리를 맡기지 않고 비공개 Workflow 엔진 기능을 통해 저장소 산출물을 Truthound와 Truthound Orchestration이 공유하는 방식
- 계층별로 책임지는 계약

## 제품 계층별 책임

| 계층 | 역할 | 담당 범위 | 다른 계층이 담당하는 범위 |
|------|------|------|--------------|
| **Truthound Core** | 데이터 처리 및 검증 커널 | `TruthoundContext`, `ValidationRunResult`, 실행 계획·런타임, 기본 작업 공간, 검증 문서, 리포터, 체크포인트 런타임 | 호스트 스케줄러 API, UI 세션, 역할 기반 접근 제어(RBAC), 사고 처리 대기열 |
| **Truthound AI** | 검토 계층 | 프롬프트를 제안으로 변환, 표준 실행 분석, 승인 이력, 통제된 검증 모음 적용, 제공자·정보 제거 계약 | 검토 전 Core 상태 직접 변경, Workflow 런타임 관리 |
| **Truthound Orchestration** | 실행 환경 연동 계층 | Airflow, Dagster, Prefect, dbt, Mage, Kestra 어댑터와 공통 런타임 계약 | 커널 결과 모델, Workflow 업무 상태 |
| **Truthound** | 저장소 콘솔 및 업무 상태 관리 | Workflow, 브랜치, 스냅샷, 병합 요청, 릴리스, 롤백, 증거, 감사, 접근 제어와 운영 절차 | 검증 실행의 의미, 플래너·런타임 로직, 호스트별 실행 결과 변환 |

```mermaid
flowchart TD
    A["Truthound Product Line"] --> B["Truthound Core\nData-plane / validation kernel"]
    A --> C["Truthound AI\nReview layer"]
    A --> D["Truthound Orchestration\nExecution integration layer"]
    A --> E["Truthound\nRepository console"]

    B --> F["TruthoundContext"]
    B --> G["ValidationRunResult"]
    B --> H["Planner / Runtime"]

    C --> I["Suite proposal / run analysis / approval log"]
    C --> J["Summary-only redaction and provider contract"]

    D --> K["Airflow / Dagster / Prefect / dbt / Mage / Kestra"]
    D --> L["Shared runtime contract"]

    E --> M["Branches / Merge Requests / Releases"]
    E --> N["Evidence / Access / Observability"]
```

## Core 네임스페이스와 제품 계층

최상위 패키지 밖의 네임스페이스 중에는 별도 제품도 있고 Core 검증 계약을 사용하는 모듈도 있습니다.

| 분류 | 예시 | 설명 |
|---------|----------|----------------|
| **Core 연동 네임스페이스** | `truthound.drift`, `truthound.checkpoint`, `truthound.reporters`, `truthound.datadocs`, `truthound.profiler` | `truthound` 저장소에 있으며 Core 검증 계약을 사용합니다. |
| **검토 계층 네임스페이스** | `truthound.ai` | 기존 커널 계약 위에서 제안 및 실행 분석을 검토 가능한 산출물로 생성합니다. |
| **비공개 엔진 기능** | `truthound._datasets` | 민감 정보를 제거한 메시지, 지문, 요약 비교, 품질 게이트 결과, 번들 교환에 쓰이는 내부 데이터셋 저장소 계약입니다. |
| **선택형 고급 네임스페이스** | `truthound.lineage`, `truthound.realtime`, `truthound.ml` | 본 저장소에 구현된 확장 기능이며, 검증 커널과는 역할을 구분합니다. |
| **공식 외부 계층** | `truthound-orchestration`, Truthound | 별도의 운영 계층입니다. 포털에서 오케스트레이션 문서를 함께 제공하며, Workflow는 개요 페이지를 통해 안내합니다. |

## 작업에 맞는 문서 선택

- 데이터 검증의 실행 계약을 확인하려면 **Core**부터 읽으세요.
- 검증 모음 제안, 실행 분석, 승인·적용 과정이 필요하면 **AI**를 참고하세요.
- 스케줄러, 자산 그래프, 플로 시스템 또는 웨어하우스 기반 자동화 환경에서 Truthound를 실행하려면 **Orchestration**을 참고하세요.
- 브랜치, 병합 요청, 릴리스, 롤백, 증거, 접근 권한을 관리하는 데이터셋 저장소 콘솔이 필요하면 **Workflow**를 참고하세요.
- 별도의 설명이 없는 벤치마크 결과는 **Core 검증 커널**에 대한 측정입니다.

## 권장 읽기 순서

1. [Truthound 3.0 아키텍처](architecture.md)
2. [기본 작업 공간과 컨텍스트](zero-config.md)
3. [플러그인 플랫폼](plugins.md)
4. [Workflow 엔진 기본 기능](workflow-engine-primitives.md)
5. [Truthound AI](../ai/index.md)
6. [고급 기능](advanced.md)
7. [Truthound Orchestration](../orchestration/index.md)
8. Truthound Workflow 문서

## 관련 문서

- [홈](../index.md)
- [시작하기](../getting-started/index.md)
- [가이드](../guides/index.md)
- [레퍼런스](../reference/index.md)
- [Truthound AI](../ai/index.md)
