---
title: Prefect
---

# Prefect

Prefect는 워크플로우를 Python으로 작성하고 필요할 때 설정을 저장하려는 팀에 적합합니다. 설정은 블록에 보관하고 실행 절차는 태스크와 플로우로 작성합니다.

## 대상 독자

- flows stay 읽기 쉬운 파이썬
- 저장된 블록을 통해 배포 간에 쉽게 구성을 공유할 수 있습니다.
- 빠른 로컬 온보딩을 위한 임시 경로가 여전히 존재합니다.
- 작업 도우미는 일회용 검사에서 재사용 가능한 흐름 팩토리에 이르기까지 원활한 경로를 제공합니다.

## 사용 시점

Prefect을 사용할 때 :

- 팀은 DAG 또는 자산 그래프보다 Python 네이티브 오케스트레이션을 선호합니다.
- 동일한 품질 로직이 로컬 및 관리되는 배포에서 모두 실행되어야 합니다.
- 설정은 ephemeral을 시작하고 나중에 저장된 블록으로 이동해야합니다.
- 재시도, 캐싱, 동시성 및 배포는 Prefect의 제어 평면에 있어야합니다.

## 사전 요구 사항

- `truthound-orchestration[prefect]` 설치됨
- 지원되는 Prefect/Python 튜플
- 공유 런타임에서 지원하는 데이터 원본 모양

## 최소 구성으로 시작하기

지원되는 Prefect 서페이스를 설치합니다.

```bash
pip install truthound-orchestration[prefect] "truthound>=3.0,<4.0"
```

그런 다음 임시 작업 기반 흐름으로 시작합니다.

```python
from prefect import flow
from truthound_prefect.tasks import data_quality_check_task

@flow
async def validate_users(data):
    return await data_quality_check_task(
        data,
        rules=[{"column": "id", "type": "not_null"}],
    )
```

블록을 생략하면 Prefect이 실행에 대한 메모리 내 Truthound 백업 블록을 만듭니다.

패턴을 공유할 때 재사용 가능한 흐름 팩토리을 사용하십시오.

```python
from truthound_prefect import QualityFlowConfig, create_quality_flow

quality_flow = create_quality_flow(
    "users_quality",
    cfg=QualityFlowConfig(
        rules=[{"column": "id", "check": "not_null"}],
        engine_name="truthound",
    ),
)
```

## 저장된 차단 경로

구성이 한 번 실행보다 오래 지속될 때 저장된 블록을 사용합니다.

```python
from truthound_prefect.blocks import DataQualityBlock

block = DataQualityBlock(engine_name="truthound")
```

## 선택 기준

| 요구 사항 | 추천된 Prefect 표면 | 이유 |
|------|-----------------------------|-----|
| 빠른 코드 검증 | 작업 도우미 | 빠른 흐름을 위한 가장 빠른 경로 |
| 공유 설정 | `DataQualityBlock` | 지속적인 설정 경계 |
| 재사용 가능한 오케스트레이션 패턴 | `create_quality_flow` 또는 데코레이터 | 팀 전체에 걸친 일관된 롤아웃 |
| Prefect UI에 대한 보고 | 산출물 처리 함수 | 결과를 재정의하지 않고 출력을 읽을 수 있게 유지 |
| 운영 한계 | SLA 도우미 | 흐름 코드에서 경고 정책 분리 |

## 실행 수명 주기

```mermaid
flowchart LR
    A["Flow or task starts"] --> B["Block or task config resolved"]
    B --> C["Shared runtime resolves the source"]
    C --> D["Preflight and compatibility run"]
    D --> E["Engine created and operation executes"]
    E --> F["Shared result serialized"]
    F --> G["Prefect artifacts, flow state, deployment policy, and notifications consume it"]
```

## 결과 형식

- 공유 Truthound 결과는 표준 기계 판독 출력 남아
- `to_prefect_artifact`와 같은 Prefect 도우미는 실행 결과를 UI에서 읽을 수 있는 아티팩트로 변환합니다.
- 흐름 상태만으로는 경고가 많은 품질 작업으로 충분하지 않습니다.

## 서페이스 설정

| 설정 영역 | Prefect 경계 |
|-------------|------------------|
| 엔진 및 런타임 설정 | `DataQualityBlock` 또는 플로우 설정 |
| 재시도 및 캐싱 | 작업 또는 흐름 설정 |
| 배포 라우팅 | Prefect 배포, 작업 풀, 작업자 설정 |
| 출력 프리젠테이션 | 아티팩트 헬퍼 및 다운스트림 흐름 코드 |
| SLA 정책 | SLA 블록 및 후크 |

## 주요 표면

| 표면 | 그것을 위해 사용 |
|---------|------------|
| `DataQualityBlock` | 지속적인 설정 및 직접 블록 레벨 실행 |
| 작업 도우미 | Ad Hoc Flow 근처 오락거리 |
| 플로우 데코레이터 및 팩토리 | 반복 가능한 워크플로우 패턴 |
| SLA 도우미 | 임계값 및 경고 라우팅 |

## 운영 환경 적용 방식

- 가치 증명 흐름을 위한 작업 도우미로 시작
- 안정된 구성을 저장된 `DataQualityBlock`으로 이동
- 한 번 이상 파이프라인을 공유 하는 흐름 팩토리을 사용 하 여
- 기본 동작에 의존하는 대신 명시적 재시도와 캐싱을 수행

## 운영 체크리스트

- 흐름이 임시, 블록 백업 또는 배포 우선인지 여부를 선택합니다.
- 각 작업 유형에 대한 재시도 및 캐시 정책 정의
- 저장된 각 블록을 소유한 환경 문서
- 광범위한 배포 전에 연산자에 대한 아티팩트 또는 요약 게시

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 로컬 흐름은 작동하지만 배포된 흐름은 다릅니다. | 코드와 배포 간의 구성 드리프트 | 블록 및 버전 흐름 팩토리으로 안정적인 구성을 이동 |
| 실패는 끝없이 반복된다. | 데이터 품질 장애는 일시적인 전송 문제로 취급되고 있습니다. | 인프라 실패에 대한 좁은 재시도 |
| 운영자가 경고 컨텍스트를 볼 수 없음 | Flow State 단독 점검 | 구조화된 아티팩트 또는 요약 게시 |

## 다음 읽기

- [설치와 호환성](install-compatibility.md)
- [블록](blocks.md)
- [태스크](tasks.md)
- [플로](flows.md)
- [산출물과 결과 데이터](artifacts-results.md)
- [재시도, 캐싱 및 동시성](retries-caching-concurrency.md)
- [SLA와 훅](sla.md)
- [작업 풀과 워커](work-pools-workers.md)
- [배포 패턴](deployment-patterns.md)
- [배포 절차](rollout-playbooks.md)
- [문제 해결](troubleshooting.md)
