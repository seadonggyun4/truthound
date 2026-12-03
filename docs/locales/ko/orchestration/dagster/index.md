---
title: Dagster
---

# Dagster

Truthound 품질 검사를 자산 그래프 안에서 실행하려면 Dagster가 적합합니다. `ConfigurableResource`, op 및 자산 도우미는 공통 런타임을 재사용하면서 Dagster 고유의 구조를 보존합니다.

## 대상 독자

- 품질 검사는 자산 및 자산 검사 옆에 앉을 수 있습니다.
- 결과는 Dagster 네이티브 메타데이터로 흘러들 수 있습니다.
- 리소스 구성은 엔진 동작을 정의할 수 있는 깨끗한 장소를 제공합니다.
- 동일한 리소스로 전원 확인, 프로파일링, 학습 및 스트리밍 패턴 가능

## 사용 시점

Dagster을 사용할 때 :

- 품질은 자산 그래프의 일부로 표현되어야 합니다.
- 메타데이터가 풍부한 검사는 pass/fail 상태만큼 중요합니다.
- 팀은 강력한 코드 위치의 리소스 범위 엔진 구성을 원합니다.
- 작업, 일정, 파티션 및 자동화 정책은 Dagster 네이티브로 유지되어야 합니다.

## 사전 요구 사항

- `truthound-orchestration[dagster]` 설치됨
- 지원되는 Dagster 및 Python 호환성 튜플
- 정의, 자원, 운영 또는 자산을 사용하는 Dagster 프로젝트

## 최소 구성으로 시작하기

지원되는 Dagster 서페이스를 설치합니다.

```bash
pip install truthound-orchestration[dagster] "truthound>=3.0,<4.0"
```

그런 다음 기본 리소스를 연결합니다.

```python
from dagster import Definitions, asset
from truthound_dagster.resources import DataQualityResource

@asset
def validated_users(data_quality: DataQualityResource):
    return data_quality.check(
        load_users(),
        rules=[{"column": "user_id", "type": "not_null"}],
    )

defs = Definitions(resources={"data_quality": DataQualityResource()})
```

`DataQualityResource()` 인수가 없는 것은 표준 기본값입니다.

유효성 검사가 자산과 함께 이동해야 할 때 자산 수준 품질 의미 체계를 추가합니다.

```python
from truthound_dagster import quality_checked_asset

@quality_checked_asset(
    rules=[{"column": "user_id", "check": "not_null"}],
)
def users():
    return load_users()
```

## 선택 기준

| 요구 사항 | 추천된 Dagster 표면 | 이유 |
|------|-----------------------------|-----|
| 중앙 엔진 및 실행 전 검사 제어 | `DataQualityResource` | 자원 수명 주기가 명시적 유지됨 |
| 재사용 가능한 그래프 단계 | 사전 구축된 작전 또는 `create_check_op` | 작업 구성 가능 유지 |
| 자산 단위 품질 검사 | `quality_checked_asset` 또는 `quality_asset_check` | Dagster의 자산 모델과 일치 |
| SLA 정책 집행 | `SLAResource` 및 후크 | 그래프 코드에서 평가 분리 |

## 실행 수명 주기

```mermaid
flowchart LR
    A["Dagster resource or asset starts"] --> B["Shared runtime resolves source"]
    B --> C["Preflight and compatibility run"]
    C --> D["Engine creation through resolver"]
    D --> E["Check/Profile/Learn/Stream execution"]
    E --> F["Shared result wrapped as Dagster metadata or asset check output"]
    F --> G["Jobs, schedules, partitions, and alerting policies consume the outcome"]
```

## 결과 형식

- 공유 Truthound 결과는 정식 상태 및 카운트 계약 남아
- Dagster 메타데이터 래퍼는 UI에서 이러한 결과를 읽을 수 있게 합니다.
- 자산 검사는 결과 의미를 재정의하지 않고 데이터 세트, 파티션 및 실패 컨텍스트를 노출해야합니다.

## 서페이스 설정

| 설정 영역 | Dagster 경계 |
|-------------|------------------|
| 엔진 선택 | `DataQualityResource` 및 리소스 구성 |
| 운영 규칙 | op 팩토리, 자산 장식자 또는 직접 자원 호출 |
| 메타데이터 래핑 | `to_dagster_metadata` 및 자산 점검 도우미 |
| SLA 정책 | `SLAResource`, 후크 및 임계값 |
| 예약/자동화 | Dagster 작업, 일정, 파티션 및 자동화 규칙 |

## 리소스별 효과

- 엔진 선택, 타임아웃, 고장 정책 및 관찰성을 구성하는 한 곳
- 실제 실행 전에 공유된 런타임 사전 실행
- `check`, `profile`, `learn` 및 `stream_check`의 도우미 방법
- Dagster 리소스 수명 주기 후크와 정렬

## 주요 표면

| 표면 | 그것을 위해 사용 |
|---------|------------|
| `DataQualityResource` | 자원 우선 통합 및 직접 실행 |
| 미리 만들어진 ops | 작업에서의 작업 수준 구성 |
| 자산 데코레이터 및 팩토리 | 품질 인식 자산 및 자산 점검 |
| SLA 도우미 | 품질 실행에 대한 운영 임계값 적용 |

## 운영 환경 적용 방식

- 자원 설정은 공유 확인자를 사용합니다.
- 엔진 생성 진행 전의 실행 전 검사
- Dagster 메타데이터는 Dagster-native로 유지됩니다.
- result semantics는 나머지 저장소와 공유됩니다.

## 운영 체크리스트

- 작업 전체에 퍼지지 않고 엔진 기본값과 리소스 재정의 유지
- 별도의 탐색 프로필 또는 학습은 정상 상태 검사에서 실행됩니다.
- 자산 수준 경고 및 메타데이터에 파티션 컨텍스트 포함
- 경고가 작업에 실패하거나 정보로 남을지 표준화
- 어떤 직업이 교정을 소유하고 어떤 보고서 만 작성했는지

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 자산 메타데이터는 풍부하지만 자동화하기 어렵다 | 메타데이터만 사용됨 | Dagster 메타데이터와 함께 공유된 결과 보존 |
| 품질 로직은 자산에 걸쳐 복제됩니다. | 모든 자산은 인라인 수표를 재정의합니다. | 일반적인 규칙을 도우미 또는 팩토리으로 이동 |
| 파티션 오류가 시끄럽다 | 전체 자산 작업 자체 파티션 로컬 검사 | 파티션 경계에 가까운 유효성 검사 |
| 운영자는 실패가 설정인지 또는 데이터인지 알 수 없습니다. | 실행 전 검사과 런타임 실패는 함께 혼합됩니다. | 데이터 품질 노이즈로 실행을 처리하기 전에 실행 전 검사 결과 노출 |

## 다음 읽기

- [설치와 호환성](install-compatibility.md)
- [작업과 일정](jobs-schedules.md)
- [파티션과 자동화](partitions-automation.md)
- [리소스](resources.md)
- [작전](ops.md)
- [자산과 자산 검사](assets.md)
- [메타데이터와 결과 데이터](metadata-results.md)
- [SLA와 훅](sla-hooks.md)
- [알림과 자동화](alerting-automation.md)
- [활용 예제](recipes.md)
- [문제 해결](troubleshooting.md)
