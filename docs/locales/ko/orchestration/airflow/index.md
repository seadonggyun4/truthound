---
title: Airflow
---

# Airflow

Airflow은 Truthound 유효성 검사가 예약된 DAG, 게이트 다운스트림 작업 또는 기존 Airflow 연결 및 경고 패턴 재사용 내에서 실행되어야 하는 경우에 가장 적합합니다.

Airflow 패키지는 사업자 스타일 경계를 따릅니다: 운영자, 센서, 후크 및 SLA 콜백은 Airflow 네이티브를 유지하며 엔진 결정, 소스 정규화 및 실행 전 검사 동작은 공유 런타임에 유지됩니다.

## 대상 독자

- 이미 DAG 기반 파이프라인을 운영
- 품질 검사가 일류 Airflow 작업처럼 작동하도록하려면
- 다운스트림 작업이 계속되기 전에 센서 기반 게이팅이 필요합니다.
- 연결 지원 SQL 소스를 원하지만 여전히 로컬 경로를 간단하게 유지하십시오.

## 사용 시점

Airflow을 사용할 때 :

- 품질 경계는 자연 DAG에 속한다
- 다운스트림 작업은 유효성 검사 결과에 따라 차단, 분기 또는 경고가 필요함
- 기존 Airflow 연결 및 경고 정책은 운영 제어 평면으로 유지되어야 합니다.
- 새로운 오케스트레이션 추상화 대신 오퍼레이터, 후크 및 센서를 원하는 팀

asset-graph-first work의 경우 Dagster, persistent block의 경우 Prefect, warehouse-native test의 경우 dbt를 선호합니다.

## 사전 요구 사항

- Airflow 런타임에 설치된 `truthound-orchestration[airflow]`
- 호환성 매트릭스에서 지원되는 Airflow/Python 튜플
- 로컬/원격 데이터 경로 또는 SQL 기반 검사를 위한 Airflow 연결

## 최소 구성으로 시작하기

지원되는 Airflow 서페이스를 설치합니다.

```bash
pip install truthound-orchestration[airflow] "truthound>=3.0,<4.0"
```

그런 다음 기본 연산자를 만듭니다.

```python
from airflow import DAG
from truthound_airflow import DataQualityCheckOperator

with DAG("quality_pipeline", schedule="@daily", catchup=False) as dag:
    check_users = DataQualityCheckOperator(
        task_id="check_users",
        data_path="/opt/airflow/data/users.parquet",
        rules=[
            {"column": "user_id", "type": "not_null"},
            {"column": "email", "type": "unique"},
        ],
    )
```

품질 임계값에서 나중에 작업을 기다릴 때 센서를 추가합니다.

```python
from truthound_airflow import DeferrableDataQualitySensor

wait_for_users = DeferrableDataQualitySensor(
    task_id="wait_for_users_quality",
    data_path="/opt/airflow/data/users.parquet",
    rules=[{"column": "id", "check": "not_null"}],
)
```

## 선택 기준

| 요구 사항 | 추천된 Airflow 표면 | 이유 |
|------|-----------------------------|-----|
| DAG 내부에 하드 품질의 게이트를 실행 | `DataQualityCheckOperator` | 정상적인 작업 실패 경계처럼 동작합니다. |
| 품질 조건이 실현 될 때까지 기다립니다. | `DataQualitySensor` 또는 `DeferrableDataQualitySensor` | 계속 host-native를 게이팅 |
| 연결 인식 로드 실행 | `DataQualityHook` | Airflow 연결 본을 보존합니다 |
| 임계값 기반 알림 방출 | SLA 콜백 | 작업 로직에서 별도의 경고 라우팅 유지 |
| bounded-memory validation을 통해 대용량 데이터 이동 | `DataQualityStreamOperator` | 메모리에 모든 것을 로드하지 않습니다. |

## 실행 수명 주기

```mermaid
flowchart LR
    A["DAG task starts"] --> B["Source resolved by shared runtime"]
    B --> C["Preflight and compatibility check"]
    C --> D["Engine created for the selected operation"]
    D --> E["Check/Profile/Learn/Stream execution"]
    E --> F["Shared result serialized"]
    F --> G["Airflow XCom, logs, callbacks, and downstream tasks"]
```

## 결과 형식

- 검사 작업 XCom 같은 Airflow 네이티브 전송 레이어로 공유 Truthound 결과 푸시
- 기본 확인 XCom 키는 `data_quality_result`입니다.
- 센서와 콜백은 로그만으로 상태를 재구성하는 대신 문서화된 직렬화된 페이로드를 사용해야 합니다.
- 다운스트림 태스크는 다른 어댑터에 사용된 동일한 표준 상태, 카운트 및 메타데이터 필드를 읽을 수 있습니다.

## 서페이스 설정

| 설정 영역 | Airflow 경계 |
|-------------|------------------|
| 원본 위치 | `data_path=` 또는 `sql=` |
| credentials | `connection_id=` 및 Airflow 연결 메타데이터 |
| 실행 엔진 | `engine_name=` 또는 기본 Truthound 경로 |
| 시간 초과 및 엄격함 | `timeout_seconds` 및 작업별 설정과 같은 운영자 구성 |
| 결과 전송 | `xcom_push_key=` 및 콜백 배선 |

## Zero-Config 커버하는 것

- 로컬 파일 경로는 Airflow 연결이 필요하지 않습니다.
- Truthound은 기본 엔진으로 남아 있습니다.
- 생략된 지속성은 ephemeral을 유지한다.
- 공유 프리플라이트는 실행 전에 계속 실행됩니다.

**not**을 포함하는 것:

- Airflow 연결 없이 SQL 실행
- 표준 Airflow 패턴 외부 비밀 발견
- Truthound 작업 공간 동작은 명시적으로 구성하지 않는 한

## 주요 구성 요소

| 구성 요소 | 그것을 위해 사용 |
|-----------|------------|
| `DataQualityCheckOperator` | 행 수준 유효성 검사 및 패스/실패 게이팅 |
| `DataQualityProfileOperator` | 프로파일링 및 형상 검사 |
| `DataQualityLearnOperator` | 베이스라인 데이터로부터 학습 규칙 |
| `DataQualityStreamOperator` | bounded-memory 스트리밍 검사 |
| `DataQualitySensor` / `DeferrableDataQualitySensor` | 계속하기 전에 품질 임계 값을 기다리는 중 |
| `DataQualityHook` / `TruthoundHook` | 소스 로딩 및 연결 인식 실행 |
| SLA 콜백 및 모니터 | 경고, 에스컬레이션 및 경고 라우팅 |

## 운영 환경 적용 방식

- 소스 또는 연결 문제에 대한 실행 및 후크에 연산자를 사용합니다.
- 긴 대기 시간 동안 연기 가능 또는 일정 변경 친화적 인 패턴을 선호합니다.
- XCom 페이로드를 애드혹 직렬화 대신 공유 결과 계약으로 처리하십시오.
- 로컬 파일을 온보딩 경로로 처리하고 연결을 프로덕션 경로로 처리합니다.
- 모든 다운스트림 작업에서 콜백을 복제하는 대신 계속 알림을 보냅니다.

## 운영 체크리스트

- 호환성 매트릭스에서 지원되는 Airflow/Python 튜플을 고정
- 원본 경로에 Airflow 연결이 필요한지 확인
- 반복된 DAG 패턴에 대한 공유 규칙 모듈 사용
- 다운스트림 작업이 의존할 때 명시적인 XCom 키를 선택합니다.
- 긴 대기 시간 동안 지연 가능한 센서 사용
- 콜백 또는 SLA 모니터를 통해 실시간 통화 전에 경고

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 파일 검사가 통과되는 동안 SQL 검사가 실패함 | `connection_id`이 없거나 잘못되었습니다. | Airflow 연결 및 비밀 소스 확인 |
| 다운스트림 작업이 결과를 찾을 수 없음 | `xcom_push_key`은 소비자의 기대와 다릅니다. | 생산자와 소비자에 걸쳐 키를 정렬 |
| 센서 연결 작업자 | 장시간 지속되는 품질 게이트에서의 적극적인 대기 | 가능한 경우 연기할 수 있는 센서로 전환 |
| DAG에서 경고가 일치하지 않음 | 콜백은 애드혹으로 설정됨 | 콜백 체인을 중앙 집중화하고 재사용 |

## 다음 읽기

- [설치와 호환성](install-compatibility.md)
- [연결과 시크릿](connections-secrets.md)
- [DAG 패턴](dag-patterns.md)
- [오퍼레이터](operators.md)
- [훅](hooks.md)
- [센서와 트리거](sensors.md)
- [XCom과 결과 데이터](xcom-result-payloads.md)
- [SLA와 콜백](sla.md)
- [관측성과 알림](observability-alerting.md)
- [활용 예제](recipes.md)
- [문제 해결](troubleshooting.md)
