---
title: "Airflow 관측성과 알림"
---

# Airflow 관측성과 알림

Airflow은 종종 Truthound 결과가 작동 신호가 되는 곳입니다. Airflow 패키지는 호스트 네이티브 콜백 및 모니터링 표면을 제공하므로 팀은 이미 작업 및 DAG 상태에 사용하는 것과 동일한 경고 채널을 통해 유효성 검사 오류를 라우팅할 수 있습니다.

## 대상 독자

- 온 콜 운영자 및 플랫폼 팀
- 경고 및 실패 신호를 콜백에 배선하는 DAG 작성자
- 파이프라인 전반에서 메트릭 및 경고 페이로드 표준화

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- 유효성 검사 실패로 운영 알림을 보내야 합니다.
- 경고 전용 검사는 여전히 가시성이 필요합니다.
- Airflow-native 콜백을 공유하려면 Truthound 결과가 필요합니다.

## 사전 요구 사항

- Airflow 콜백 또는 경고 컨벤션 작업
- 지원되는 Truthound Airflow 연산자
- 팀의 경고 vs 실패 정책

## 최소 구성으로 시작하기

품질 작업에 콜백을 첨부:

```python
from airflow import DAG
from truthound_airflow import DataQualityCheckOperator, DataQualitySLACallback

with DAG("quality_alerts", schedule="@daily", catchup=False) as dag:
    validate_users = DataQualityCheckOperator(
        task_id="validate_users",
        data_path="/opt/airflow/data/users.parquet",
        rules=[{"column": "id", "check": "not_null"}],
        on_failure_callback=DataQualitySLACallback(),
    )
```

복합 정책의 경우 DAG 코드에서 논리를 복제하는 대신 체인 콜백을 사용합니다.

```python
from truthound_airflow import CallbackChain, DataQualitySLACallback, QualityAlertCallback

callback_chain = CallbackChain(
    callbacks=[DataQualitySLACallback(), QualityAlertCallback()]
)
```

## 운영 환경 적용 방식

내구성이 뛰어난 Airflow 경고 설계는 우려 사항을 분리합니다.

| 관심 | 추천된 표면 |
|--------|----------------------|
| task-local 실패 라우팅 | `on_failure_callback` |
| 품질에 따른 경고 정책 | `DataQualitySLACallback` 또는 `QualityAlertCallback` |
| 여러 싱크 | `CallbackChain` |
| 원시 카운트 및 메타데이터 | XCom/logs에서 공유 결과 페이로드 |

추천된 운영 체크리스트:

- 어떤 검사가 실패하고 어떤 경고가 있는지 정의하십시오.
- 경로 실패 콜백은 팀이 이미 모니터링하는 동일한 목적지로 전달됩니다.
- 경고 텍스트를 짧게 유지하고 세부 정보를 위해 DAG 실행으로 다시 연결하십시오.
- 나중에 로그를 긁는 대신 콜백 계층에서 메트릭을 내보냅니다.

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 경고는 보이지 않습니다. | 오직 하드 실패만이 콜백 논리를 트리거합니다. | 경고 인식 콜백 또는 메트릭 싱크 추가 |
| 알림 복제 | 작업 콜백과 DAG 레벨 콜백은 모두 동일한 경고를 발산합니다. | 최종 경고 방출을 위해 소유자 한 명 선택 |
| alert 데이터 세트 컨텍스트가 부족합니다. | 콜백은 Airflow 작업 상태 만 읽습니다. | 공유 결과 페이로드에서 풍부하게 |
| 운영자는 성공하지만 호출은 여전히 호출됩니다. | 경고/실패 정책이 콜백 코드에서 혼합되어 있습니다. | 심각도 매핑을 명시적이고 문서화 |

## 관련 페이지

- [Airflow 개요](index.md)
- [SLA와 콜백](sla.md)
- [Airflow XCom 및 결과 페이로드](xcom-result-payloads.md)
- [엔터프라이즈 알림](../enterprise/notifications.md)
