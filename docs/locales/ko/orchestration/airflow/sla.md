---
title: "Airflow의 SLA 및 콜백"
---

# Airflow의 SLA 및 콜백

Airflow은 SLA와 경고 동작을 품질 검사에 연결하는 자연스러운 장소입니다. 자사 패키지는 통화 응답 배선과 DAG 동작을 Airflow 내에 유지하면서 미터법 정의 및 위반 시맨틱을 공유합니다.

## SLAConfig

품질 작업 또는 품질이 지정된 DAG 단계에 대해 허용 가능한 지연 시간 및 고장 봉투를 정의하려면 `SLAConfig`을 사용하십시오.

```python
from truthound_airflow import SLAConfig

config = SLAConfig(
    max_failure_rate=0.01,
    max_execution_time_seconds=300.0,
)
```

일반적인 질문은이 답변 :

- 퀄리티 높은 작품은 언제 볼 수 있을까요?
- 콜백은 어떤 경우에 경고를 보내고 어떤 경우에 오류를 발생시켜야 하나요?
- 어떻게 높은 심각도의 품질 회귀를 라우팅합니까?

## SLAMetrics

`SLAMetrics`은 모니터가 평가하는 공유 메트릭 페이로드입니다. Airflow 및 기타 호스트에서 동일한 핵심 논리를 사용할 수 있습니다.

## SLAViolation

`SLAViolation` 및 `SLAViolationType`은 콜백 및 모니터가 소비하는 구조화된 출력입니다.

## SLAMonitor

`SLAMonitor`은 구성된 SLA 계약에 대해 기록된 결과를 평가합니다.

```python
from truthound_airflow import SLAMonitor, SLAConfig

monitor = SLAMonitor(
    config=SLAConfig(
        max_failure_rate=0.05,
        max_execution_time_seconds=600.0,
    )
)
```

## 콜백 유형

Airflow 패키지는 여러 콜백 도우미를 노출:

- `DataQualitySLACallback`
- `QualityAlertCallback`
- `CallbackChain`

구조화된 위반 정보를 Airflow 네이티브 경고 동작에 매핑하는 데 사용합니다.

## 레지스트리 지원

`SLARegistry`은 여러 DAG가 인라인으로 다시 선언하는 대신 명명된 SLA 정의를 공유하도록 할 때 유용합니다.

## Airflow 패턴

```python
from truthound_airflow import DataQualityCheckOperator, DataQualitySLACallback, SLAConfig

sla_callback = DataQualitySLACallback(
    sla_config=SLAConfig(max_failure_rate=0.02, max_execution_time_seconds=300),
)

check = DataQualityCheckOperator(task_id="quality_check", data_path="users.parquet")
```

중요한 설계 규칙은 콜백이나 모니터에서 연산자와 정책 에스컬레이션의 규칙 실행을 유지하는 것입니다.

## 함께 읽을 문서

- [오퍼레이터](operators.md)
- [활용 예제](recipes.md)
- [문제 해결](troubleshooting.md)
