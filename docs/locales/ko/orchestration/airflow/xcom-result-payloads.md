---
title: "Airflow XCom 및 결과 페이로드"
---

# Airflow XCom 및 결과 페이로드

Truthound은 Airflow 전용 결과 형식을 발명하지 않습니다. Airflow 작업은 공유 결과 페이로드를 XCom에 푸시하므로 나머지 저장소는 호스트 간에 하나의 직렬화 계약을 유지할 수 있습니다.

## 대상 독자

- 다운스트림 작업에서 유효성 검사 출력을 읽는 DAG 작성자
- 플랫폼 팀은 슬랙, PagerDuty 또는 XCom 데이터 주위에 감사 보고를 구축합니다.
- 작업이 통과되었지만 여전히 경고를 내보낸 이유를 디버깅하는 연산자

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- 다운스트림 Airflow 작업은 검사 결과가 필요합니다.
- `xcom_push_key`에 대해 알아보고 싶습니다.
- 크로스호스트 보고 경로는 안정적인 페이로드 모양을 기대합니다.

## 사전 요구 사항

- Airflow 연산자는 기본 XCom 동작으로 구성
- 공유 런타임 결과 계약에 익숙함
- 어떤 XCom 키를 읽을지 아는 다운스트림 작업

## 최소 구성으로 시작하기

검사의 기본 XCom 키는 `data_quality_result`입니다.

```python
from airflow.decorators import task
from truthound_airflow import DataQualityCheckOperator

quality_task = DataQualityCheckOperator(
    task_id="check_users",
    data_path="/opt/airflow/data/users.parquet",
    rules=[{"column": "id", "check": "not_null"}],
)

@task
def summarize(result: dict):
    return {
        "status": result.get("status"),
        "failures": result.get("failure_count"),
    }

summarize(quality_task.output)
```

기존 DAG 표준이 이미 존재하는 경우 사용자 지정 키를 설정할 수도 있습니다.

```python
DataQualityCheckOperator(
    task_id="check_users",
    data_path="/opt/airflow/data/users.parquet",
    rules=[{"column": "id", "check": "not_null"}],
    xcom_push_key="quality_gate_result",
)
```

## 운영 환경 적용 방식

Airflow 결과 표면을 두 개의 레이어로 생각하십시오.

| 계층 | 목적 | 소유자 |
|------|---------|-------|
| 공유 결과 페이로드 | 상태, 카운트, 메타데이터, 정규화된 세부 정보 | Truthound 공유 런타임 |
| Airflow 수송 | 하부 작업에 페이로드가 노출되는 위치 및 방법 | Airflow 운영자 / XCom |

권장된 관행:

- 다운스트림 작업에서 문서화된 키만 읽기
- DAG 버전 전반에 걸쳐 사용자 지정 XCom 키 안정 유지
- 공유 페이로드를 재구성하기보다는 경고 입력을 직렬화합니다.
- 알림에는 요약을 담고 상세 내용은 로그나 산출물에 보관하세요

전형적인 소비자:

- 계속 진행할지 여부를 결정하는 지점 운영자
- alert 콜백이 실패로 알림으로 전환됨
- 웨어하우스 또는 로그 싱크에 요약을 작성하는 감사 작업

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 다운스트림 작업을 찾을 수 없습니다. | XCom 키 불일치 | 운영자에 `xcom_push_key` 확인 |
| 호스트마다 페이로드 모양 차이 | 사용자 정의 직렬화기가 문서화된 경로 외부에 추가되었습니다. | 공유 직렬화를 통해 경로 |
| 알림 미스 세부 정보 | 다운스트림 코드는 Airflow 작업 상태만 읽습니다. | serialized Truthound 탑재량을, 다만 성공/실패 읽으십시오 |
| XCom 너무 시끄럽다 | 모든 단계에서 세부 사항이 푸시됩니다. | 경고 요약 및 필요한 경우에만 원시 세부 정보 유지 |

## 관련 페이지

- [Airflow 개요](index.md)
- [오퍼레이터](operators.md)
- [공유 결과 직렬화](../common/result-serialization.md)
- [Airflow 관찰 및 경고](observability-alerting.md)
