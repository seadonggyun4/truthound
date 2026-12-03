---
title: "Airflow 활용 예제"
---

# Airflow 활용 예제

## 파일 Smoke 체크

Airflow 통합이 올바르게 설치되었는지 검증할 때 이 방법을 먼저 사용하십시오.

```python
from truthound_airflow import DataQualityCheckOperator

DataQualityCheckOperator(
    task_id="smoke_check_users",
    data_path="/opt/airflow/data/users.parquet",
    rules=[{"column": "user_id", "type": "not_null"}],
)
```

## 품질에 대한 다운스트림 작업

다운스트림 작업이 업스트림 데이터 세트가 통과율 임계값을 충족할 때까지 기다려야 하는 경우 센서를 사용합니다.

## SQL에 대한 Airflow 연결을 재사용

SQL 액세스를 후크 또는 명시적 연산자 매개 변수에 유지하고 Airflow이 정상적인 연결 모델을 통해 자격 증명을 관리 할 수 있도록하십시오.

## 규칙을 시행하기 전에 프로필

Truthound을 기존 DAG에 채택할 때 먼저 `DataQualityProfileOperator`을 실행하면 첫 번째 롤아웃이 실패로 닫히지 않습니다.

## 작업을 다시 작성하지 않고 SLA 경고 추가

콜백과 모니터를 모든 운영자 몸에 사용자 지정 경고 논리를 구축하는 대신 첨부합니다.

## 운영 롤아웃을 위한 권장 시퀀스

1. 지역-경로 연기 점검
2. 연결 지원 소스 검사
3. XCom 및 결과 소비자 검증
4. 센서 또는 SLA 게이팅
5. DAG-Wide 롤아웃
