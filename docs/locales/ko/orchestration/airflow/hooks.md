---
title: "Airflow 훅"
---

# Airflow 훅

Hook은 소스 로딩, 연결 처리 및 재사용 가능한 Airflow 측 데이터 액세스 패턴에 적합한 장소입니다. 실행 경로가 순수한 로컬 파일 제로 구성 워크플로가 아닌 경우 특히 중요합니다.

## DataQualityHook

`DataQualityHook`은 당사자 품질 실행을위한 범용 Airflow 후크입니다.

```python
from truthound_airflow import DataQualityHook

hook = DataQualityHook(connection_id="warehouse")
```

다음 경우에 사용하십시오:

- DAG는 이미 Airflow 연결을 통해 소스 액세스를 모델링합니다.
- 운영자 간에 연결 인식 논리를 재사용하려는 경우
- 실행 전에 소스를 정규화할 수 있는 훅 경계가 필요합니다.

## TruthoundHook

`TruthoundHook`은 엔진 선택을 코드로 표시하려는 팀을 위한 명시적인 Truthound-first 훅 경로입니다.

## DataLoader와 DataWriter

`DataLoader` 및 `DataWriter`은 소스 액세스 또는 결과 지속성 패턴이 개별 작업에 포함되는 대신 후크 수준 및 재사용을 유지하도록 하려는 경우에 유용합니다.

## 일반적인 매개 변수

| 매개변수 | 유형 | 설명 |
|-----------|------|-------------|
| `connection_id` | str | Airflow SQL 또는 자격 증명 기반 소스에 대한 연결 ID |
| `engine_name` | str | 기본 Truthound 경로를 사용하지 않을 때 명시적 엔진 오버라이드 |
| `timeout` | int | 소스 액세스 또는 실행을 위한 훅 수준 시간 초과 |
| `retries` | int | 후크 수준 재시도 정책 |

## ConnectionConfig

DAG 코드에 연결 세부 정보를 분산하는 대신 연결 메타데이터를 중앙 집중화하려면 `ConnectionConfig`을 사용하십시오.

## Hooks가 운영자에게 적합한 방법

```python
from truthound_airflow import DataQualityCheckOperator, DataQualityHook

hook = DataQualityHook(connection_id="warehouse")

check = DataQualityCheckOperator(
    task_id="quality_check",
    sql="select * from analytics.users",
    hook=hook,
    rules=[{"column": "id", "type": "not_null"}],
)
```

소스 계약이 Airflow에 속할 때 훅을 사용합니다. 간단한 로컬 경로 또는 이미 정규화된 소스로 충분할 때만 연산자를 사용하십시오.

## 연결 설정 안내

- 표준 Airflow 연결을 만들거나 재사용
- Airflow 관리형 스토리지에 자격 증명 유지
- hook이 DAG 코드에 자격 증명을 삽입하지 않고 데이터 액세스를 매개하도록 합니다.

## 함께 읽을 문서

- [Airflow 개요](index.md)
- [설치와 호환성](install-compatibility.md)
- [문제 해결](troubleshooting.md)
