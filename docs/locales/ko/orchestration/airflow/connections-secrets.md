---
title: "Airflow 연결과 시크릿"
---

# Airflow 연결과 시크릿

Truthound의 Airflow 통합은 두 번째 비밀 레지스트리를 발명하는 대신 Airflow의 연결 모델을 따르도록 설계되었습니다. `DataQualityHook`은 소스에 자격 증명이 필요할 때 연결 백업 실행을 해결하며 로컬 파일 온보딩은 제로 구성을 유지합니다.

## 대상 독자

- DAG에 걸쳐 연결 ID를 표준화하는 Airflow명의 운영자
- 로컬 파일 유효성 검사에서 웨어하우스 지원 유효성 검사로 전환하는 팀
- Truthound이 자격 증명을 읽어야 할 곳을 결정하는 플랫폼 엔지니어

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- DAG가 `data_path=`에서 `sql=`로 이동
- Postgres, Snowflake 또는 다른 연결 지원 소스에서 유효성 검사 읽기
- 당신은 Airflow 변수와 비밀 백엔드가 진실의 원천으로 남아 있기를 원합니다.

## 사전 요구 사항

- `truthound-orchestration[airflow]`가 Airflow 작업자에 설치되어 있어야 합니다.
- 대상 시스템에 사용할 수 있는 Airflow 연결
- `data_path=` 또는 `sql=`을 Truthound 운영자 또는 센서로 전달하는 DAG

## 최소 구성으로 시작하기

SQL 실행에 자격 증명이 필요한 경우 기본 연결 계약을 사용합니다.

```python
from airflow import DAG
from truthound_airflow import DataQualityCheckOperator

with DAG("warehouse_quality", schedule="@daily", catchup=False) as dag:
    validate_users = DataQualityCheckOperator(
        task_id="validate_users",
        sql="select * from analytics.dim_users",
        connection_id="warehouse_primary",
        rules=[
            {"column": "id", "check": "not_null"},
            {"column": "email", "check": "email_format"},
        ],
    )
```

훅-퍼스트 로딩을 위해서는, 동일한 연결 경계를 명시적으로 사용합니다:

```python
from truthound_airflow import DataQualityHook

hook = DataQualityHook(connection_id="warehouse_primary")
data = hook.load_data(sql="select * from analytics.dim_users")
```

## 운영 환경 적용 방식

Airflow 연결을 자격 증명의 제어 평면으로 취급하고 Truthound을 검증 의미론에 중점을 둡니다.

| 관심 | Airflow 바운더리 | 이유 |
|--------|-------------------------------|-----|
| 데이터 웨어하우스 접속 자격 증명 | Airflow 연결 | 기존 접근 정책과 자격 증명 교체 절차 재사용 |
| 런타임 플래그 | DAG 코드 또는 env vars | DAG로 변경 사항 유지 |
| 토큰 또는 암호 저장 | 비밀 백엔드 또는 마스크 엑스트라 | DAG 정의에서 인라인 비밀을 피합니다. |
| 검증 규칙 | DAG 코드 또는 가져온 규칙 모듈 | 코드 리뷰에서 품질 인텐트를 표시 |

추천된 롤아웃 순서:

1. 로컬 파일을 먼저 검사
2. `connection_id`은 원본이 필요한 경우에만 소개합니다.
3. 프로덕션에서 SQL 검사를 활성화하기 전에 Airflow 백엔드로 비밀을 이동하십시오.
4. 작업자와 센서에 동일한 연결 ID를 유지하여 분할 라우팅 방지

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 연산자는 `data_path`과 함께 작동하지만 `sql`와 함께 실패합니다. | Airflow 연결 없음 | `connection_id`을 추가하고 연결이 존재하는지 확인 |
| 검증이 예기치 않게 네트워크 액세스를 시도함 | 연결 기반 URI 또는 SQL 경로가 데이터 소스 해석로 검색되었습니다. | 작업 인수에서 소스 모양 확인 |
| 직원들의 다양한 비밀 | 환경 전용 자격 증명이 동기화되지 않음 | Airflow 연결 또는 비밀 백엔드로 이동 |
| 동일한 웨어하우스를 사용하는 작업마다 결과가 다릅니다. | 다른 환경에서 두 개의 연결 ID 포인트 | 환경에 따라 연결 이름 표준화 |

## 관련 페이지

- [Airflow 개요](index.md)
- [훅](hooks.md)
- [설치와 호환성](install-compatibility.md)
- [런타임 소스 공유 해상도](../common/source-resolution.md)
- [엔터프라이즈 비밀 값 관리](../enterprise/secrets.md)
