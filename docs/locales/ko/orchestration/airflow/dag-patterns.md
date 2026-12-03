---
title: "Airflow의 DAG 본"
---

# Airflow의 DAG 본

Truthound은 DAG 자체에서 유효성 확인 경계가 명백한 경우 Airflow에서 가장 잘 작동합니다. 게시하기 전에 유효성을 검사하거나 팬 아웃 전에 유효성을 검사하거나 구체화 단계 후에 유효성을 검사합니다. 이 페이지는이 저장소에서 내보낸 Airflow 운영자, 센서 및 콜백에 깔끔하게 매핑되는 패턴을 문서화합니다.

## 대상 독자

- 품질 검사가 속한 위치를 결정하는 DAG 작성자
- 일회성 검사를 반복 가능한 DAG 템플릿으로 전환하는 플랫폼 팀
- 실패 및 에스컬레이션 동작 표준화

## 사용 시점

팀이 요청할 때 이 페이지를 사용하십시오:

- 품질 작업은 변환 전이나 후에 실행해야합니까?
- 체크가 제대로 실패하거나, 경고를 하거나, 다운스트림 작업을 게이트해야 합니까?
- 스트리밍, 프로파일링 또는 학습 단계가 DAG에 어떻게 적합합니까?

## 사전 요구 사항

- Airflow 작업 배치
- `DataQualityCheckOperator` 및 `DataQualitySensor`에 대한 친숙함
- 로컬 경로, URI 또는 SQL 관계와 같은 지원되는 소스 모양

## 최소 구성으로 시작하기

가장 일반적인 패턴은 validity-after-load이며, 다음 단계를 수행합니다.

```python
from airflow import DAG
from airflow.operators.empty import EmptyOperator
from truthound_airflow import DataQualityCheckOperator

with DAG("validated_publish", schedule="@daily", catchup=False) as dag:
    load_curated = EmptyOperator(task_id="load_curated")

    validate_curated = DataQualityCheckOperator(
        task_id="validate_curated",
        data_path="/opt/airflow/data/curated/users.parquet",
        rules=[
            {"column": "id", "check": "not_null"},
            {"column": "email", "check": "unique"},
        ],
    )

    publish = EmptyOperator(task_id="publish")

    load_curated >> validate_curated >> publish
```

두 번째 일반적인 패턴은 팬이 더 넓어지기 전에 품질 게이팅입니다.

```python
from truthound_airflow import DataQualitySensor

wait_for_quality = DataQualitySensor(
    task_id="wait_for_quality",
    data_path="/opt/airflow/data/curated/users.parquet",
    rules=[{"column": "id", "check": "not_null"}],
)
```

## 운영 환경 적용 방식

이러한 호스트 네이티브 도형을 기본 결정 테이블로 사용합니다.

| 패턴 | 언제 사용 | 추천된 표면 |
|--------|-------------|---------------------|
| 검증 후 로드 | 이미 구현된 데이터를 | `DataQualityCheckOperator` |
| gate-before-publish (게시하기 전에) | 다운스트림 태스크는 임계값을 넘지 않는 한 실행되어서는 안 된다. | `DataQualitySensor` 또는 `DeferrableDataQualitySensor` |
| 프로필-전-튜닝 | 새 데이터 세트 또는 마이그레이션에 대해 배우고 있습니다. | `DataQualityProfileOperator` |
| Learn-then-freeze 학습-그 때-동결 | 안정적인 데이터로부터 기본 규칙을 원하는 경우 | `DataQualityLearnOperator` |
| 바인드 메모리 스트림 유효성 검사 | 입력이 크거나 연속적입니다. | `DataQualityStreamOperator` |

권장 수명 주기:

1. 소스를 구체화하거나 가져오기
2. 실행 전 검사 가능 Truthound 운영자 또는 센서 실행
3. XCom 및 로그에 공유 결과 페이로드를 방출
4. 결과 계약을 기반으로 브랜치, 실패 또는 게시

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| DAG는 마이그레이션 중에 너무 일찍 실패합니다. | 여전히 알려진 문제가 있는 데이터에 사용되는 하드 실패 연산자 | 경고 모드 롤아웃을 사용하거나 마이그레이션 브랜치를 분리 |
| 너무 오래 작업 블록 | 센서가 적극적인 간격으로 활성 대기 중 | 긴 대기 시간 동안 지연 가능한 센서를 선호 |
| DAGs를 통해 복제된 로직 | 규칙은 많은 업무에 있는 ad hoc 끼워넣어진다 | 공유 규칙 세트를 가져온 Python 모듈로 이동 |
| 하나의 잘못된 데이터 세트가 관련 없는 브랜치를 중지합니다. | 그래프에서 유효성 검사가 너무 높게 배치됩니다. | 데이터를 소유한 브랜치에 더 가까이 체크를 이동 |

## 관련 페이지

- [Airflow 개요](index.md)
- [오퍼레이터](operators.md)
- [센서와 트리거](sensors.md)
- [활용 예제](recipes.md)
- [운영 준비 점검](../production-readiness.md)
