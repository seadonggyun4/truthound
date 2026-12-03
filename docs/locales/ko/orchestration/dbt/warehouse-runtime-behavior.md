---
title: "dbt 웨어하우스 런타임 동작"
---

# dbt 웨어하우스 런타임 동작

dbt 어댑터는 로컬 DataFrames이나 파일 경로가 아닌 컴파일된 관계를 확인합니다. 이것이 이 저장소에서 dbt와 Python 오케스트레이션 어댑터의 정의 런타임 차이입니다.

## 대상 독자

- 분석 엔지니어가 dbt이 올바른 호스트인지 여부를 결정합니다.
- 어댑터 디스패치 또는 웨어하우스별 SQL 디버깅 팀
- dbt 동작을 Airflow, Dagster 또는 Prefect과 비교하는 연산자

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- 팀은 dbt 내에서 제로 구성 로컬 파일 동작을 기대합니다.
- 웨어하우스별 SQL 차이가 어댑터에 나타납니다.
- dbt 어댑터가 실제로 검증하는 것을 이해해야합니다.

## 사전 요구 사항

- Truthound 패키지를 사용하는 dbt 프로젝트
- 작업 프로필 및 목표
- dbt 모델, 소스 및 `adapter.dispatch`에 대한 친숙성

## 최소 구성으로 시작하기

유효성 검사 대상은 항상 dbt이 컴파일할 수 있는 관계입니다.

```yaml
models:
  - name: test_orders_model
    tests:
      - truthound.truthound_check:
          rules:
            - column: order_id
              check: not_null
            - column: total_amount
              check: non_negative
```

애드혹 실행을 위해, 컴파일된 관계에 대하여 `run-operation`을 사용하라:

```bash
dbt run-operation run_truthound_check --args '{
  "model_name": "test_model_valid",
  "rules": [{"column": "id", "check": "not_null"}],
  "options": {"limit": 50}
}'
```

## 운영 환경 적용 방식

주요 런타임 차이:

| 주제 | dbt 어댑터 동작 |
|------|----------------------|
| 데이터 타겟 | 컴파일된 모델 또는 소스 관계 |
| 원본 해상도 | 로컬 DataFrame 또는 파일 경로 실행 없음 |
| 실행 엔진 | dbt 및 어댑터 파견을 통해 웨어하우스 SQL |
| 결과 전송 | dbt 시험 또는 `run-operation` 산출 |

추천 체크리스트:

- 품질 실행 전에 대상 관계가 존재하는지 확인
- 규칙 어휘가 아닌 dbt에서 웨어하우스 특정 가정을 유지하십시오.
- 지원되는 대상에 대한 동작을 검증하기 위해 퍼스트파티 실행 스위트 사용

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| Python 어댑터의 로컬 경로 예제가 작동하지 않습니다. | dbt은 런타임에 로컬 파일을 검증하지 않습니다. | 이 체크를 Python 호스트 어댑터로 이동 |
| 하나의 웨어하우스에서 컴파일된 SQL이 실패 | 어댑터-dispatched SQL은 백엔드별로 다릅니다. | 컴파일 패리티 및 어댑터 지원 확인 |
| 결과 카운트는 Python 실행과 다릅니다. | 웨어하우스 관계와 지역 샘플은 동일하지 않습니다. | 실제 컴파일 된 관계 비교 |

## 관련 페이지

- [dbt 개요](index.md)
- [어댑터 동작](adapter-behavior.md)
- [CI와 기본 검증 스위트](ci-first-party-suite.md)
