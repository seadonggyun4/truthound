---
title: "dbt 매크로 및 운영"
---

# dbt 매크로 및 운영

Truthound은 제네릭 테스트와 호출 가능한 매크로를 모두 제공합니다. 제네릭 테스트는 모델과 소스의 일반적인 진입점입니다. 매크로는 CI 또는 로컬 개발에서 연기 테스트, 디버깅, 운영 요약 및 임시 실행에 가장 유용합니다.

## 이 페이지를 사용해야 하는 사람

- `dbt run-operation` 워크플로가 필요한 분석 엔지니어
- 컴파일된 SQL 또는 웨어하우스 관련 동작을 디버깅하는 관리자
- CI 사업자 선제 dbt 연기 검사 배선

## 코어 매크로

이 패키지는 `packages/dbt/macros/truthound_check.sql`에서 세 개의 기본 매크로를 노출합니다.

### `truthound_check(model, rules, options={})`

관계에 대한 그룹화된 유효성 검사 규칙을 실행합니다.

```sql
{{ truthound_check(
    ref('dim_users'),
    [
      {"column": "id", "check": "not_null"},
      {"column": "id", "check": "unique"},
      {"column": "email", "check": "email_format"}
    ],
    {"limit": 100}
) }}
```

여러 규칙을 번들로 묶는 하나의 모델 수준 품질 게이트를 원할 때 이 기능을 사용하십시오.

### `truthound_summary(model, rules, options={})`

하나 이상의 규칙에 대한 요약 스타일 출력을 생성하며, 이는 작업자 연기 및 인간 검사에 유용합니다.

```sql
{{ truthound_summary(
    ref('dim_users'),
    [
      {"column": "email", "check": "not_null"}
    ],
    {"limit": 50}
) }}
```

### `truthound_profile(model, columns=none, options={})`

관계 또는 선택된 열 집합에 대한 프로파일 스타일 출력을 빌드합니다.

```sql
{{ truthound_profile(
    ref('fct_orders'),
    columns=["order_id", "status", "total_amount"],
    options={"limit": 100}
) }}
```

## `run-operation` 엔트리 포인트

이 매크로는 작동 연기 테스트를 위해 의도되었습니다.

### `run_truthound_check`

```bash
dbt run-operation run_truthound_check --args '{
  "model_name": "dim_users",
  "rules": [{"column": "email", "check": "email_format"}],
  "options": {"limit": 50}
}'
```

### `run_truthound_summary`

```bash
dbt run-operation run_truthound_summary --args '{
  "model_name": "dim_users",
  "rules": [{"column": "email", "check": "not_null"}],
  "options": {"limit": 50}
}'
```

퍼스트 파티 스위트는 이러한 매크로를 사용하여 패키지 로직이 컴파일뿐만 아니라 실제 웨어하우스에서 작동한다는 것을 증명합니다.

## 창과 증대 조수

이 패키지는 `truthound_window.sql`의 창 도우미도 노출합니다.

- `truthound_window_predicate(options={})`
- `truthound_windowed_check(model, rules, options={})`
- `truthound_incremental_check(model, rules, options={})`

이러한 도우미는 항상 전체 관계 대신 경계 시간 창 또는 최근 행의 하위 집합만 유효성 검사하려는 프로젝트에 적합합니다.

## 일반적으로 통과 할 옵션

정확한 옵션 처리는 대상 매크로에 따라 다르지만 가장 일반적인 패턴은 다음과 같습니다.

- `limit`: 캡 결과 출력
- `where`: 필터링된 슬라이스만 유효성 검사
- `sample_size`: 큰 관계의 부분 집합 샘플
- `fail_on_first`: 초기 실패에 대한 단락

CI에서 옵션을 결정론적으로 유지하여 유효성 검증이 재현 가능합니다.

## 어댑터 디스패치

Truthound은 `truthound_utils.sql` 및 관련 매크로 내부에서 `adapter.dispatch`을 많이 사용합니다. SQL 세부 정보는 웨어하우스에 따라 다르기 때문에이 문제가됩니다.

- 정규 표현식 함수는 다릅니다
- 안전한 캐스트는 다릅니다.
- %는 다릅니다
- 샘플링 및 제한은 다릅니다.

결과적으로, 공개 매크로 이름은 안정적인 상태로 유지되며 컴파일된 SQL은 어댑터에 의해 변경됩니다.

## 운영 지침

- 일반 프로젝트 작성을 위해 `schema.yml`에서 일반적인 테스트를 선호합니다.
- 오퍼레이터 스모크 테스트와 정기 요약에는 `run-operation` 매크로를 사용하며,
  proof-of-life 실행을 실행합니다.
- 규칙 사전을 검증하는 관계에 가깝게 유지; 비즈니스 매장 방지
  깊이 간접적인 매크로 체인의 중요한 규칙.

## 볼 실패 모드

- `test_truthound_* is undefined`
  패키지가 설치되지 않았거나 테스트가 지속적으로 패키지에 한정되지 않았습니다.
- 컴파일은 성공하지만 실행은 실패함
  웨어하우스 관련 SQL 경로가 컴파일되었지만 어댑터별 런타임 동작에 충돌했습니다.
- 요약 또는 프로필 SQL은 하나의 웨어하우스에 실패
  최상위 매크로가 아닌 어댑터 배포 유틸리티 매크로를 확인합니다.

## 관련 페이지

- [패키지 설정](package-setup.md)
- [범용 테스트](generic-tests.md)
- [어댑터 동작](adapter-behavior.md)
- [CI와 기본 검증 스위트](ci-first-party-suite.md)
