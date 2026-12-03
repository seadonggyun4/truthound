---
title: "dbt 검색 결과 Materialization"
---

# dbt 검색 결과 Materialization

Truthound의 dbt 패키지는 표준 dbt 테스트 결과와 매크로 기반 요약 출력이라는 두 가지 결과 서페이스를 노출합니다. 이러한 분할을 이해하는 것이 빌드 게이트 및 보고 서페이스로 dbt을 사용하는 핵심입니다.

## 대상 독자

- `dbt test` 및 `run-operation`을 사용하는 팀
- CI 소유자가 어떤 명령이 검증 스위트에 속하는지 결정합니다.
- 테스트 의미의 손실 없이 요약을 원하는 분석 엔지니어

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- 빌드는 품질 규칙에 실패해야 하지만 읽을 수 있는 요약도 내야 합니다.
- 파이프라인은 모델에서 ad hoc 품질 보고서가 필요합니다.
- 연산자는 게이트 동작을 요약 동작과 분리하려고 합니다.

## 사전 요구 사항

- Truthound 패키지는 dbt에 설치
- `run_truthound_check` 및 `run_truthound_summary`에 대한 친숙함
- 대상 웨어하우스에서 사용할 수있는 컴파일 된 모델

## 최소 구성으로 시작하기

빌드 게이팅에 `dbt test` 사용:

```bash
dbt test --select test_model_valid
```

요약 스타일 출력은 `run-operation`을 사용하십시오:

```bash
dbt run-operation run_truthound_summary --args '{
  "model_name": "test_reference_model",
  "rules": [{"column": "name", "check": "not_null"}],
  "options": {"limit": 50}
}'
```

## 운영 환경 적용 방식

두 가지 요소를 의도적으로 사용:

| 표면 | 가장 적합 |
|--------|----------|
| `dbt test` | 하드 빌드 게이트, 경고, CI 상태 |
| `run_truthound_check` | 연기 검사 또는 스크립트 검증 |
| `run_truthound_summary` | 사람이 읽을 수 있는 요약 및 운영자 진단 |

추천 체크리스트:

- `dbt test`을 표준 통과/실패 계약으로 사용
- 진단용 요약 매크로를 사용, 유일한 게이트는 사용 안 함
- 패키지 동작이 변경될 때 CI에서 매크로 연기 커버리지 유지

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 요약은 작동하지만 빌드 게이트는 작동하지 않습니다. | 매크로만 사용 중 | `schema.yml`에 패키지 인증 테스트 추가 |
| 빌드 실패하지만 요약은 괜찮습니다 | 심각도 정책은 테스트와 매크로 간에 다릅니다. | 롤아웃 인텐트를 명시적으로 정렬 |
| 요약 한 웨어하우스에서 매크로 나누기 | 런타임 SQL 동작은 백엔드에 특정됩니다. | 지원되는 대상에서 자사 스위트 검증 |

## 관련 페이지

- [dbt 개요](index.md)
- [매크로와 작업](macros.md)
- [CI와 기본 검증 스위트](ci-first-party-suite.md)
