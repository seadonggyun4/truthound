---
title: "Truthound 에 대한 dbt"
---

# Truthound 에 대한 dbt

Truthound의 dbt 패키지는 `truthound-orchestration 3.x` 제품군의 SQL 우선 멤버입니다. 제작 모델을 dbt으로 유지합니다. `schema.yml`, ad hoc 유효성 검사 및 요약 워크 플로우에 대한 어댑터 디스패치 SQL 및 `run-operation` 진입 점의 일반 테스트.

## 대상 독자

- 두 번째 시스템 도입 없이 공식 데이터 품질 규칙을 사용하려는 dbt 팀
  프로젝트 내부의 오케스트레이션 런타임
- Python 작업 코드보다 선언적 YAML 테스트를 선호하는 분석 엔지니어
- 웨어하우스 전반에 걸쳐 반복 가능한 CI 검증이 필요한 플랫폼 운영자

## dbt 어댑터를 사용할 때

dbt 패키지를 사용할 때:

- 유효성 검사 경계가 이미 모델 또는 소스 중심
- 당신은 CI에서 dbt 네이티브 테스트 실패 및 경고를 원한다
- `adapter.dispatch`을 통한 웨어하우스 인식 SQL 생성이 필요합니다.
- 다른 오케스트레이션과 일치하는 Truthound 규칙 어휘를 유지하려면
  이 저장소에 있는 어댑터

다중 단계 오케스트레이션, 외부 작업 재시도, 스케줄링 또는 dbt 외부 시스템 간 경고 라우팅이 필요할 때 Airflow, Dagster 또는 Prefect를 선호합니다.

## 사전 요구 사항

- 지원되는 어댑터와 함께 설치된 `dbt-core`
- Truthound `packages.yml`에 추가 하 고 `dbt deps`와 함께 가져온
- dbt 타겟 및 관계 지원 모델 또는 소스

## 패키지가 제공하는 것

- `truthound.truthound_check`과 같은 패키지 인증 일반 테스트
- `truthound.truthound_not_null`과 같은 편의 칼럼 테스트
- 요약 및 프로필 스타일 실행을 위한 매크로
- 웨어하우스 관련 SQL 동작이 어댑터 디스패치를 통해 라우팅됨
- CI에서 사용하는 공식 컴파일 및 실행 테스트 픽스처

## 최소 구성으로 시작하기

1. `packages.yml`에 패키지를 추가하십시오.
2. `dbt deps`으로 뛰어
3. 모델 또는 소스에 Truthound 테스트를 첨부합니다.
4. `dbt test`으로 뛰어

```yaml
# packages.yml
packages:
  - package: truthound/truthound
    version: ">=3.0.0,<4.0.0"
```

```yaml
# models/marts/schema.yml
version: 2

models:
  - name: dim_users
    tests:
      - truthound.truthound_check:
          arguments:
            rules:
              - column: id
                check: not_null
              - column: id
                check: unique
              - column: email
                check: email_format
              - column: status
                check: in_set
                values: ["active", "inactive", "pending"]
```

임시 연기 또는 요약 경로가 필요할 때 `run-operation`을 사용하십시오.

```bash
dbt run-operation run_truthound_check --args '{
  "model_name": "test_model_valid",
  "rules": [{"column": "id", "check": "not_null"}],
  "options": {"limit": 50}
}'
```

## 선택 기준

| 요구 사항 | 추천된 dbt 표면 | 이유 |
|------|-------------------------|-----|
| 그룹화된 모델 계약 | `truthound.truthound_check` | 표현 및 패키지 네이티브 |
| 간단한 열 규칙 | `truthound.truthound_not_null`과 같은 편의 테스트 | 소형 YAML |
| ad hoc 연산자 요약 | `run_truthound_summary` | 인간 판독 가능한 진단 |
| CI 패리티 체크 | 공식 검사 모음 | 컴파일 및 실행 레인 모두 검증 |

## 실행 수명 주기

```mermaid
flowchart LR
    A["dbt parses models and tests"] --> B["Truthound generic test or macro resolves"]
    B --> C["Adapter dispatch compiles warehouse-specific SQL"]
    C --> D["Warehouse relation executes"]
    D --> E["dbt test status or run-operation output emitted"]
    E --> F["CI, operators, and summaries consume the result"]
```

## 결과 형식

- `dbt test`은 표준 통과/실패 표면으로 남아 있습니다.
- `run_truthound_check` 및 `run_truthound_summary`은 표적 연기 및 요약 출력을 제공합니다.
- 어댑터는 관계 기반이므로 결과는 로컬 DataFrame 실행이 아닌 웨어하우스 실행을 설명합니다.

## 서페이스 설정

| 설정 영역 | dbt 경계 |
|-------------|--------------|
| 패키지 설치 | `packages.yml` 또는 `dbt deps` |
| 검증 인텐트 | `schema.yml` 일반 테스트 및 규칙 목록 |
| 런타임 대상 | dbt 프로필 및 목표 |
| ad hoc 실행 | `run-operation` 매크로 |
| severity | dbt 테스트 설정(예: `severity: warn`) |

## 운영 환경 적용 방식

가장 신뢰할 수 있는 운영 레이아웃은:

- 모든 곳에서 패키지에 해당하는 테스트 이름
- 그룹화된 품질 게이트를 위한 모델 레벨 `truthound_check`
- 명백한 제약 조건을 위한 컬럼 수준의 편의 테스트
- `severity: warn` 알려진 불량 고정물, 마이그레이션 창 또는 소프트 롤아웃에만 해당
- `dbt test` 및 대상 `run-operation` 연기 검사를 모두 실행하는 CI

## 데이터 모양과 규칙 의미

dbt 어댑터는 컴파일된 SQL 관계에서 작동하므로 다음 사항에 가장 적합합니다.

- dbt 모델
- dbt 소스
- `ref()` 및 `source()`에 의해 참조 된 웨어하우스 테이블 및보기

파이썬 어댑터와 달리 dbt은 런타임에 로컬 파일 경로 또는 메모리 내 데이터 프레임을 해결하지 않습니다. 유효성 검사 대상은 항상 dbt에서 생성 된 관계입니다.

## 다른 어댑터와 공유되는 내용

dbt 패키지는 파이썬 오케스트레이션 어댑터와 동일한 Truthound 규칙 어휘를 사용합니다. 즉, 팀은 다른 파이프 라인에 대해 다른 실행 호스트를 선택하는 동안 동일한 높은 수준의 품질 의도를 유지할 수 있습니다.

크로스 컷팅 런타임 동작은 다음을 참조하십시오.

- [공유 런타임 개요](../common/index.md)
- [사전 점검과 호환성](../common/preflight-compatibility.md)
- [결과 직렬화](../common/result-serialization.md)

## 운영 체크리스트

- 업그레이드 후 패키지에 명시된 테스트 이름 유지
- 패키지 버전이 변경될 때마다 `dbt deps`을 다시 실행
- 실행 패리티 전에 컴파일 패리티 검증
- 의도적인 알려진 나쁜 정착물 또는 롤아웃 창을 위해서만 `severity: warn`를 사용하십시오
- 동작 점검 `run_truthound_check`와 `run_truthound_summary`와 같은 모듬 명령

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 테스트가 정의되지 않음 | 패키지에 해당하는 이름 또는 `dbt deps`단계 누락 | `truthound.truthound_*` 이름을 사용하고 종속성을 새로 고침 |
| Python-adapter 예제가 작동하지 않습니다. | dbt 로컬 파일이 아닌 관계 검증 | 이 워크플로를 Python 호스트 어댑터로 이동 |
| 컴파일은 성공하지만 실행은 실패 | 웨어하우스별 런타임 동작 변경 | 대상에서 퍼스트 파티 실행 스위트를 다시 실행 |

## 추천 읽기 순서

- [패키지 설정](package-setup.md)
- [단일 테스트와 범용 테스트](singular-vs-generic-tests.md)
- [범용 테스트](generic-tests.md)
- [매크로와 작업](macros.md)
- [어댑터 동작](adapter-behavior.md)
- [웨어하우스 런타임 동작](warehouse-runtime-behavior.md)
- [결과 구체화](result-materialization.md)
- [CI와 기본 검증 스위트](ci-first-party-suite.md)
- [패키지 업그레이드 가이드](package-upgrades.md)
- [문제 해결](troubleshooting.md)
