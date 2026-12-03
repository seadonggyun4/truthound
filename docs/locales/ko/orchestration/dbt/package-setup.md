---
title: "dbt 패키지 설정"
---

# dbt 패키지 설정

이 페이지에서는 Truthound을 dbt 프로젝트에 설치하기 위한 지원되는 설정 경로를 다룹니다.

## 대상 독자

- 기존 dbt 저장소에서 Truthound을 채택한 팀
- 패키지 및 어댑터 설치를 표준화하는 플랫폼 엔지니어
- 재현 가능한 컴파일 및 실행 레인이 필요한 CI 관리자

## 사전 요구 사항

- `profiles.yml`이 정상적으로 동작하는 dbt 프로젝트
- 지원된 dbt 핵심과 접합기 조합
- 로컬에서 실행 테스트를 실행할 계획이라면 웨어하우스 연결

현재 오케스트레이션 지원 매트릭스는 [호환성](../compatibility.md)을 참조하십시오.

## dbt 허브에서 설치

```yaml
# packages.yml
packages:
  - package: truthound/truthound
    version: ">=3.0.0,<4.0.0"
```

그런 다음 설치:

```bash
dbt deps
```

## 로컬 개발 설치

이 저장소 내부 작업 또는 로컬 체크아웃 테스트용:

```yaml
packages:
  - local: "../truthound-orchestration/packages/dbt"
```

이것은 `packages/dbt/integration_tests`에 따라 첫 번째 파티 통합 프로젝트에서 사용 하는 동일한 스타일입니다.

## 중요 한 계획

Truthound는 dbt 프로젝트의 기본 규칙을 따릅니다.

- 테스트는 `schema.yml`에 선언합니다.
- 모델을 참조할 때는 `ref()`를 사용합니다.
- 데이터 소스를 참조할 때는 `source()`를 사용합니다.
- `dbt deps`를 실행하면 패키지 매크로를 사용할 수 있습니다.

패키지 자체의 사용자 지정 어댑터 플러그인이 필요하지 않습니다. 그것은 이미 dbt 프로젝트에 의해 사용되는 웨어하우스 어댑터 위에 실행됩니다.

## 추천된 첫 번째 유효성 검사

모델 레벨 그룹화 테스트로 시작하십시오.

```yaml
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
```

다음 실행:

```bash
dbt test --select dim_users
```

## 프로파일 및 실행 환경

Truthound은 dbt 프로파일 처리를 대체하지 않습니다. 그것은 기대 :

- 프로젝트 프로필 이름이 존재합니다.
- 선택된 대상은 유효함
- 설치될 웨어하우스 접합기

저장소의 퍼스트 파티 실행 스위트는 프로젝트 로컬 `profiles.yml`과 함께 실행되므로 CI가 컴파일 및 웨어하우스 실행을 결정적으로 검증할 수 있습니다.

## 패키지 검증 테스트 이름

가장 안전한 패턴은 패키지 이름으로 일반 및 편의 테스트를 자격을 부여하는 것입니다.

- `truthound.truthound_check`
- `truthound.truthound_not_null`
- `truthound.truthound_unique`

이것은 테스트 해상도를 명확하게 하고 다중 패키지 프로젝트에서 혼란을 피합니다.

## 운영 환경 적용 방식

성숙한 배포를 위해:

- 패키지 버전 범위를 의도적으로 고정
- 로컬 워크플로우뿐만 아니라 CI에서 `dbt deps` 유지
- 컴파일 전용 및 실행-웨어하우스 경로 모두 테스트
- 프로젝트 전반에 걸쳐 지속적으로 패키지에 해당하는 테스트 이름 선호

## 관련 페이지

- [범용 테스트](generic-tests.md)
- [매크로와 작업](macros.md)
- [CI와 기본 검증 스위트](ci-first-party-suite.md)
