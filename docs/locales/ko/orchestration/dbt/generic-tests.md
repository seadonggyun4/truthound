---
title: "dbt 일반 테스트"
---

# dbt 일반 테스트

Truthound의 주요 dbt 제작면은 일련의 일반적인 테스트입니다. 로직을 별도의 SQL 파일이나 Python 오케스트레이션 코드로 이동하는 대신 모델 계약 옆에 유효성 검사를 유지할 수 있습니다.

## 빠른 모델 수준 예제

```yaml
version: 2

models:
  - name: test_model_valid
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
              - column: user_uuid
                check: uuid_format
              - column: url
                check: url_format
```

## 열 수준의 편의 테스트

Truthound는 또한 일반적인 케이스를 위한 shorthand 시험을 발송합니다:

```yaml
columns:
  - name: id
    tests:
      - truthound.truthound_not_null
      - truthound.truthound_unique

  - name: email
    tests:
      - truthound.truthound_email_format

  - name: age
    tests:
      - truthound.truthound_range:
          arguments:
            min: 0
            max: 150
```

## 지원하는 규칙 유형

테스트 된 첫 번째 파티 프로젝트는 다음 가족을 연습합니다.

- 완전성: `not_null`, `not_empty`
- 고유성: `unique`
- 숫자 체크: `range`, `positive`, `non_negative`
- 형식 검사: `email_format`, `uuid_format`, `url_format`
- 세트 회원: `in_set`
- 관계 검사: `referential_integrity`

## 경고 vs 오류 동작

Truthound은 일반적인 dbt 테스트 설정 의미론을 사용합니다.

`severity: warn`을 사용할 때 :

- 오류를 의도적으로 포함한 픽스처를 검증할 때
- 당신은 하드 집행하기 전에 가시성을 원하는
- 기존 모델을 더 엄격한 계약으로 마이그레이션하는 경우

```yaml
tests:
  - truthound.truthound_check:
      arguments:
        rules:
          - column: status
            check: in_set
            values: ["active", "inactive", "pending"]
      config:
        severity: warn
```

## 현대 YAML 모양

dbt 1.10은 테스트 인수가 `arguments` 미만이 아닌 최상위 키로 제공 될 때 경고합니다. 패키지는 여전히 오늘 그 형태로 컴파일되지만 새로운 문서는 위에 표시된 최신 양식을 사용해야합니다.

## 소스 테스트

동일한 패키지는 dbt 소스에서 작동합니다.

```yaml
version: 2

sources:
  - name: raw
    tables:
      - name: users
        tests:
          - truthound.truthound_check:
              arguments:
                rules:
                  - column: user_id
                    check: not_null
                  - column: email
                    check: email_format
```

## 운영 지침

- 비즈니스에 중요한 데이터 집합에 대한 그룹화 된 모델 수준 테스트 유지
- 명백한 단일 열 보장을 위해 컬럼 수준의 편의 테스트 사용
- 모든 곳에서 명시적인 패키지 자격을 선호
- 의도적으로만 경고를 사용하고 왜 경고인지 문서화하십시오.

## 실패 모드

- 정의되지 않은 일반 테스트는 일반적으로 패키지가 설치되지 않았거나 이름이 설치되지 않았음을 의미합니다.
  예상했던 방식으로 해결
- 예상치 못한 런타임 실패로 컴파일을 통과하면 종종 어댑터 에지를 나타냅니다.
  YAML 문제 보다는

## 관련 페이지

- [패키지 설정](package-setup.md)
- [매크로와 작업](macros.md)
- [문제 해결](troubleshooting.md)
