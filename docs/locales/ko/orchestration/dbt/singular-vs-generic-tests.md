---
title: "dbt 일반 테스트 대 단일"
---

# dbt 일반 테스트 대 단일

Truthound의 dbt 패키지는 일반 테스트에 최적화되어 있지만, 종종 팀들은 그룹화된 모델 레벨 품질 게이트가 많은 개별 컬럼 검사보다 더 나은지 여부를 결정해야 합니다. 이 페이지에서는 저장소에서 제공되는 패키지에 의해 검증된 테스트를 사용하여 보상금이 지급된다는 것을 설명합니다.

## 대상 독자

- 분석 엔지니어 작성 `schema.yml`
- dbt 플랫폼 관리자 표준화 테스트 스타일
- 임시 SQL 테스트에서 Truthound 규칙으로 마이그레이션하는 팀

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- 모델은 이미 많은 단일 열 주장을 가지고 있습니다.
- 팀은 재사용 가능한 그룹화된 품질 게이트가 필요합니다.
- 경고와 실패 시맨틱은 테스트 전반에 걸쳐 표준화되어야 한다.

## 사전 요구 사항

- `packages.yml`로 Truthound 패키지를 설치한 `dbt-core`
- `dbt deps` 이미 실행
- `truthound.truthound_check`과 같은 패키지 인증 테스트 이름

## 최소 구성으로 시작하기

모델 수준 품질 계약에 대한 그룹화 된 일반 테스트를 사용하십시오.

```yaml
models:
  - name: test_model_valid
    tests:
      - truthound.truthound_check:
          rules:
            - column: id
              check: not_null
            - column: id
              check: unique
            - column: email
              check: email_format
```

규칙이 명백하고 한 열에 로컬일 때 편의 테스트를 사용합니다.

```yaml
columns:
  - name: id
    tests:
      - truthound.truthound_not_null
      - truthound.truthound_unique
```

## 운영 환경 적용 방식

이 결정 테이블을 사용:

| 패턴 | 가장 적합 |
|--------|----------|
| `truthound.truthound_check` | 그룹화된 모델-레벨 계약 및 혼합 규칙 세트 |
| `truthound.truthound_not_null`과 같은 편의 테스트 | 간단한 컬럼-로컬 어설션 |
| 단일 SQL 테스트 | Truthound 규칙 어휘에 깔끔하게 매핑되지 않는 고도로 사용자 정의 논리 |

추천 스타일:

- 주계약에 대한 패키지 적격 일반 테스트 선호
- 명백한 열 규칙에 대한 편의 테스트 유지
- 단일 SQL을 사용하지만 규칙이 패키지로 깔끔하게 표현되지 않는 경우

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 테스트 이름은 정의되지 않음 | 패키지에 해당하는 이름은 생략되었습니다. | `truthound.truthound_*`을 지속적으로 사용 |
| 퀄리티의 법칙이 중복되어 | 동일한 논리는 그룹화 및 열 테스트와 함께 존재합니다. | 각 조건마다 소유자 한 명 선택 |
| 그룹화된 테스트는 읽을 수 없게 됩니다. | 너무 많은 관련 없는 검사가 하나의 모델 레벨 테스트에 존재합니다. | 도메인 또는 소유권으로 분할 |

## 관련 페이지

- [dbt 개요](index.md)
- [범용 테스트](generic-tests.md)
- [패키지 설정과 프로파일](package-setup.md)
