---
title: "dbt CI와 공식 검증 스위트"
---

# dbt CI와 공식 검증 스위트

Truthound은 패키지 동작이 사용자가 실제로 사용하는 방식으로 테스트되도록 체크인 dbt 통합 프로젝트를 유지합니다.

## 스위트의 검증 범위

`packages/dbt/integration_tests`에 포함된 프로젝트는 다음을 검증합니다.

- 패키지 설치 - `dbt deps`
- 품질 관리
- 모델 컴파일 및 실행
- 일반 테스트 발견
- `run_truthound_check`
- `run_truthound_summary`

## 왜 이것 이 중요 한가?

dbt 패키지의 경우 컴파일 전용 검증으로는 충분하지 않습니다. 실제 회귀는 종종 다음 계층 중 하나에서 발생합니다.

- 패키지 해상도
- 어댑터-전송된 SQL
- 종자 타이핑 및 웨어하우스 강제
- `run-operation` 진입점

첫 번째 파티 스위트는 출시 전에 이러한 문제를 해결하기 위해 있습니다.

## 로컬 명령

컴파일 지향 검증:

```bash
uv run --extra dbt python packages/dbt/scripts/run_first_party_suite.py \
  --mode compile \
  --target postgres
```

웨어하우스 실행 확인:

```bash
uv run --extra dbt python packages/dbt/scripts/run_first_party_suite.py \
  --mode execute \
  --target postgres
```

## 예상된 신호

실행 레인은 잘못된 데이터에 대한 경고 생성 픽스처를 의도적으로 포함합니다. 즉, 건강한 실행이 반드시 "모든 패스"인 것은 아닙니다. 건강한 모양은 다음과 같습니다.

- 의도적으로 잘못된 설비에 대한 예상 경고
- 예상 밖의 오류가 없어야 함
- 성공 `run_truthound_check`
- 성공 `run_truthound_summary`

## CI 사용 패턴

저장소의 dbt 워크플로 분할 책임:

- 패키징 및 분해능을 위한 컴파일 매트릭스
- Python/dbt 패키지 검사
- 공식 구현으로 PostgreSQL에서 실행

이 분할은 오류를 신속하게 좁히고 어댑터 회귀를 패키징 회귀와 분리합니다.

## 테스트 픽스처 관리

패키지를 변경하는 경우:

- 유효한 고정물을 현재의 규칙 의미 체계 하에서 진정으로 유효하게 유지하라.
- 잘못된 고정물을 의도적으로 무효로 유지하고 경고 케이스로 명시 적으로 표시하십시오.
- Runner 가정을 변경하면 회귀 테스트 업데이트

## 관련 페이지

- [패키지 설정](package-setup.md)
- [범용 테스트](generic-tests.md)
- [문제 해결](troubleshooting.md)
