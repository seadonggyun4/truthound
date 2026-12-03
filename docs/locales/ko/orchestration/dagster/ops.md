---
title: "Dagster 작동"
---

# Dagster 작동

사전 구축된 ops는 Dagster개의 작업이 모든 동작을 자산에 넣는 대신 명시적인 검증 단계를 구성하도록 할 때 올바른 선택입니다.

## 사전 구축된 Ops

### `data_quality_check_op`

작업 및 그래프 내부의 표준 검증 단계에 사용하십시오.

### `data_quality_profile_op`

작업이 설명적인 프로필 출력을 필요로 할 때 사용하십시오.

### `data_quality_learn_op`

작업이 기준선 데이터에서 후보 규칙을 추론해야 할 때 사용하십시오.

## Op 팩토리

보일러플레이트를 다시 쓰지 않고 사전 구성된 작전을 원할 때 `create_check_op`, `create_profile_op` 및 `create_learn_op`를 사용하십시오.

## Op 설정

`CheckOpConfig`, `ProfileOpConfig` 및 `LearnOpConfig`는 명시적인 작업 구성을 위해 작업 수준 구성 표면을 노출합니다.

## 프리셋 설정

`STRICT_CHECK_CONFIG`과 `LENIENT_CHECK_CONFIG`은 팀이 작업 코드 내에서 정책 모드라는 이름을 원할 때 유용합니다.

## Op 체인

작전은 다음을 위해 별도의 단계를 원할 때 적합합니다.

- load
- validate
- profile
- decide
- 알림 또는 지속

## 입력 및 출력

op 출력은 저장소 전체에서 사용되는 것과 동일한 공유 결과 계약을 따르며, 적절한 경우 Dagster 네이티브 래핑을 사용합니다.

## 함께 읽을 문서

- [리소스](resources.md)
- [자산과 자산 검사](assets.md)
- [활용 예제](recipes.md)
