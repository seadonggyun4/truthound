---
title: "Dagster 자산 및 자산 검사"
---

# Dagster 자산 및 자산 검사

Dagster 자산은 통합이 가장 기본으로 느껴지는 곳입니다. 이 패키지는 데코레이터와 팩토리을 제공하여 유효성 검사가 공유 런타임 동작을 잃지 않고 자산 옆에 살 수 있도록 합니다.

## `@quality_checked_asset`

자산 자체가 품질에 대해 인식해야 할 때 사용하십시오.

## `@profiled_asset`

자산이 메타데이터 이야기의 일부로 프로필 정보를 내보내야 할 때 사용합니다.

## 자산 팩토리

`create_quality_asset`, `create_quality_check_asset` 및 `create_asset_check`는 여러 자산에서 일관된 패턴을 원할 때 도움이 됩니다.

## 자산 설정

`QualityAssetConfig`, `ProfileAssetConfig` 및 `QualityCheckMode`를 사용하면 자산 경계 이전, 이후 또는 주변에서 검사가 실행되는지 여부를 제어할 수 있습니다.

## 자산 의존성

자산 검사는 Dagster 그래프와 동일한 자산 의존성 모델을 따라야 합니다. 관련 없는 자산에 품질 로직을 숨기는 대신 업스트림 또는 다운스트림 인텐트를 분명하게 유지하십시오.

## 메타데이터

품질 메타데이터는 Dagster 네이티브여야 하지만 기본 유효성 검사 시맨틱은 여전히 공유 런타임 계약에서 나와야 합니다.

## 함께 읽을 문서

- [리소스](resources.md)
- [작전](ops.md)
- [SLA와 훅](sla-hooks.md)
