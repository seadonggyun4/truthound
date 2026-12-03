---
title: "Dagster 활용 예제"
---

# Dagster 활용 예제

## 기존 정의에 리소스 추가Add a resource to existing definitions

먼저 기존 `Definitions` 객체에 `DataQualityResource()`을 추가하고 간단한 규칙으로 하나의 자산을 검증합니다.

## 하드 실패를 켜기 전에 프로필

운영에 있는 엄격한 자산 검사를 가능하게 하기 전에 준비에서 `profiled_asset` 또는 단면도 op를 이용하십시오.

## 카탈로그 가시성을 위한 자산 확인 사용

자산 로직 내부에 파묻혀 있는 대신 결함이 일류 Dagster 품질 신호로 표시되도록 하려면 자산 검사를 선호합니다.

## 경고와 품질 실행 분리

리소스 또는 자산 도우미를 통해 유효성 검사를 실행한 다음 경고 및 사고 라우팅을 위해 SLA 후크를 연결하거나 후속 op를 분리합니다.
