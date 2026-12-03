---
title: "Great Expectations 어댑터"
---

# Great Expectations 어댑터

`GreatExpectationsAdapter`은 Great Expectations 투자를 보존하고 Truthound 3.x 모델로 오케스트레이션 및 런타임 처리를 이동해야 하는 팀을 위해 존재합니다.

## 사용 시점

Great Expectations 어댑터를 사용할 때:

- 이미 존재하는 기대치이며 즉시 교체할 수 없습니다.
- 조직은 규칙의 완전한 마이그레이션 전에 공유된 오케스트레이션 의미론을 원한다.
  assets

## 힘

- 기존 기대 작업이 동일한 호스트 통합에 참여하도록 허용
- 하드 컷오버를 강제하는 대신 마이그레이션 브리지를 만듭니다.

## 트레이드오프

- 어댑터 동작이 모든 Truthound-native 기능을 동일한 방식으로 노출하지 않을 수 있음
- 팀은 기대 우선과 기대 우선 사이의 개념적 불일치를 기대해야합니다.
  Truthound-first 검증 스타일

## 운영 지침

- 관리되는 전환 경로로 사용, 뿐만 아니라 영구적 인 추상화 레이어로
- 공유된 런타임 동작을 명시적으로 유지하여 운영자가 어떤 부분에서 오는지 이해
  어댑터를 설치하여 기본 엔진에서

## 관련 페이지

- [Truthound 엔진](truthound.md)
- [팬더 접합기](pandera.md)
