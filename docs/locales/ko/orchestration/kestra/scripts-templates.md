---
title: "Kestra 스크립트 및 흐름 템플릿"
---

# Kestra 스크립트 및 흐름 템플릿

Truthound은 두 가지 보완 방법으로 Kestra을 지원합니다.

- 파이썬 스크립트 작업의 스크립트 진입점
- 재사용 가능한 YAML 템플릿을 원하는 팀을 위한 흐름 생성기

## 스크립트 입력 포인트

주요 스크립트 항목은 다음과 같습니다.

- `check_quality_script`
- `stream_quality_script`
- `profile_data_script`
- `learn_schema_script`

이 패키지는 또한 스크립트 모듈을 통해 드리프트 및 변칙 도우미를 노출합니다.

## 왜 스크립트가 Kestra에서 잘 작동 하는가?

- YAML에서 흐름이 읽을 수 있음
- 실행 로직은 긴 인라인 스크립트를 복제하지 않고 진화 할 수 있습니다.
- 출력 처리 및 직렬화는 흐름에 걸쳐 일관되게 유지

## 흐름 발전기

Flow 모듈은 다음을 노출시킵니다.

- `generate_flow_yaml`
- `generate_check_flow`
- `generate_profile_flow`
- `generate_learn_flow`
- `generate_quality_pipeline`

이는 플랫폼 팀이 여러 도메인 또는 환경에 대해 표준화된 스타터 흐름을 원할 때 유용합니다.

## 운영 지침

- 태스크 수준 실행을 위한 스크립트 진입점 사용
- 모든 흐름이 반복 가능한 스캐폴드를 원할 때 흐름 생성기를 사용하십시오.
  높은 맞춤형
- 환경 특정 값을 Kestra 변수 또는 비밀로 유지하되, 내부는 유지하지 마십시오.
  직접 만든 템플릿

## 관련 페이지

- [활용 예제](recipes.md)
- [문제 해결](troubleshooting.md)
