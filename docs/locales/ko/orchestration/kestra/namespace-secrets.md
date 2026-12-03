---
title: "Kestra 네임스페이스와 시크릿"
---

# Kestra 네임스페이스와 시크릿

Kestra 네임스페이스는 종종 환경, 팀 또는 테넌트를 분리하는 가장 깨끗한 방법입니다. Truthound의 Kestra 통합은 해당 모델에 맞게 설계되었습니다. 네임스페이스 및 비밀 문제는 Kestra 네이티브로 유지되고 유효성 검사 동작은 Truthound 네이티브로 유지됩니다.

## 대상 독자

- Kestra 네임스페이스를 구성하는 플랫폼 엔지니어
- 개발, 준비 및 운영 검증 흐름을 분리하는 팀
- 비밀 값을 가져올 위치를 정하는 운영자

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- 생성된 흐름은 특정 네임스페이스에 위치해야 합니다.
- 비밀과 환경 라우팅은 네임스페이스 경계와 일치해야 함
- 팀들은 멀티 환경 또는 멀티 테넌트 배포를 위한 정책이 필요합니다.

## 사전 요구 사항

- Kestra 네임스페이스 전략
- Kestra 설치에서 사용되는 비밀 공급자에 대한 액세스
- `FlowConfig(namespace=...)`의 인기

## 최소 구성으로 시작하기

의도된 네임스페이스에 흐름을 생성합니다.

```python
from truthound_kestra import FlowConfig, generate_flow_yaml

config = FlowConfig(
    id="users_quality",
    namespace="production",
)
yaml_content = generate_flow_yaml(config)
```

런타임 값을 안전하게 읽을 필요가 있을 때 Kestra개의 변수 접근자를 사용하십시오.

```python
from truthound_kestra import get_kestra_variable

threshold = get_kestra_variable("MAX_FAILURES", 10)
```

## 운영 환경 적용 방식

이 책임 분담을 사용하십시오:

| 관심 | Kestra 바운더리 |
|--------|------------------------------|
| 환경 및 소유권 라우팅 | namespace |
| 비밀 값 | Kestra 비밀 또는 변수 관리 |
| 검증 규칙 | 버전 흐름 또는 스크립트 구성 |
| 산출 계약 | Truthound 출력 도우미 |

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 운영 흐름은 준비 가치를 읽습니다 | 네임스페이스 또는 변수 스코핑이 일치하지 않음 | 네임스페이스 전략과 비밀 검색 정책 정렬 |
| 생산된 흐름은 평가하기 어렵다. | 네임스페이스가 암시적이거나 너무 자주 기본값으로 지정됨 | `FlowConfig`에서 명시적으로 설정 |
| 팀들 사이에서 규칙의 이동 | 네임스페이스에 특화된 비밀은 또한 규칙 논리를 전달한다. | 비밀 저장소가 아닌 버전별 구성에 규칙을 유지 |

## 관련 페이지

- [Kestra 개요](index.md)
- [스크립트와 플로 템플릿](scripts-templates.md)
- [기업용 멀티 테넌트](../enterprise/multi-tenant.md)
- [엔터프라이즈 비밀 값 관리](../enterprise/secrets.md)
