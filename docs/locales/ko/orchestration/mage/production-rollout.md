---
title: "Mage 운영 롤아웃"
---

# Mage 운영 롤아웃

Mage은 종종 단일 파이프라인에서 먼저 채택되고 나중에 프로젝트 간에 표준화됩니다. 이 페이지는 표면이 커지면 Truthound 품질 블록을 유지할 수 있는 롤아웃 경로를 문서화합니다.

## 대상 독자

- 파일럿에서 운영에 이르기까지 Mage 품질 검사를 홍보하는 팀
- 공유 롤아웃 패턴을 정의하는 플랫폼 엔지니어
- Mage 파이프라인에 대한 인시던트 및 롤백 절차를 생성하는 운영자

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- 하나 이상의 Mage 파이프라인은 동일한 품질 패턴을 필요로 합니다.
- SLA 인식 롤아웃 및 경고가 운영 요구 사항으로 대두되고 있습니다.
- `io_config.yaml` 경로는 환경 안전이 될 필요가 있습니다.

## 사전 요구 사항

- 동작하는 Truthound Mage 파이프라인 하나 이상
- 버전 관리에서 프로젝트 구성
- Mage 실행을 위한 환경 전략

## 최소 구성으로 시작하기

전용 검증 트랜스포머 블록으로 시작:

```python
from truthound_mage import CheckTransformer, CheckBlockConfig

check_block = CheckTransformer(
    config=CheckBlockConfig(
        rules=[{"column": "id", "check": "not_null"}],
        fail_on_error=True,
    )
)
```

그런 다음 롤아웃 경계에 대한 센서 또는 조건을 추가합니다.

```python
from truthound_mage import DataQualityCondition
```

## 운영 환경 적용 방식

추천된 롤아웃 사다리:

1. 하나의 변환 블록에서 유효성 확인
2. `io_config.yaml` 및 프로필을 통해 소스 구성 외부화
3. 분기 및 게이팅을 위한 센서 또는 조건 추가
4. SLA 후크 및 알림 라우팅 사용
5. 파이프라인에 걸쳐 공유 블록 구성 표준화

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 모든 파이프라인은 자체 품질 행동을 롤 | 공유된 롤아웃 템플릿이 없습니다 | 권장 변환기와 통과 조건을 하나의 예시로 게시합니다. |
| 응답이 느린 경우 | 블록은 결과를 방출하지만 작동 후크는 유선되지 않습니다. | SLA 모니터링을 더 넓은 롤아웃 전에 추가 |
| 운영에 지역 가정 누출 | `io_config.yaml` 및 env 정책이 공식화되지 않았습니다. | 프로필 및 비밀 규칙을 일찍 홍보 |

## 관련 페이지

- [Mage 개요](index.md)
- [블록 유형과 런타임 컨텍스트](block-runtime-context.md)
- [변수, 시크릿 및 프로파일](variables-secrets.md)
- [기업 CI/CD 및 운영 출시](../enterprise/ci-cd-production.md)
