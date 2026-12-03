---
title: "Mage 변수, 시크릿 및 프로파일"
---

# Mage 변수, 시크릿 및 프로파일

Truthound의 Mage 연동은 Mage가 기존에 사용하던 `io_config.yaml`, 환경에서 읽은 값, 프로필 선택을 통해 프로젝트 설정을 받습니다. 비밀 값은 기존 관리 체계에 둡니다.

## 대상 독자

- Mage 환경별 프로파일을 관리하는 운영자
- 로컬 프로젝트 구성에서 프로덕션 비밀로 이동 하는 팀
- Truthound 런타임 값이 어디에 위치할지 결정하는 엔지니어

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- `io_config.yaml`은 환경 관련 행동이 필요합니다.
- 자격 증명은 로컬 구성에서 비밀 소스로 이동해야 합니다.
- 동일한 파이프라인이 dev, staging 및 production에서 실행됩니다.

## 사전 요구 사항

- `io_config.yaml`을 사용하는 Mage 프로젝트
- 프로젝트에 사용되는 환경 또는 비밀 소스에 대한 액세스
- 어떤 출처에 대한 자격 증명이 필요한지 이해

## 최소 구성으로 시작하기

Mage 설정 명시적으로로드:

```python
from truthound_mage import load_io_config

config = load_io_config("io_config.yaml", profile="production")
```

해당 설정과 품질 블록을 페어링:

```python
from truthound_mage import CheckTransformer, CheckBlockConfig

transformer = CheckTransformer(
    config=CheckBlockConfig(
        rules=[{"column": "email", "check": "email_format"}]
    )
)
```

## 운영 환경 적용 방식

이 책임 분담을 사용하십시오:

| 관심 | Mage 바운더리 |
|--------|----------------------------|
| 소스 및 싱크 연결 설정 | `io_config.yaml` 플러스 프로필 선택 |
| 비밀 값 | 환경 변수나 외부 비밀 값 관리 서비스에서 Mage에 값을 제공 |
| 검증 규칙 | 소스 컨트롤에서의 블록 설정 |
| 런타임 관찰 | 공유 런타임 + Mage 블록 메타데이터 |

추천 체크리스트:

- 커밋된 설정 파일에서 비밀을 유지
- 환경 전반에 걸쳐 일관된 이름 프로필
- 운영 검증을 수행할 수 있는 프로파일 문서

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 운영 파이프라인은 로컬 자격 증명을 사용합니다. | 프로필 선택이 누락되었거나 올바르지 않습니다. | 정확한 프로파일을 명시적으로 로드 |
| config는 로컬에서 작동하지만 배포된 Mage에서는 작동하지 않습니다. | 환경 기반 비밀은 사용할 수 없습니다. | 런타임 env 및 비밀 프로비저닝 정렬 |
| 환경별 검증 규칙 | 환경 설정에 규칙이 포함됩니다. | 규칙 인텐트를 버전 블록 구성에 유지 |

## 관련 페이지

- [Mage 개요](index.md)
- [`io_config.yaml` 발견](io-config.md)
- [엔터프라이즈 비밀 값 관리](../enterprise/secrets.md)
