---
title: "Kestra 입출력 파일"
---

# Kestra 입출력 파일

Kestra 흐름은 일반적으로 파일 및 URI를 통해 데이터를 이동합니다. Truthound의 Kestra 통합은 해당 모델에 적합합니다. 스크립트 도우미는 URI를 수락하고 공유 런타임은 실행이 시작되기 전에 지원되는 소스로 해결됩니다.

## 대상 독자

- 파일과 객체 저장에 대해 Kestra 스크립트 작업을 사용하는 팀
- 입력이 어떻게 해결되는지 디버깅하는 운영자
- 표준 파일 기반 유효성 검사 템플릿을 정의하는 플랫폼 엔지니어

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- 흐름은 작업 사이에 파일 또는 URI를 전달합니다.
- 파이썬 스크립트 태스크는 이전 작업의 출력을 검증해야합니다.
- 데이터 소스 해석가 Kestra 파일 의미 체계와 어떻게 상호 작용하는지 알고 싶습니다.

## 사전 요구 사항

- 스크립트 작업과 함께 Kestra 흐름
- 유효성 검사 원본으로 사용되는 파일 또는 URI에 대한 액세스
- 공유 데이터 소스 해석(Shared Source Resolution)

## 최소 구성으로 시작하기

이전 단계의 출력을 유효성 검사 입력으로 사용합니다.

```python
from truthound_kestra import check_quality_script

check_quality_script(
    data_uri="{{ outputs.extract.uri }}",
    rules=[{"column": "email", "check": "email_format"}],
)
```

생성된 템플릿의 경우 URI 경계가 명시적으로 유지됩니다.

```python
from truthound_kestra import generate_check_flow

yaml_content = generate_check_flow(
    flow_id="users_quality",
    namespace="production",
)
```

## 운영 환경 적용 방식

권장 파일 지향 패턴:

1. 업스트림 작업에서 파일 또는 URI를 생성
2. Truthound 스크립트 작업으로 해당 위치를 전달
3. 공유 런타임이 소스를 해결하도록 합니다.
4. 출력 또는 메트릭을 통해 결과를 내보냅니다.

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 유효성 검사가 파일을 읽을 수 없음 | URI는 작업 런타임에서 해결할 수 없습니다. | 작업 디렉토리 및 저장소 접근성 확인 |
| 로컬 경로는 dev에서 작동하지만 프로덕션에서는 작동하지 않습니다. | Kestra 작업 실행기가 같은 파일 시스템 레이아웃을 공유하지 않음 | 명시적 URI 또는 단계적 파일 선호 |
| 출력 핸드오프는 일치하지 않습니다. | 각 흐름은 다른 파일 계약을 선택합니다. | 하나의 입출력 파일 패턴 표준화 |

## 관련 페이지

- [Kestra 개요](index.md)
- [출력과 메트릭](outputs-metrics.md)
- [공유 데이터 소스 해석](../common/source-resolution.md)
