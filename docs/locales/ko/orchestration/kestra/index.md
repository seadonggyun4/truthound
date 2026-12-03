---
title: "Truthound 에 대한 Kestra"
---

# Truthound 에 대한 Kestra

Truthound의 Kestra 연동은 YAML을 중심으로 구성됩니다. Kestra 사용자는 기존 Kestra 플로우 설계를 유지하면서 Python 도우미로 스크립트 태스크, 플로우 템플릿 생성, 구조화 출력, SLA를 고려한 실행을 다룰 수 있습니다.

## 대상 독자

- Kestra 흐름 YAML로 데이터 품질 조정 팀
- 무거운 임베디드 프레임워크 코드보다 스크립트 작업 실행을 선호하는 연산자
- 재사용 가능한 흐름 템플릿을 표준화하는 플랫폼 엔지니어

## 사용 시점

Kestra를 때 선택하십시오:

- 팀이 흐름 YAML을 기본 제어 평면으로 유지하길 원합니다.
- 파이썬 스크립트 작업은 이미 플랫폼의 정상적인 부분입니다.
- 생성된 흐름 템플릿은 손으로 작성한 반복 검증 작업보다 선호됩니다.

## 사전 요구 사항

- 스크립트 실행 환경에 설치된 `truthound-orchestration[kestra]`
- 네임스페이스 및 작업 실행기를 포함한 Kestra 배포
- 지원되는 URI, 파일 또는 관계 지향 검증 원본

## 패키지가 제공하는 것

- `check_quality_script`과 같은 스크립트 진입점
- Check, Stream, Profile 및 Learn 워크플로우를 위한 재사용 가능한 실행기 클래스
- `generate_check_flow`과 같은 흐름 생성 도우미
- Kestra-친화적인 결과 방출을 위한 출력 핸들러
- SLA 모니터링 후크 및 사전 설정

## 최소 구성으로 시작하기

```python
from truthound_kestra import check_quality_script

result = check_quality_script(
    data_uri="s3://warehouse/curated/users.parquet",
    rules=[
        {"column": "id", "check": "not_null"},
        {"column": "email", "check": "email_format"},
    ],
)
```

패턴을 표준화해야 할 때 재사용 가능한 흐름 템플릿을 생성합니다.

```python
from truthound_kestra import generate_check_flow, RetryConfig

yaml_content = generate_check_flow(
    flow_id="users_quality",
    namespace="production",
    retry=RetryConfig(max_attempts=3),
)
```

## 선택 기준

| 요구 사항 | 추천된 Kestra 표면 | 이유 |
|------|----------------------------|-----|
| 일회성 품질의 스크립트 실행 | `check_quality_script` | 가장 쉬운 작업 수준 진입점 |
| 반복된 흐름 구조 표준화 | `generate_check_flow` 또는 관련 템플릿 도우미 | YAML 생성 일관성 유지 |
| 구조화된 출력 게시 | `KestraOutputHandler` 또는 `send_check_result` | Kestra 출력 규칙과 정렬 |
| 개별 환경 또는 팀 | 네임스페이스 인식 흐름 설정 | 소유권을 명확하게 유지 |

## 실행 수명 주기

```mermaid
flowchart LR
    A["Kestra task or generated flow starts"] --> B["Script config and namespace resolved"]
    B --> C["Shared runtime resolves the source and preflight"]
    C --> D["Engine executes check/profile/learn/stream"]
    D --> E["Shared result serialized"]
    E --> F["Kestra outputs, metrics, retries, and notifications consume the result"]
```

## 결과 형식

- 스크립트 도우미가 공유 Truthound 결과를 반환
- Kestra 출력 핸들러는 작업 출력 및 메트릭으로 변환합니다.
- 다운스트림 흐름은 로그를 파싱하는 대신 구조화된 출력 계약을 소비해야 합니다.

## 서페이스 설정

| 설정 영역 | Kestra 경계 |
|-------------|-----------------|
| 유효성 검사 입력 | 스크립트에 전달된 URI, 파일 또는 작업 출력 |
| 런타임 동작 | 스크립트 설정 및 재시도 설정 |
| 환경 소유권 | 이름공간과 Kestra 변수/비밀 |
| 산출 계약 | 출력 핸들러 및 작업 출력 |

## 추천 읽기 순서

- [스크립트와 플로 템플릿](scripts-templates.md)
- [출력과 메트릭](outputs-metrics.md)
- [입력 및 출력 파일](input-output-files.md)
- [태스크 실행기와 재시도](task-runner-retries.md)
- [네임스페이스와 시크릿](namespace-secrets.md)
- [활용 예제](recipes.md)
- [문제 해결](troubleshooting.md)
