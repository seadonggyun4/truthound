---
title: "Kestra 출력 및 메트릭"
---

# Kestra 출력 및 메트릭

Kestra의 플로우는 스크립트 출력·파일·지표로 데이터를 전달합니다. Truthound의 Kestra 패키지는 `KestraOutputHandler`, `send_check_result` 및 관련 도우미를 제공해 Kestra의 기존 보고 방식을 유지합니다.

## 대상 독자

- Kestra 사업자가 유량 출력의 품질 결과를 표면화
- 지표와 요약을 다운스트림 시스템에 연결하는 플랫폼 팀
- 스크립트 작업이 실제로 출력한 것을 디버깅하는 엔지니어

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- 파이썬 스크립트 작업은 구조화 된 품질 결과를 노출해야합니다.
- 다운스트림 작업 또는 대시보드에 출력이 필요함
- 지표와 요약을 Kestra에서 처리할 수 있는 형식으로 출력해야 합니다.

## 사전 요구 사항

- `truthound-orchestration[kestra]` 설치됨
- Kestra 스크립트 도우미를 사용하여 Truthound 흐름
- 팀의 출력 및 메트릭 규칙에 익숙함

## 최소 구성으로 시작하기

검사에 스크립트 입력점을 사용합니다:

```python
from truthound_kestra import check_quality_script

result = check_quality_script(
    data_uri="s3://warehouse/curated/users.parquet",
    rules=[{"column": "id", "check": "not_null"}],
)
```

다음 Kestra 출력 도우미를 통해 결과 방출:

```python
from truthound_kestra import send_check_result

send_check_result(result)
```

## 운영 환경 적용 방식

레이어화된 출력 모델 사용:

| 계층 | 목적 |
|------|---------|
| Truthound 결과 | 표준 상태, 카운트 및 세부 정보 |
| Kestra 출력 핸들러 | 작업 출력 전송 및 포맷팅 |
| 통계 및 알림 | 더 넓은 플랫폼을 위한 운영 신호 |

권장된 관행:

- 각 태스크는 일정한 형식으로 결과를 출력합니다
- 공유 결과에서 알림 및 대시보드 로직을 다운스트림으로 유지
- 요약된 메트릭과 원시 세부 사항 구별

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 다운스트림 작업은 출력을 구문 분석할 수 없습니다. | 결과 형식은 임시 | `send_check_result` 또는 `KestraOutputHandler`에 표준화 |
| 흐름 메트릭은 존재하지만 품질 세부 정보가 부족합니다. | 오직 작업 성공/실패만 기록됩니다. | 결과 페이로드에서 요약된 카운트 게시 |
| 다른 흐름은 다른 결과 모양을 방출 | 여러 사용자 지정 핸들러가 도입됨 | 하나의 공유 출력 패턴에 수렴 |

## 관련 페이지

- [Kestra 개요](index.md)
- [스크립트와 플로 템플릿](scripts-templates.md)
- [입력 및 출력 파일](input-output-files.md)
