---
title: "Prefect 산출물 및 결과 페이로드"
---

# Prefect 산출물 및 결과 페이로드

Prefect 사용자는 종종 프로그래밍 방식과 함께 Prefect UI에서 볼 수 있는 결과를 원합니다. Truthound는 공유 결과 계약을 유지하고 `to_prefect_artifact`과 같은 아티팩트 지향 도우미를 제공함으로써 이를 지원합니다.

## 대상 독자

- Prefect에 품질 요약을 게시하는 흐름 저자
- 왜 흐름이 경고와 함께 성공했는지 디버깅하는 연산자
- 작업과 흐름에 대한 보고 표준화

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- 품질 작업 결과가 Prefect 아티팩트로 표시되어야 합니다.
- 다운스트림 단계에는 구조화된 상태 및 실패 횟수가 필요합니다.
- 흐름 수준 보고는 모든 환경에서 일관성을 유지해야 합니다.

## 사전 요구 사항

- `truthound-orchestration[prefect]` 설치됨
- 작업 또는 `DataQualityBlock`을 사용하여 Prefect 흐름
- 직렬화된 Truthound 결과에 대한 액세스

## 최소 구성으로 시작하기

결과를 Prefect에 친숙한 아티팩트 페이로드로 변환합니다.

```python
from truthound_prefect import data_quality_check_task, to_prefect_artifact

result = await data_quality_check_task(
    data,
    rules=[{"column": "id", "check": "not_null"}],
)
artifact = to_prefect_artifact(result)
```

블록 기반 실행은 동일한 출력 경로를 따를 수 있습니다.

```python
from truthound_prefect import DataQualityBlock

block = DataQualityBlock(engine_name="truthound")
result = await block.check(data, rules=[{"column": "email", "check": "email_format"}])
```

## 운영 환경 적용 방식

레이어화된 출력 모델 사용:

| 계층 | 목적 |
|------|---------|
| Truthound 결과 | 표준 상태, 카운트 및 실패 세부 정보 |
| Prefect 아티팩트 페이로드 | UI 친화적인 프레젠테이션 및 운영자 컨텍스트 |

추천된 연습:

- 기계가 읽을 수 있는 진실의 원천으로 공유된 결과를 유지
- 대시보드 및 운영자 가시성을 위한 아티팩트 사용
- 반복된 흐름이 비교할 수 있도록 아티팩트에 대한 명명 표준화

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 아티팩트는 존재하지만 자동화하기 어렵다. | 텍스트만 표시됨 | 구조화된 결과 사전도 보존 |
| 경고 실행은 성공적으로 보이지만 운영자는 그것을 놓친다. | Prefect 국가만 검사 | 아티팩트 요약에 경고 카운트 포함 |
| 흐름에 따라 출력이 다릅니다. | 각각의 흐름은 아티팩트를 다르게 포맷합니다. | `to_prefect_artifact` 또는 공유 래퍼를 통한 경로 |

## 관련 페이지

- [Prefect 개요](index.md)
- [블록](blocks.md)
- [태스크](tasks.md)
- [공유 결과 직렬화](../common/result-serialization.md)
