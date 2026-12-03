---
title: "Dagster 메타데이터 및 결과 페이로드"
---

# Dagster 메타데이터 및 결과 페이로드

Dagster 사용자는 메타데이터가 풍부한 실행에 관심이 있습니다. Truthound은 공유 품질 결과를 별도의 결과 모델을 발명하는 대신 Dagster-native 메타데이터로 변환하여 이를 지원합니다.

## 대상 독자

- Dagster UI에서 품질 상태를 표면화하는 자산 소유자
- 자산 메타데이터에서 대시보드를 구축하는 플랫폼 팀
- Truthound 결과가 Dagster 내부에 표시되는 방법을 디버깅하는 엔지니어

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- 체크는 통과하지만, 운영자는 여전히 자세한 메타데이터가 필요합니다.
- 자산 점검은 실패 횟수와 품질 비율을 노출시켜야합니다.
- 공유 결과를 Dagster 네이티브 표시 필드로 변환해야 합니다.

## 사전 요구 사항

- `DataQualityResource`, ops 또는 자산 도우미를 사용하는 Dagster 프로젝트
- `to_dagster_metadata`의 인기
- 공유된 결과 계약의 이해

## 최소 구성으로 시작하기

사용자 정의 래핑이 필요할 때 유틸리티를 직접 사용하십시오.

```python
from truthound_dagster import to_dagster_metadata

metadata = to_dagster_metadata(check_result)
```

리소스 기반 검사를 위해 결과를 공유하고 Dagster 특정 메타데이터가 다음을 래핑하도록 하십시오.

```python
def validated_users(data_quality):
    result = data_quality.check(
        load_users(),
        rules=[{"column": "id", "check": "not_null"}],
    )
    return result
```

## 운영 환경 적용 방식

레이어에서 생각하십시오 :

| 계층 | 목적 |
|------|---------|
| Truthound 결과 | 표준 상태, 카운트 및 상세 실패 |
| Dagster 메타 데이터 | UI 친화적 디스플레이, 자산 컨텍스트 및 운영자 탐색 |

권장된 관행:

- 프로그램적인 사용을 위해 공유된 결과를 유지
- Dagster 메타데이터를 사용하여 검사 표시 및 실행
- 이미 존재하는 사용자 지정 임시 메타데이터 키 피하기

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 메타 데이터는 존재하지만 자동화하기 어렵다 | 사람이 읽을 수 있는 문자열만 출력됩니다. | 메타데이터와 함께 구조화된 공유 결과 보존 |
| 경고 품질 세부 사항을 잃게 | Dagster 이벤트 성공/실패만 읽혀집니다. | 직렬화된 결과의 요약 수 포함 |
| 두 자산은 다른 품질의 서식을 표시 | 사용자 정의 메타데이터 래퍼가 분리됨 | `to_dagster_metadata`에 표준화 |

## 관련 페이지

- [Dagster 개요](index.md)
- [리소스](resources.md)
- [자산과 자산 검사](assets.md)
- [공유 결과 직렬화](../common/result-serialization.md)
