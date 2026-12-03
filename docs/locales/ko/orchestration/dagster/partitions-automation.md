---
title: "Dagster 파티션 및 자동화"
---

# Dagster 파티션 및 자동화

분할 자산 그래프는 종종 Dagster이 일반 스케줄러보다 더 가치가 있는 경우가 많습니다. Truthound은 파티션 의미 체계를 재정의하지 않습니다. Dagster를 사용하여 *what*이 실행되어야 한다고 결정한 다음 공유 런타임 의미론으로 검사를 실행합니다.

## 대상 독자

- 일별·시간별·테넌트별 파티션을 검증하는 팀
- Dagster 자동화 규칙을 사용하는 운영자
- 파티션 인식 장애 격리가 필요한 자산 소유자

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- 파티션당 자산 검사 실행
- 새 파티션만 유효성 검사해야 합니다.
- 실패는 깨진 파티션에 로컬로 유지해야합니다.

## 사전 요구 사항

- 파티션 정의가 있는 Dagster 자산 그래프
- Truthound 자산 헬퍼 또는 자원 지원 자산
- 파티션에 대한 명확한 소유권 모델

## 최소 구성으로 시작하기

분할 자산에 `quality_checked_asset`을 사용하면 품질 계약이 자산 옆에 유지됩니다.

```python
from dagster import DailyPartitionsDefinition
from truthound_dagster import quality_checked_asset

@quality_checked_asset(
    partitions_def=DailyPartitionsDefinition(start_date="2026-01-01"),
    rules=[{"column": "id", "check": "not_null"}],
)
def users_partitioned(context):
    return load_partition(context.partition_key)
```

## 운영 환경 적용 방식

권장 자동화 모델:

| 요구 사항 | 추천 패턴 |
|-----|----------------------|
| 모든 새 파티션 검증 | 자산 정의와 관련된 자산 검사 |
| 실패한 파티션만 다시 실행 | 실패한 파티션 키에 Dagster 재실행을 사용하십시오. |
| 비싼 퀄리티의 작업 | 프로필/학습 경로를 별개의 작업으로 이동 |

운영 조언 :

- 파티션 수준 규칙을 확정적으로 유지
- 파티션 메타데이터를 사용하여 작업자가 실패한 슬라이스를 찾을 수 있도록 지원
- 파티션 검사 사이에 공유된 가변 상태 피하기

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 하나의 잘못된 파티션이 모든 것을 차단합니다. | 전체 자산 수준에서 검증이 모델링됨 | 품질 로직을 파티션 인식 자산 또는 작업으로 이동 |
| 파티션 재실행이 비싸다 | 프로파일 또는 학습 논리는 모든 파티션에 혼합되어 있습니다. | steady-state checks에서 조사하는 업무 |
| 운영자는 어떤 조각이 실패했는지 알 수 없습니다. | 파티션 컨텍스트를 생략한 메타데이터 실행 | 경고 및 메타데이터 출력에 파티션 키 포함 |

## 관련 페이지

- [Dagster 개요](index.md)
- [자산과 자산 검사](assets.md)
- [Dagster 메타데이터 및 결과 페이로드](metadata-results.md)
