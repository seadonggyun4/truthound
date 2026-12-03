---
title: "Mage 블록 유형 및 런타임 컨텍스트"
---

# Mage 블록 유형 및 런타임 컨텍스트

Truthound의 Mage 패키지는 변환 블록, 센서 및 조건과 같은 Mage- 네이티브 실행 단위로 구성됩니다. 키 런타임 브리지는 블록 간에 일관성을 유지하는 데 필요한 메타데이터와 동작을 전달하는 `BlockExecutionContext`입니다.

## 대상 독자

- Mage 작성자가 어떤 블록 유형이 유효성 검사를 소유해야 하는지 결정
- 블록 레벨 메타데이터 및 실행 컨텍스트를 표준화하는 팀
- 블록간의 런타임 차이

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- 파이프라인은 변환 블록, 센서 또는 상태 품질 경계가 필요합니다.
- `BlockExecutionContext`이 기여하는 것을 이해하고 싶습니다.
- 런타임 메타데이터는 여러 Mage 블록 유형에 걸쳐 안정적이어야 합니다.

## 사전 요구 사항

- `truthound-orchestration[mage]` 설치됨
- Mage 파이프라인 블록 프로젝트
- 변환 블록, 센서 및 조건에 대한 친숙도 Mage

## 최소 구성으로 시작하기

블록이 유효성 검사를 적극적으로 실행해야 할 때 변환 블록를 사용하십시오.

```python
from truthound_mage import CheckBlockConfig, CheckTransformer

transformer = CheckTransformer(
    config=CheckBlockConfig(
        rules=[{"column": "id", "check": "not_null"}],
    )
)

result = transformer.execute(dataframe)
```

메타데이터나 환경이 문제를 암시할 때 명시적인 실행 컨텍스트를 사용합니다.

```python
from truthound_mage import BlockExecutionContext

context = BlockExecutionContext()
result = transformer.execute(dataframe, context=context)
```

## 운영 환경 적용 방식

이 결정 테이블을 사용:

| 블록 종류 | 가장 적합 |
|-----------|----------|
| `CheckTransformer` / `ProfileTransformer` / `LearnTransformer` | 파이프라인 단계 내에서의 활성 실행 |
| `DataQualitySensor` | 다음 단계 전에 행동 대기 또는 게이팅 |
| `DataQualityCondition` | 분기 및 통과/실패 제어 로직 |

권장되는 컨텍스트 정책:

- 실행 메타데이터가 중요할 때마다 `BlockExecutionContext` 사용
- 관련 없는 파이프라인 문제가 아닌 규칙 및 런타임 동작에 초점을 맞춘 블록 구성 유지
- 체크, 프로파일, 브랜치 로직을 함께 혼합하는 대신 품질에 따라 한 블록을 사용

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 품질 행동은 블록마다 다릅니다. | 컨텍스트 메타데이터가 없거나 일치하지 않음 | `BlockExecutionContext` 사용 표준화 |
| 파이프 라인에 대해 추론하기 어렵다 | 하나의 블록이 유효성 검사 및 분기를 함께 처리합니다. | 조건 블록에서 실행 블록 분리 |
| 운영자는 어느 단계가 실패를 소유하는지 알 수 없습니다. | 블록 이름 및 메타데이터가 모호함 | 블록 이름을 데이터 세트 및 작업으로 정렬 |

## 관련 페이지

- [Mage 개요](index.md)
- [프로젝트 레이아웃](project-layout.md)
- [Mage 조리법](recipes.md)
