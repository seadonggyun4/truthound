---
title: "Dagster는 겸용성을 설치합니다"
---

# Dagster는 겸용성을 설치합니다

## 지원된 Dagster 선

현재 지원 앵커는 다음과 같습니다.

- 최소 지원: Dagster `1.5.0` on Python `3.11`
- 기본 지원: Dagster `1.12.18` on Python `3.12`

업그레이드하기 전에 항상 [호환성](../compatibility.md)에서 릴리스 차단 매트릭스를 확인하십시오.

## 설치

```bash
pip install truthound-orchestration[dagster] "truthound>=3.0,<4.0"
```

## 설치 후 무엇을 확인

- `truthound_dagster` 수입이 올바르다
- `DataQualityResource()` 작은 정의 파일에서 초기화
- 하나의 자산 또는 op는 간단한 검사를 실행할 수 있습니다.
- Dagster 버전과 일치하는 자산 확인 도우미

## 업그레이드 안내

- 테스트된 튜플로 Dagster 및 Python 업그레이드
- 자산 점검을 다시 테스트하기 전에 리소스 초기화 확인
- Dagster 레인이 다르게 동작하는 경우, 먼저 호환성 레인 문제로 간주합니다.

## 함께 읽을 문서

- [Dagster 개요](index.md)
- [리소스](resources.md)
- [자산과 자산 검사](assets.md)
