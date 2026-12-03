---
title: "Mage 활용 예제"
---

# Mage 활용 예제

이 페이지는 현재 패키지 표면에 잘 매핑되는 몇 가지 높은 신호 패턴을 수집합니다.

## 로드 전에 데이터 집합 검증

```python
from truthound_mage import CheckBlockConfig, CheckTransformer


def transform(df, *args, **kwargs):
    result = CheckTransformer(
        config=CheckBlockConfig(
            rules=[
                {"column": "id", "check": "not_null"},
                {"column": "email", "check": "email_format"},
            ]
        )
    ).execute(df)
    return result.result_dict
```

데이터가 다운스트림으로 기록되기 전에 파이프라인이 실패해야 하는 경우 이 패턴을 사용합니다.

## 운영자 검토를 위한 프로필 생성

`ProfileTransformer`을 베이스라이닝, 온보딩 및 변경 검토에 사용합니다.

이는 시간이 지남에 따라 품질이 변하는 타사 피드를 수집하는 파이프라인에 특히 유용합니다.

## 센서를 사용한 게이트 다운스트림 작업

체크 결과가 통과율 또는 실패율 임계값을 충족한 후에만 다운스트림 블록이 실행되어야 하는 경우 `QualityGateSensor` 또는 `DataQualitySensor`을 사용합니다.

이렇게 하면 블록 코드 전체에 분산시키는 대신 품질 게이트 의미론을 명시적으로 유지합니다.

## 경로 하드 실패와 소프트 경고는 다르게

결합:

- strict `CheckTransformer` 데이터 집합을 차단하기 위한 설정
- 소프트 롤아웃 경로에 대한 조건 또는 센서 블록
- 작업자 가시성을 위한 SLA 훅

## 한 곳에서 공유 설정 유지

미리 빌드된 `CheckBlockConfig`, `ProfileBlockConfig` 및 `SensorBlockConfig` 개체를 반환하는 도우미 모듈을 하나 만듭니다. 이렇게 하면 파이프라인을 가로질러 구성 표류가 방지됩니다.

## 관련 페이지

- [프로젝트 레이아웃](project-layout.md)
- [`io_config.yaml`](io-config.md)
- [문제 해결](troubleshooting.md)
