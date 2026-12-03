---
title: "Airflow는 겸용성을 설치합니다"
---

# Airflow는 겸용성을 설치합니다

## 지원된 Airflow 선

정확한 CI 지원 튜플에 대해 표준 호환성 페이지를 사용하십시오. Airflow의 경우 중요한 지원 앵커는 다음과 같습니다.

- 최소 지원: Airflow `2.6.0` on Python `3.11`
- 기본 지원: Airflow `3.1.8` on Python `3.12`

생성된 지원 매트릭스는 [호환성](../compatibility.md)을 참조하십시오.

## 설치

```bash
pip install truthound-orchestration[airflow] "truthound>=3.0,<4.0"
```

CI 지원 Airflow 라인 중 하나를 대상으로 하는 경우 최신 transitionive 종속성 세트가 안전하다고 가정하는 대신 해당 튜플에 런타임을 가깝게 유지하십시오.

## 제약 사항

Airflow은 이 저장소에서 가장 의존성에 민감한 호스트입니다.

- 최소 차선은 문서화 된 Airflow 제약 사항을 따라야합니다.
- 주요 실행 환경은 검증한 호환성 조합을 따르도록 합니다.
- 종속성 확인자 충돌이 나타나면 먼저 Airflow 서페이스 문제로 디버그하고 일반적인 Truthound 문제로 디버그하지 마십시오.

## 설치 후 검사할 사항

다음을 모두 확인하십시오.

- Airflow는 `truthound_airflow`를 수입할 수 있습니다
- DAG를 인스턴스화할 수 있습니다. `DataQualityCheckOperator`
- SQL 또는 원격 URI 소스로 이동하기 전에 local-path 유효성 검사가 작동합니다.
- SQL 기반 소스에 대해 Airflow 개의 연결이 존재함

## 업그레이드 안내

Airflow 업그레이드 시:

1. 테스트된 튜플로 Airflow 및 Python 업그레이드
2. DAG 가져오기를 다시 실행
3. 한 로컬 경로 품질 운영자 확인
4. 연결 지원 품질 운영자 또는 후크 경로 확인
5. 다운스트림 작업을 게이트하는 센서 또는 SLA 콜백 확인

## 공통의 Gotchas

- 로컬 경로 성공으로 SQL 연결 증명되지 않음
- Airflow 제공자 및 연결 동작은 여전히 Airflow에 속하며 Truthound에는 속하지 않습니다.
- 레거시 호스트 버전에는 제약 조건과 호환되는 종속성 해결이 필요할 수 있습니다.

## 함께 읽을 문서

- [Airflow 개요](index.md)
- [훅](hooks.md)
- [문제 해결](troubleshooting.md)
