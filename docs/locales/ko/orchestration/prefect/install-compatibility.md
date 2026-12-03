---
title: "Prefect는 겸용성을 설치합니다"
---

# Prefect는 겸용성을 설치합니다

## 지원된 Prefect 선

현재 지원 앵커는 다음과 같습니다.

- 최소 지원: Prefect `2.14.0` on Python `3.11`
- 기본 지원: Prefect `3.6.22` on Python `3.12`

[호환성](../compatibility.md) 릴리스 차단 매트릭스를 참조하십시오.

## 설치

```bash
pip install truthound-orchestration[prefect] "truthound>=3.0,<4.0"
```

## 설치 후 무엇을 확인

- `truthound_prefect` 수입 깔끔하게
- 흐름은 `data_quality_check_task`을 호출 할 수 있습니다.
- `DataQualityBlock`을 만들고 필요한 경우 저장할 수 있습니다.
- 원하는 Prefect 버전은 테스트 된 지원 튜플과 일치합니다.

## 운영 조언

- 로컬 또는 애드혹 실행에 임시 기본값 사용
- 배포에 안정적인 공유 구성이 필요한 경우 저장된 블록으로 이동
- 블록, 태스크 또는 흐름 경계에서 Prefect 특정 오류 먼저 디버그

## 함께 읽을 문서

- [블록](blocks.md)
- [배포 패턴](deployment-patterns.md)
