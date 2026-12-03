---
title: "Prefect 작업"
---

# Prefect 작업

작업은 가장 쉬운 Prefect 실행 표면입니다. 흐름이 이미 존재하고 블록 구성을 지속하지 않고 유효성 검사를 삽입하려는 경우 사용하십시오.

## 사전 구축된 작업

### `data_quality_check_task`

흐름 내에서 표준 검증에 사용하십시오.

### `data_quality_profile_task`

흐름이 데이터 세트를 프로파일링해야 할 때 사용하십시오.

### `data_quality_learn_task`

이를 사용하여 기준선 데이터에서 후보 규칙을 학습합니다.

## 특수 작업

다른 유용한 도우미는 다음과 같습니다.

- 엄격한 및 관대 체크 사전 설정
- 자동 schema 검사 도우미
- 프로필 사전 설정
- 스트리밍 작업

## 태스크 팩토리

공유 로직을 다시 작성하지 않고 재사용 가능한 작업 구성을 원할 경우 `create_check_task`, `create_profile_task` 및 관련 팩토리 도우미를 사용합니다.

## 작업 설정

`CheckTaskConfig`, `ProfileTaskConfig` 및 `LearnTaskConfig`는 작업 배선을 일관되게 유지하면서 작업 수준 정책 선택을 노출합니다.

## 작업 체인

Prefect 작업은 부하를 분리하고, 검증하고, 프로파일링하고, 통지하고, 단계를 유지할 때 잘 구성됩니다.

## 블록 사용

흐름이 임시 기본값 대신 저장된 구성을 사용해야 할 때 `DataQualityBlock`을 전달합니다.

## 재시도 설정

비즈니스 로직 재시도 및 플랫폼 재시도를 이해할 수 있게 유지. 과도한 재시도 설정 뒤에 구성 실수를 숨기지 마십시오.

## 함께 읽을 문서

- [블록](blocks.md)
- [플로](flows.md)
- [배포 패턴](deployment-patterns.md)
