# 레퍼런스

참조는 **Truthound 핵심**의 조회 계층입니다. 이미 당신이 필요로하는 명령, 기능, 유형 또는 옵션을 알고 튜토리얼을 통해 걷지 않고 정식 세부 사항을 원할 때 사용하십시오.

이 섹션에서는 **not**이 전체 제품 라인을 한 곳에서 문서화하려고 시도합니다. 호스트 네이티브 어댑터의 경우 [Truthound 오케스트라](../orchestration/index.md)로 이동하십시오. review-layer API의 경우 [Truthound AI는에](../ai/index.md)로 이동하십시오. 저장소 콘솔 API 및 작업의 경우 Truthound 워크플로 문서로 이동하십시오.

## 여기 사는 것

### Python API

[파이썬 API 참조](../python-api/index.md)을 사용할 때 다음을 사용하십시오.

- 노트북, 스크립트, 서비스 또는 작업에서 핵심 `truthound` 패키지를 호출
- `ValidationRunResult` 및 관련 결과 유형을 직접 검사
- `truthound.drift`, `truthound.checkpoint`, `truthound.reporters` 또는 `truthound.profiler`으로 작업
- 가이드에서 함수 수준 또는 클래스 수준 문서로 이동

추천 진입점:

- [파이썬 API 개요](../python-api/index.md)
- [Core 함수](../python-api/core-functions.md)
- [스키마](../python-api/schema.md)
- [검증기](../python-api/validators.md)
- [데이터 소스](../python-api/datasources.md)
- [리포터](../python-api/reporters.md)

### CLI

[CLI 참조](../cli/index.md)을 사용할 때 다음을 사용하십시오.

- Python을 작성하지 않고 핵심 검증 실행
- 터미널에서 스위트, 문서 및 벤치마크 아티팩트를 생성합니다.
- 쉘 스크립트 또는 CI에서 체크포인트 운영
- 비계 검증자, 리포터 및 플러그인

추천 진입점:

- [CLI 개요](../cli/index.md)
- [Core 명령](../cli/core/index.md)
- [체크포인트 명령](../cli/checkpoint/index.md)
- [프로파일러 명령](../cli/profiler/index.md)
- [플러그인 명령](../cli/plugin/index.md)
- [기본 파일 생성 명령](../cli/scaffolding/index.md)

## 레이어 경계

| 요구 사항 | 권장 항목 |
|------|--------------|
| Truthound을 설치하고 첫 번째 유효성 검사를 실행하십시오. | [시작하기](../getting-started/index.md) |
| 엔드 투 엔드 실행 가능한 예제로 학습 | [튜토리얼](../tutorials/index.md) |
| 특징별 핵심 작업 해결 | [가이드](../guides/index.md) |
| 계층화된 시스템과 커널 경계 이해 | [개념과 아키텍처](../concepts/index.md) |
| 신속한 제안 및 실행 분석 API를 선택적으로 사용 | [Truthound AI는에](../ai/index.md) |
| Airflow, Dagster, Prefect, dbt, Mage 또는 Kestra 내에서 Truthound 실행 | [Truthound 오케스트라](../orchestration/index.md) |
| 저장소 콘솔, RBAC, 아티팩트, 증거, 릴리스, 롤백 및 관찰 기능 작동 | Truthound 워크플로 문서 |

## 일반적인 조회 경로

- 터미널에서 파일을 검증하고 싶습니다:
  [CLI 개요](../cli/index.md)으로 시작한 다음 [truthound check](../cli/core/check.md)로 이동합니다.
- Python에서 데이터 프레임을 검증하고 싶습니다.
  [파이썬 API 개요](../python-api/index.md)으로 시작한 다음 [Core 함수](../python-api/core-functions.md)로 이동합니다.
- 스케줄러에서 host-native 실행을 원합니다:
  [Truthound 오케스트라](../orchestration/index.md)으로 바로 가기
- 검토 가능한 AI 제안 및 실행 분석 계약:
  [Truthound AI는에](../ai/index.md)으로 바로 가기
- 저장소 콘솔 기능과 배포 경계를 원합니다.
  Truthound 워크플로 문서로 바로 이동합니다.
- Truthound을 GX 스타일의 워크플로우와 비교하고 싶습니다.
  읽기 [Great Expectations 비교](../guides/gx-parity.md) 및 [3.0 마이그레이션](../guides/migration-3.0.md).

## 함께 읽을 문서

- [시작하기](../getting-started/index.md)
- [튜토리얼](../tutorials/index.md)
- [가이드](../guides/index.md)
- [개념과 아키텍처](../concepts/index.md)
- [Truthound AI는에](../ai/index.md)
- [Truthound 오케스트라](../orchestration/index.md)
- Truthound 워크플로 문서
