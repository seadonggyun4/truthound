# 체크포인트

체크포인트를 사용하면 로컬에서 하던 검사를 CI나 예약 작업에서도 같은 방식으로 실행할 수 있습니다. 검사 결과를 저장하거나 담당 팀에 보내고, 문제의 심각도에 따라 후속 조치를 지정할 수 있습니다.

## 이 가이드를 읽을 때

다음 작업을 준비할 때 해당 절을 참고하세요.

- CI 또는 예약 작업에서 같은 검증 파이프라인 반복 실행
- 검증 결과에 따른 라우팅, 빈도 제한, 단계별 대응 및 알림
- 체크포인트 실행 결과 저장 및 문서 게시
- 체크포인트와 3.0 검증 커널 및 결과 모델의 관계 이해

## 체크포인트의 역할

체크포인트는 커널에 검증 실행을 맡기고 그 전후의 운영 절차를 관리합니다.

- 검증 결과는 표준 자료형인 `ValidationRunResult`에 보관됩니다.
- 체크포인트 메타데이터에는 실행 상태, 수행한 조치, 라우팅 상태가 추가됩니다.
- 저장소, 알림, CI 요약, 문서 갱신에서는 `validation_run` 또는 `validation_view`를 사용합니다.

## 작업별 가이드

| 작업 | 읽을 문서 |
|------|-----------|
| 체크포인트가 어떻게 동작하는지 파악 | [체크포인트 개요](checkpoint/index.md) |
| 첫 체크포인트 작성 | [기본 사용법](checkpoint/basics.md) |
| 일정이나 이벤트에 따라 실행 | [트리거](checkpoint/triggers.md) |
| 문제를 적절한 팀이나 워크플로우에 전달 | [라우팅](checkpoint/routing.md) |
| 과도한 알림이나 중복 실행 방지 | [빈도 제한](checkpoint/throttling.md), [중복 제거](checkpoint/deduplication.md) |
| 여러 단계로 대응 절차 구성 | [에스컬레이션](checkpoint/escalation.md) |
| 비동기 처리와 처리량 개선 | [비동기 실행](checkpoint/async.md) |
| CI 서비스에서 실행 | [CI 플랫폼](checkpoint/ci-platforms.md), [체크포인트 CLI 명령](../cli/checkpoint/index.md) |

## 권장 순서

1. [체크포인트 개요](checkpoint/index.md)
2. [기본 사용법](checkpoint/basics.md)
3. [트리거](checkpoint/triggers.md)
4. [라우팅](checkpoint/routing.md)
5. [에스컬레이션](checkpoint/escalation.md)
6. [CI 플랫폼](checkpoint/ci-platforms.md)

## 실행 결과

- `CheckpointResult.validation_run`에서 표준 `ValidationRunResult` 객체를 읽을 수 있습니다.
- `CheckpointResult.validation_view`는 이전 출력 형식과의 호환을 위한 요약입니다.
- `CheckpointResult.validation_result`는 3.0에서 제거되었습니다.

## 운영 코드에서 결과 사용하기

### 저장

체크포인트 내부에서는 표준 실행 결과를 유지합니다. 저장소가 별도 자료형을 요구하면 저장 직전에 변환하세요.

### 보고서

검증 문서와 리포터는 `ValidationRunResult`에서 직접 보고서를 만듭니다.

### 자동화

라우팅, 빈도 제한, 에스컬레이션과 알림은 체크포인트 메타데이터 및 `validation_run` 또는 `validation_view`를 사용합니다.

## 관련 문서

- [체크포인트 개요](checkpoint/index.md)
- [설정 가이드](configuration/index.md)
- [아키텍처](../concepts/architecture.md)
- [기본 설정과 컨텍스트](../concepts/zero-config.md)
- [3.0으로 마이그레이션](migration-3.0.md)
