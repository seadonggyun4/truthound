# Truthound 2.0 릴리스 노트

## 주요 변경 사항

- `truthound.core`에 계약(`contracts`), 검증 모음(`suite`), 계획(`planning`), 실행(`runtime`), 결과(`results`) 계층을 도입했습니다.
- `th.check()`가 기존 호출 방식을 유지하면서 새 커널을 사용하도록 바꿨습니다.
- 결과를 표현하는 `ValidationRunResult`, `CheckResult`, `ExecutionIssue`를 추가했습니다.
- 플러그인의 등록부터 종료까지 `PluginManager`가 관리합니다.
- `EnterprisePluginManager`는 같은 기능을 비동기로 사용하는 인터페이스를 제공합니다.
- 더 이상 쓰이지 않던 공개 옵션 `use_engine`을 제거했습니다.
- 아키텍처, 실행 결과의 동등성, 백엔드 계약 준수, 플러그인 플랫폼을 검사하는 테스트를 추가했습니다.
- 문서 링크 검사, `mkdocs` 설정 정리, 아키텍처 결정 기록(ADR), 문서 CI를 추가했습니다.

## 호환성이 달라지는 부분

- `th.check()`에 `use_engine` 인수를 전달할 수 없습니다.
- CLI에서 `truthound check --use-engine` 옵션을 제거했습니다.
- 최상위 패키지에서 직접 가져올 수 있는 이름의 범위가 줄었습니다.

## 기존 코드와의 호환성

- 기존 `Report` 타입도 사용할 수 있습니다.
- `report.validation_run`으로 커널의 구조화된 결과를 조회합니다.
- 고급 기능은 해당 네임스페이스에서 가져옵니다.

## 검증 범위

다음 항목을 대상으로 변경 사항을 검증했습니다.

- 공개 API의 동작
- 실행 계획과 런타임 결과의 동등성
- 연산을 데이터베이스에 위임하는 SQL 푸시다운 경로
- 통합된 플러그인 런타임
- CLI의 `plugins` 명령 출력 스냅샷

업그레이드 절차는 [2.0 마이그레이션 가이드](../guides/migration-2.0.md)를 참고하세요.
