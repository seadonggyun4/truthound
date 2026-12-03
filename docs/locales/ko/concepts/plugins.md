# 플러그인 플랫폼

## 하나의 런타임에서 여러 기능 사용하기

Truthound 3.0에서는 일반 플러그인 관리자와 엔터프라이즈용 관리자가 같은 수명주기 런타임을 사용합니다.

구성 요소의 역할은 다음과 같습니다.

- `PluginManager`가 플러그인 등록부터 종료까지 관리합니다.
- `EnterprisePluginManager`는 같은 관리자를 비동기로 사용할 수 있는 인터페이스입니다.
- 버전 관리, 신뢰 저장소, 보안 정책, 핫 리로드, 서명 검증은 선택형 서비스로 제공합니다.

이 구조에서는 플러그인 수명주기를 일관되게 유지하면서 배포 환경에 필요한 기능만 추가할 수 있습니다.

## 공개 확장 인터페이스

플러그인에서 다음 관리자 메서드를 통해 기능을 등록하세요.

- `register_check_factory()`
- `register_data_asset_provider()`
- `register_reporter()`
- `register_hook()`
- `register_capability()`

이 인터페이스를 사용하면 플러그인에서 Truthound의 내부 레지스트리 구현에 의존할 필요가 없습니다.

Truthound 3.0의 리포터 플러그인은 리포터 계약 버전 3을 따릅니다.

- 입력: `ValidationRunResult`
- 공통 표현: `RunPresentation`
- 렌더링 메서드: `render(run_result, *, context)`

`PluginManager`는 리포터 계약 버전을 기록합니다. 마이그레이션 중에 서로 다른 버전의 플러그인이 함께 설치되어 있는지 점검할 수 있습니다.

## 선택형 기능

다음 기능은 플러그인 수명주기를 바꾸지 않고 별도의 서비스로 구성할 수 있습니다.

- 버전 호환성
- 신뢰 저장소 메타데이터
- 보안 정책 메타데이터
- 핫 리로드 사용 여부
- 서명 검증 요구 사항

배포 정책이 복잡해져도 플러그인 관리자 자체는 작게 유지할 수 있습니다.

## CLI 명령

```bash
truthound plugins list
truthound plugins info my-plugin
truthound plugins load my-plugin
truthound plugins unload my-plugin
```

공개 명령 그룹 이름은 복수형 `plugins`입니다. 단수형 `plugin`과 구별하세요.

## 플러그인 작성 방법

공개 계약에 맞게 다음과 같이 확장합니다.

- 새 검사는 `CheckSpecFactory` 구현으로 등록합니다.
- 리포터는 `ValidationRunResult`와 `RunPresentation`을 사용합니다.
- 데이터소스는 `DataAssetProvider`를 등록합니다.
- 수명주기 훅에서는 커널의 공개 계약만 사용하고 내부 레지스트리는 직접 변경하지 않습니다.

기존 검증기 클래스 자체를 수정하는 방식은 권장하지 않습니다.

## 설계 배경

플러그인 플랫폼에는 Truthound 3.0 아키텍처의 다음 원칙이 적용됩니다.

- 중심에 안정적인 계약을 둡니다.
- 외부 시스템은 어댑터를 통해 연결합니다.
- 별도의 관리자를 추가하는 대신 선택형 서비스를 연결합니다.

설계 결정은 [ADR 002](../adr/002-plugin-platform.md), 호환성에 미치는 영향은 [ADR 004](../adr/004-migration-compatibility.md)에 기록되어 있습니다.

## 승인된 상주 MCP 프로세스에서 플러그인 관리

개발 소스의 Core 프로파일은 특정 소유 프로세스에 플러그인 클래스, 사용자 훅, 제공자, 리포터, 검사 팩토리, 기능 별칭을 명시적으로 연결할 수 있습니다. 이 프로세스는 동일한 `PluginManager` 수명주기와 확장 메서드를 사용합니다. Python 코드를 입력받거나 다른 작업자의 연결 설정 파일을 수정하지 않습니다. 조회와 상태 변경에는 각각 운영자의 승인이 필요합니다. [MCP 계약](../guides/mcp.md#bound-core-security-and-plugin-administration)을 참고하세요.


## 관리자 단위의 네이티브 실행(개발 소스)

`PluginManager.validate(check_factories, data=None, asset_provider=None, name="plugin-suite", result_format="summary", parallel=False, max_workers=None, pushdown=None)`는 등록된 `CheckSpecFactory` 또는 기존 네이티브 검증기로 커널 검증 모음을 구성합니다. 입력 데이터나 등록된 `DataAssetProvider` 한 개를 대상으로 실행한 뒤, 실행 결과(`.run`), 훅별 결과(`.hooks`), 훅 실패 여부(`.hooks_failed`)를 담은 `PluginValidationResult`를 반환합니다. 컨텍스트나 작업 공간에 자동 저장하지 않습니다. `validate_async`는 데코레이터를 적용한 비동기 처리기를 포함해 수명주기 훅의 완료를 기다립니다. 네이티브 제공자와 커널은 호출 스레드에서 실행합니다. 동기 메서드는 이벤트 루프가 이미 실행 중이면 작업을 시작하기 전에 요청을 거부합니다.

`render(reporter_name, run)`과 `render_async`는 등록된 버전 3 리포터(클래스, 생성자 또는 설정된 객체)에 표준 `ValidationRunResult`를 전달합니다. 결과 본문은 `PluginRenderResult.content`에 텍스트 또는 바이트로 담기며 훅별 실행 결과도 제공합니다. 버전 3 계약을 만족하면 `ValidationReporter`를 상속할 필요가 없습니다. 설정된 인스턴스는 해당 관리자에만 속하고, 생성자는 전역 리포터 팩토리에도 등록할 수 있습니다.

`HookManager.trigger_detailed`와 `trigger_detailed_async`는 훅 종류, 출처, 성공 여부, 결과, 오류가 있으면 예외 타입을 담은 `HookExecutionResult`를 반환합니다. 정상적으로 None을 반환한 경우와 실패를 구별하며, 예외 본문은 로그와 결과에 기록하지 않습니다. 기존 트리거 메서드는 계속 결과 목록을 반환합니다. 상세 동기 호출은 await가 필요한 처리기를 거부하고 비동기 호출은 실제 반환된 awaitable의 완료를 기다립니다. 신뢰할 수 있는 `set_execution_guard`를 설정하면 훅마다 실행 전에 확인합니다. 관리자도 제공자·팩토리·리포터 작업 전에 권한을 검사합니다. 언로드 훅이 거부돼도 소유한 자원의 정리와 등록 해제는 진행합니다.

검증 훅은 불변 `CheckSpec`을 `checks` 및 `validators` 인수로 받으며, 문제 처리 훅은 해당 검사 정의를 받습니다. 훅의 실패는 결과에 나타나지만 검증 결과 자체를 무효로 만들지 않습니다. 제공자가 자산 연결과 종료를 관리합니다. [Core MCP 플러그인 계약](../guides/mcp.md#bound-core-security-and-plugin-administration)에 따라 승인된 한 소유 프로세스에서 표준 결과를 내보내며, 산출물 크기와 입력 권한의 유효 기간을 제한합니다. 다른 작업자 레지스트리로 설정을 전파하거나 임의 모듈을 가져오지 않으며, 원격 서비스 검증은 이 범위에 포함되지 않습니다.


`unregister_check_factory`, `unregister_data_asset_provider`, `unregister_reporter`, `unregister_capability`는 해당 관리자의 등록 항목만 제거하며 공유 제공자를 닫지 않습니다. 전역 팩토리에서는 현재 등록된 생성자가 이 관리자가 등록한 생성자와 동일할 때만 제거합니다. `truthound.reporters.unregister_reporter(name, expected_constructor=...)`로 같은 소유권 검사를 원자적으로 수행할 수 있습니다. 설정된 리포터 인스턴스는 해당 관리자에만 속합니다. 리포터 계약 메타데이터가 잘못되면 기존 등록을 교체하기 전에 거부합니다.

`unload_plugin(name,detailed=True)`는 비활성화, 종료 처리 완료 여부, 레지스트리 제거, 언로드 훅 실패, 예외 타입을 담은 `PluginCleanupResult`를 반환합니다. `.success`는 네이티브 콜백이 완료됐다는 뜻입니다. 외부 제공자의 정리 완료 확인은 별도입니다. 기본 호출은 기존처럼 None을 반환하며, 실행 권한이 거부된 경우 정리 후 호출자에게 전달합니다. 등록 해제나 종료 처리에서 발생한 예외 본문은 로그에 남기지 않습니다. 언로드 훅이 거부되어도 종료 처리를 시도합니다. [Core MCP](../guides/mcp.md#bound-core-security-and-plugin-administration)는 레지스트리 제거에 성공해도 정리에 실패한 경우 그 기록을 보존합니다.
