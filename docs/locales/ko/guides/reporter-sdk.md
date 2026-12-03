# 리포터 SDK

Truthound 3.0에서 사용자 지정 리포터 작성을 위한 표준 SDK 계약 페이지입니다.

Truthound 3.0의 리포터는 `ValidationRunResult`에 맞춰 작성합니다. 저장용 DTO와 3.0 이전의 `Report` 객체는 리포터 입력에서 제외됩니다.

## 추천된 작성 경로

1. 서브 클래스 `ValidationReporter` 또는 SDK 빌더 도우미를 사용 합니다.
2. `presentation = self.present(run_result)` 부터 시작
3. 요약, 문제 및 요약을 위한 기본 구조로 `RunPresentation` 사용
   메타데이터.
4. 믹스인, 도우미 또는 내보내기만 `presentation.to_legacy_view()`에 전화
   path 는 compatibility-era flattened rows 를 필요로 한다.

`truthound scaffold reporter`에 의해 생성된 스캐폴딩은 v3 계약을 직접 대상으로 하며 `truthound.stores.results`에서 지속성 DTO를 가져오지 않습니다.

## 핵심 SDK 계약

사용자 정의 플러그인 및 리포터:

- 표준 입력: `truthound.core.ValidationRunResult`
- 공유 프리젠 테이션 모델 : `truthound.reporters.presentation.RunPresentation`
- 호환성 도우미: `RunPresentation.to_legacy_view()`
- 마이그레이션 도구: `truthound.reporters.sdk.compat`
- 표준 플러그인 계약: `Reporter.render(run_result, *, context)`

리포터 작성자는 원시 문제로부터 요약 논리를 다시 유도하는 대신 공유 프레젠테이션 모델을 최적화해야 합니다. 이는 내장 리포터, 유효성 검사 문서 및 플러그인 리포터의 정렬을 유지합니다.

## SDK에 포함되는 내용

SDK 표면은 다음과 같습니다.

- 리포터 및 데코레이터
- 재사용 가능한 믹스인
- 템플릿 리포터
- 스키마 유효성 검사 도우미
- 유틸리티 및 모의 빌더 테스트

`get_reporter(...)` 레지스트리와 같은 것은 아닙니다. YAML 또는 JUnit XML과 같은 템플릿 리포터는 SDK 제품군에서 사용할 준비가 되어 있을 때에도 살아 있습니다.

## 호환성 규칙

- `ValidationRunResult`을 진리의 근원으로 대하십시오.
- `ValidationResult` DTOs를 기본 리포터 계약으로 사용하지 마십시오.
- 호환성이 있는 행으로 도우미를 단순화할 때만 `to_legacy_view()` 사용
  또는 포맷터.
- 먼저 `RunPresentation` 용어로 사용자 지정 리포터 문서 및 예제를 유지.

`truthound doctor --migrate-2to3`을 사용하여 기존 리포터 패키지를 업그레이드하기 전에 이전 `Report` 가정을 감지합니다.

## 관련 References

- [리포터 가이드](reporters/index.md)
- [파이썬 API: 리포터](../python-api/reporters.md)
- [아키텍처](../concepts/architecture.md)
- [플러그인 플랫폼](../concepts/plugins.md)
- [3.0 마이그레이션](migration-3.0.md)

`RunPresentation.to_legacy_view(include_passed=True)`는 실제 통과한 검사를 호환 결과 행에 추가하며 기본값은 이슈 행만 반환합니다. 실행 통계는 유지됩니다. 생성된 reporter와 플러그인 템플릿은 이 네이티브 변환을 재사용합니다. 생성된 reporter에서 `max_issues=0`이면 상세 행을 출력하지 않고 실행 요약은 유지합니다.
