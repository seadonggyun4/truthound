# Truthound 3.0 RC1 릴리스 노트

> 이 문서는 릴리스 후보의 기록입니다. 정식 버전의 변경 사항은 [Truthound 3.0 릴리스 노트](truthound-3.0.md)를 참고하세요.

## 주요 변경 사항

Truthound 3.0 RC1은 2.x 호환 방식을 종료하고 새 커널 계약으로 전환한 첫 번째 릴리스 후보입니다.

- `th.check()`는 `ValidationRunResult`를 반환합니다.
- `TruthoundContext`와 `.truthound/` 작업 공간을 기본으로 사용합니다.
- 검사를 지정하지 않으면 결정적 규칙으로 검증 모음을 선택합니다. 이전처럼 모든 검사를 실행하지 않습니다.
- 체크포인트는 `validation_run`과 `validation_view`로 결과를 제공합니다.
- 리포터와 검증 문서는 동일한 결과 모델을 사용합니다.
- `truthound doctor --migrate-2to3` 명령으로 업그레이드에 필요한 변경 사항을 진단합니다.

## 공개 API

최상위 패키지에서 다음 함수와 타입을 가져올 수 있습니다.

- 함수: `check`, `scan`, `mask`, `profile`, `learn`, `read`, `get_context`
- 타입: `TruthoundContext`, `ValidationSuite`, `CheckSpec`, `SchemaSpec`, `ValidationRunResult`, `CheckResult`

드리프트, 머신러닝, 계보, 실시간 처리 등 고급 기능은 개별 네임스페이스에서 가져옵니다.

## 기본 작업 공간

Truthound가 다음 파일과 디렉터리를 자동으로 만듭니다.

- `.truthound/config.yaml`
- `.truthound/catalog/`
- `.truthound/baselines/`
- `.truthound/runs/`
- `.truthound/docs/`
- `.truthound/plugins/`

## 업그레이드

기존 프로젝트에서 업그레이드 전에 다음 명령을 실행합니다.

```bash
truthound doctor . --migrate-2to3
```

진단 결과를 확인한 뒤 [3.0 마이그레이션 가이드](../guides/migration-3.0.md)를 참고하세요.

## 릴리스 기록

정식 버전의 동작과 성능 측정값은 [3.0 릴리스 노트](truthound-3.0.md)와 [검증된 벤치마크 요약](latest-benchmark-summary.md)에 정리되어 있습니다.
