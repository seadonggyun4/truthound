# Truthound 3.0으로 마이그레이션

## 요약

Truthound 3.0에서는 검증 실행 경로에서 2.x 호환 계층을 제거했습니다. 업그레이드할 때 다음 변경 사항을 확인하세요.

- `th.check()`는 `ValidationRunResult`를 반환합니다.
- 기본 실행 환경은 `TruthoundContext`이며 작업 파일은 `.truthound/`에 저장됩니다.
- `compare`를 가져오는 경로가 `truthound.drift.compare`로 바뀌었습니다.
- `CheckpointResult.validation_result` 삭제
- 사용자 정의 검증기는 하위 클래스 대신 선언형 팩토리로 등록합니다.

## 빠른 진단

먼저 마이그레이션 진단 명령을 실행하세요.

```bash
truthound doctor . --migrate-2to3
```

이 명령은 프로젝트에서 2.x 방식으로 작성된 코드를 찾아 대체 방법을 출력합니다.

## API 매핑

| 2.x 패턴 | 3.0 교체 |
| --- | --- |
| `report`이 `Report`인 `report = th.check(data)` | `run`이 `ValidationRunResult`인 `run = th.check(data)` |
| `report.validation_run` | `th.check()`이 직접 반환한 `ValidationRunResult` 사용 |
| `from truthound import compare` | `from truthound.drift import compare` |
| `CheckpointResult.validation_result` | `CheckpointResult.validation_run` 또는 `CheckpointResult.validation_view` |
| 검증기 하위 클래스 작성 | 선언형 `CheckSpecFactory` 등록 |

## 변경 전후 예제

### 검사

```python
# 2.x
report = th.check(data, validators=["null", "unique"])
print(report.validation_run.execution_mode)
```

```python
# 3.0
run = th.check(data, validators=["null", "unique"])
print(run.planned_execution_mode)
print(run.execution_mode)
```

### 드리프트

```python
# 2.x
from truthound import compare
```

```python
# 3.0
from truthound.drift import compare
```

### 체크포인트

```python
# 2.x
stats = checkpoint_result.validation_result.statistics
```

```python
# 3.0
stats = checkpoint_result.validation_run
view = checkpoint_result.validation_view
print(view.statistics.total_issues)
```

## 제로 설정 변경

Truthound 3.0은 `.truthound/`를 자동으로 만듭니다. 기존에 직접 관리하던 기준 데이터와 실행 산출물은 이 디렉터리 아래의 다음 위치에서 확인할 수 있습니다.

- `.truthound/config.yaml`
- `.truthound/catalog/`
- `.truthound/baselines/`
- `.truthound/runs/`
- `.truthound/docs/`
- `.truthound/plugins/`

`truthound.yaml`로 기본 설정을 재정의할 수 있습니다. 이 파일 없이도 실행을 시작할 수 있습니다.

## 리포터 및 문서 마이그레이션

리포터 플러그인과 직접 렌더링 코드는 다음과 같이 사용해야 합니다.

- 표준 입력: `ValidationRunResult`
- 렌더링 메서드: `render(run_result, *, context)`
- 공통 표시 모델: `RunPresentation`
- 실제 런타임 동작에 대한 `execution_mode` 및 플래너 의도에 대한 `planned_execution_mode`

`Report` 또는 `truthound.stores.results.ValidationResult`을 표준 런타임 입력으로 사용하지 마십시오.

## 확장 기능 마이그레이션

상속으로 작성한 사용자 정의 검증기는 선언형 팩토리를 사용하도록 수정하세요.

- `CheckSpecFactory`를 등록합니다.
- 팩토리에서 `CheckSpec`을 반환합니다.
- 실행 계획과 결과 집계는 플래너와 런타임에 맡깁니다.

이것은 3.0에서 장기적인 호환성을 위해 지원되는 경로입니다.

## 업그레이드 후 확인할 항목

- [ ] `truthound doctor . --migrate-2to3` 실행 결과에 마이그레이션을 막는 항목이 없다.
- [ ] 반환값이 `Report`라고 가정하는 코드가 없다.
- [ ] 최상위 패키지에서 `compare`를 가져오던 코드를 새 경로로 변경했다.
- [ ] 체크포인트 연동 코드에서 `validation_run` 또는 `validation_view`를 사용한다.
- [ ] 사용자 정의 리포터가 `ValidationRunResult`를 입력으로 받는다.
- [ ] 문서와 예제에서 `report.validation_run` 참조를 교체했다.

## 함께 읽을 문서

- [아키텍처](../concepts/architecture.md)
- [제로 설정 컨텍스트](../concepts/zero-config.md)
- [출시 정보: Truthound 3.0](../releases/truthound-3.0.md)

## 결과 저장 계약

새 저장소 DTO는 내장 `_validation_run_contract` 버전 2를 사용합니다.
표시 이름으로 근거를 재배정하지 않고, 결과 형식에서 선택한 상세를 포함해
각 검사에 속한 이슈를 보존합니다. 같은 검증기 이름이나 표시 별칭을 사용해도
저장소 왕복 후 검사별 판정이 유지됩니다. 저장 결과는 canonical run 파일과
마찬가지로 민감한 산출물로 취급하세요. 요약 화면은 데이터 제거 정책이 아닙니다.

버전 없는 이전 DTO는 이슈의 귀속이 명확할 때 계속 읽을 수 있습니다.
이전 계약에 중복 검사 이름과 해당 이슈가 함께 있으면 `ValueError`로 거부합니다.
정확한 귀속을 복구하려면 검증을 다시 실행하세요. 내장 계약이 없는 DTO는 기존
행 단위 표현을 유지합니다. 알 수 없는 내장 계약 버전은 추측하지 않고 거부합니다.

`ValidationRunResult.from_artifact_dict(payload, expected_run_id=...)`는 저장된 실행을
엄격하게 읽습니다. 실행 식별자·차원·검사·이슈·실행 오류가 명시되어야 하며,
빈 실행도 빈 목록을 명시해야 합니다. AI 실행 파일 로딩은 요청한 실행 ID와의
일치를 확인합니다. 체크포인트의 null이 아닌 canonical `validation_run`도 같은
읽기 경계를 사용하며, null은 실행 결과 없음을 뜻합니다. 손상되거나 불완전한
산출물은 분석 전에 `ValueError`로 거부합니다. 필수 필드를 갖춘 기존 버전 없는
canonical 파일은 계속 지원합니다.

`ValidationRunResult.from_dict`는 의도된 빈 결과를 포함해 기존 호환성을 위한
관대한 생성 도우미로 유지합니다. 손상 검사 용도로 사용하지 마세요.
구조 검증은 진위 보장이 아니며 일관되게 조작된 모든 근거를 탐지하지는 못합니다.
severity 필터는 현재 뷰를 좁히며, 검사를 재실행하거나 버린 낮은 수준의 상세를
복구하지 않습니다.
