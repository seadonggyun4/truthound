# 성과와 벤치마크

## 벤치마크 위치

Truthound은 벤치마크 주장을 주변 마케팅 사본이 아닌 릴리스 등급 증거로 취급합니다. 공개 비교는 현재 릴리스 라인에 게시 된 고정 실행기 아티팩트 세트에 근거합니다.

최신 확인된 결과는 다음과 같습니다.

- Truthound은 모든 유사한 결정론적 핵심 워크로드에서 Great Expectations보다 앞서 완료되었습니다.
- 모든 비교 가능한 워크로드에서 유지되는 정확성 패리티
- 로컬 메모리는 `35.88%`에서 Great Expectations 피크 RSS 중 `48.16%`까지 구성된 천장 아래에 잘 머물렀다.

[최근 검증한 벤치마크 결과](../releases/latest-benchmark-summary.md) 현재 숫자를 참조하십시오.

> Fact-check note: 공개 문서의 벤치마크 번호는
> release 아티팩트 세트. repository-local
> `.truthound/benchmarks/artifacts` 디렉토리는 부분적인 것일 수 있고, 없어야 한다.
> 모든 게시된 관측치를 재구성하는 데 필요한 완전한 소스로 취급됩니다.

## 측정되는 것

Truthound는 실제 공공 경로를 벤치 마크 :

- `th.check(...)`을 통해 실행되는 로컬 정확한 작업 부하
- `th.check(source=..., pushdown=True)`을 통해 실행되는 SQL 정확한 워크로드
- 제로 구성 컨텍스트 발견 및 `.truthound/` 재사용은 측정 경로의 일부입니다.
- 속도 향상 주장이 받아들여지기 전에 정확성이 검증됩니다.

기본 로컬 `th.check(...)` 런타임은 Polars `LazyFrame` 기반이지만 병렬 또는 푸시다운 경로를 선택하지 않는 한 순차적으로 검증기를 실행합니다. 정규식 일괄 처리 및 공유 메트릭 중복 제거는 적격 검증기 및 고급 실행 경로에 사용할 수 있는 유틸리티입니다. 모든 기본 로컬 실행이 하나의 융합된 집계 쿼리로 실행된다는 포괄적 주장은 아닙니다.

## 벤치마크 수업

- `local_exact`: 리포 트랙된 픽스처에 대한 결정론적인 로컬 워크로드
- `sql_exact`: SQLite를 표준 비교 백엔드로 사용하는 결정론적 SQL 푸시다운 워크로드
- `sql_shadow`: 권고 전용 SQL 워크로드(현재는 DuckDB), 릴리스 결정이 아닌 최적화 가시성에 사용

## 검증된 임계값

현재 릴리스 등급 벤치마크 검증에는 다음이 필요합니다.

- 로컬 정확한 워크로드는 `Truthound >= 1.5x` Great Expectations 중앙 처리량을 표시
- SQL 정확한 워크로드는 `Truthound >= 1.0x` Great Expectations 중앙 처리량을 보여줍니다.
- 로컬 정확한 워크로드 `60%` 피크 RSS의 Great Expectations 이하에 머물
- Truthound 및 Great Expectations은 작업 부하 매니페스트의 예상 평결과 문제 수와 일치합니다.
- 어떤 유사한 워크로드도 false-positive 또는 false-negative 회귀를 생성하지 않습니다.

## 확인 스위트를 실행

벤치마크 의존성 옵션 설치:

```bash
uv sync --extra dev --extra benchmarks
```

빠른 지역 흡연을 실행:

```bash
truthound benchmark parity --suite pr-fast --frameworks truthound --backend local --strict
```

로컬 비교 스위트를 실행하십시오.

```bash
truthound benchmark parity --suite nightly-core --frameworks both --backend local --strict
```

SQLite 비교 스위트를 실행하십시오.

```bash
truthound benchmark parity --suite nightly-sql --frameworks both --backend sqlite --strict
```

고정된 실행기에서 릴리스 검증용 검사 모음을 실행합니다.

```bash
truthound benchmark parity --suite release-ga --frameworks both --strict
```

## 아티팩트 레이아웃

벤치마크 아티팩트는 `.truthound/benchmarks/`에 따라 작성됩니다.

- `results/`: 애드혹 및 야간 스위트 출력
- `baselines/`: 회귀 검사에 사용된 패리티 기준선 저장
- `artifacts/`: 작업당 자식 프로세스 작업 영역 및 임시 데이터베이스
- `release/`: 릴리스급 JSON, 마크다운 및 HTML 요약

정식으로 출판된 아티팩트 세트에는 다음이 포함됩니다.

- `release-ga.json`
- `release-ga.md`
- `release-ga.html`
- `env-manifest.json`
- `latest-benchmark-summary.md`

## 그 주장 을 주 의 깊이 읽어 봄

Truthound의 공개된 비교는 의도적으로 좁고 정확하다.

- 이 기능은 비슷한 결정론적 핵심 검사와 SQLite 푸시다운 워크로드를 다룹니다.
- 모든 Great Expectations 기능 영역에 대해 담요 우월성을 주장하지 않습니다.
- 현재 릴리스 등급 아티팩트 집합을 설명하기위한 것입니다, 모든 가능한 미래의 작업 부하
- 모든 검증자 카테고리가 기본적으로 메트릭 중복 제거 또는 단일 패스 실행을 사용한다는 증거로 읽혀서는 안됩니다.

## 함께 읽을 문서

- [벤치마크 방법론](benchmark-methodology.md)
- [Great Expectations 비교](gx-parity.md)
- [작업량 카탈로그](benchmark-workloads.md)
- [문서 배포 검증](docs-deployment-verification.md)
- [아키텍처](../concepts/architecture.md)
