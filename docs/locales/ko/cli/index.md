# CLI 참조

CLI는 터미널, 셸 스크립트 또는 CI 작업에서 Truthound을 실행하는 가장 빠른 방법입니다. 파이썬 코드에 Truthound을 내장하지 않고 파일 기반 유효성 검사, 프로파일링, 문서 생성, 체크 포인트, 벤치 마크 흐름 또는 스캐폴딩을 원할 때 사용하십시오.

## 설치

```bash
pip install truthound
```

설치 후 `truthound` 명령을 전 세계적으로 사용할 수 있습니다.

## CLI를 사용할 때

CLI를 원하는 때에 선택하세요:

- 쉘 우선 검증 워크플로우
- 명시적인 명령으로 간단한 CI 또는 cron 실행
- 모든 사람에게 파이썬을 작성하도록 요청하지 않고 팀 친화적 인 재현성
- 프로파일링, 문서 생성, 플러그인 스캐폴딩 및 벤치마크 명령에 빠르게 액세스

!!! note "CLI vs 파이썬 API"
    CLI는 파일 입력만 지원합니다. SQL 데이터베이스(PostgreSQL, MySQL, SQLite), Spark DataFrames 또는 클라우드 웨어하우스(BigQuery, Snowflake, Redshift, Databricks)는 [Python API](../python-api/index.md)에서 `source=` 매개변수를 사용하세요.

## 추천된 읽는 경로

1. `truthound check` 첫 번째 유효성 검사
2. 프로파일 기반 스위트 생성을 위한 프로파일러 명령
3. 자동화를 위한 체크포인트 명령
4. 확장 개발에 쓰는 플러그인 명령과 기본 파일 생성 명령

플랫폼을 아직 배우고 있다면 [시작하기](../getting-started/index.md)으로 시작하십시오. 이미 기능 영역을 알고 있다면 아래 명령 그룹 페이지로 직접 이동하십시오.

## 지원되는 입력 형식

| 형식 | 확장 기능 | 설명 |
|--------|-----------|-------------|
| CSV | `.csv` | 콤마로 구분된 값 |
| JSON | `.json` | 표준 JSON 배열 |
| Parquet | `.parquet` | 열상 저장 형식 |
| NDJSON | `.ndjson` | JSON으로 구분된 줄 바꾸기 |
| JSONL | `.jsonl` | JSON 라인 (NDJSON과 동일) |

## 빠른 참조

### 핵심 명령 요약

| 명령 | 인수 | 옵션 |
|---------|-----------|---------|
| `learn` | FILE (필수) | `--output, -o` (schema.yaml), `--no-constraints` |
| `check` | FILE (필수) | `--validators, -v`, `--min-severity, -s` (low/medium/high/critical), `--schema`, `--auto-schema`, `--format, -f` (console/json/html), `--output, -o`, `--strict` |
| `scan` | FILE (필수) | `--format, -f` (console/json/html), `--output, -o` |
| `mask` | FILE (필수) | `--output, -o` (필수), `--columns, -c`, `--strategy, -s` (redact/hash/fake), `--strict` |
| `profile` | FILE (필수) | `--format, -f` (console/json), `--output, -o` |
| `compare` | BASELINE CURRENT (필수) | `--columns, -c`, `--method, -m` (auto/ks/psi/chi2/js), `--threshold, -t`, `--format, -f` (console/json), `--output, -o`, `--strict` |

### 프로파일러 명령 요약

| 명령 | 인수 | 옵션 |
|---------|-----------|---------|
| `auto-profile` | FILE (필수) | `--output, -o`, `--format, -f` (console/json/yaml), `--patterns/--no-patterns`, `--correlations/--no-correlations`, `--sample, -s`, `--top-n` (10) |
| `generate-suite` | PROFILE_FILE (필수) | `--output, -o`, `--format, -f` (yaml/json/python/toml/checkpoint), `--strictness, -s` (loose/medium/strict), `--include, -i`, `--exclude, -e`, `--min-confidence` (low/medium/high), `--name, -n`, `--preset, -p`, `--config, -c`, `--group-by-category`, `--code-style` (functional/class_based/declarative) |
| `quick-suite` | FILE (필수) | `--output, -o`, `--format, -f` (yaml/json/python/toml/checkpoint), `--strictness, -s` (loose/medium/strict), `--include, -i`, `--exclude, -e`, `--min-confidence`, `--name, -n`, `--preset, -p`, `--sample-size` |
| `list-formats` | - | - |
| `list-presets` | - | - |
| `list-categories` | - | - |

### 체크포인트 명령 요약 <span id="checkpoint-commands-summary"></span>

!!! warning "체크포인트 vs 실시간 체크포인트"
    `truthound checkpoint`은 **CI/CD 파이프라인**(YAML 구성 파일 기반)입니다.

    **스트리밍 검증** 상태 관리, 사용 [`truthound realtime checkpoint`](#realtime-commands-summary).

| 명령 | 인수 | 옵션 |
|---------|-----------|---------|
| `checkpoint run` | NAME (필수) | `--config, -c` (truthound.yaml), `--data, -d`, `--validators, -v`, `--output, -o`, `--format, -f` (console/json), `--strict`, `--store`, `--slack`, `--webhook`, `--github-summary` |
| `checkpoint list` | - | `--config, -c`, `--format, -f` (console/json) |
| `checkpoint validate` | CONFIG_FILE (필수) | `--strict, -s` |
| `checkpoint init` | - | `--output, -o` (truthound.yaml), `--format, -f` (yaml/json) |

### ML 명령 요약

| 명령 | 인수 | 옵션 |
|---------|-----------|---------|
| `ml anomaly` | FILE (필수) | `--method, -m` (zscore/iqr/mad/isolation_forest), `--contamination, -c` (0.1), `--columns`, `--output, -o`, `--format, -f` (console/json) |
| `ml drift` | BASELINE CURRENT (필수) | `--method, -m` (distribution/feature/multivariate), `--threshold, -t` (0.1), `--columns`, `--output, -o` |
| `ml learn-rules` | FILE (필수) | `--output, -o` (learned_rules.json), `--strictness, -s` (loose/medium/strict), `--min-confidence` (0.9), `--max-rules` (100) |

### 문서 명령 요약

| 명령 | 인수 | 옵션 |
|---------|-----------|---------|
| `docs generate` | PROFILE_FILE (필수) | `--output, -o`, `--title, -t` ("Data Profile Report"), `--subtitle, -s`, `--theme` (light/dark/minimal), `--format, -f` (html/pdf) |
| `docs themes` | - | - |

### 실시간 명령 요약 <span id="realtime-commands-summary"></span>

!!! warning "실시간 체크포인트 vs 체크포인트"
    `truthound realtime checkpoint`은 **스트리밍 검증** 상태 관리 (`--dir`)에 대 한입니다.

    **CI/CD 파이프라인**의 경우 [`truthound checkpoint`](#checkpoint-commands-summary)을 사용합니다.

| 명령 | 인수 | 옵션 |
|---------|-----------|---------|
| `realtime validate` | SOURCE (필수) | `--validators, -v`, `--batch-size, -b` (1000), `--max-batches` (10, 0=무제한), `--output, -o` |
| `realtime monitor` | SOURCE (필수) | `--interval, -i` (5), `--duration, -d` (60, 0=무제한) |
| `realtime checkpoint list` | - | `--dir, -d` (./checkpoints), `--format, -f` (console/json) |
| `realtime checkpoint show` | CHECKPOINT_ID (필수) | `--dir, -d` |
| `realtime checkpoint delete` | CHECKPOINT_ID (필수) | `--dir, -d`, `--force, -f` |

### 벤치마크 명령 요약

| 명령 | 인수 | 옵션 |
|---------|-----------|---------|
| `benchmark run` | BENCHMARK (optional) | `--suite, -s` (quick/ci/full/profiling/validation), `--size` (tiny/small/medium/large/xlarge), `--rows, -r`, `--iterations, -i` (5), `--warmup, -w` (2), `--output, -o`, `--format, -f` (console/json/html), `--save-baseline`, `--compare-baseline`, `--verbose, -v` |
| `benchmark list` | - | `--format, -f` (console/json) |
| `benchmark compare` | BASELINE CURRENT (필수) | `--threshold, -t` (10.0%), `--format, -f` (console/json) |
| `benchmark parity` | - | `--suite` (`pr-fast`/`nightly-core`/`nightly-sql`/`release-ga`), `--frameworks` (`truthound`/`gx`/`both`), `--backend`, `--output`, `--save-baseline`, `--compare-baseline`, `--strict` |

### 기본 파일 생성 명령 요약

| 명령 | 인수 | 옵션 |
|---------|-----------|---------|
| `new validator` | NAME (필수) | `--output, -o` (.), `--template, -t` (basic/column/pattern/range/comparison/composite/full), `--author, -a`, `--description, -d`, `--category, -c` (custom), `--tests/--no-tests` (--tests), `--docs/--no-docs` (--no-docs), `--severity, -s` (MEDIUM), `--pattern`, `--min`, `--max` |
| `new reporter` | NAME (필수) | `--output, -o` (.), `--template, -t` (basic/full), `--author, -a`, `--description, -d`, `--tests/--no-tests` (--tests), `--docs/--no-docs` (--no-docs), `--extension, -e` (.txt), `--content-type` (text/plain) |
| `new plugin` | NAME (필수) | `--output, -o` (.), `--type, -t` (validator/reporter/hook/datasource/action/full), `--author, -a`, `--description, -d`, `--tests/--no-tests` (--tests), `--min-version` (defaults to current Truthound release), `--python` (3.10) |
| `new list` | - | `--verbose, -v` |
| `new templates` | SCAFFOLD_TYPE (필수) | - |

### 플러그인 명령 요약

| 명령 | 인수 | 옵션 |
|---------|-----------|---------|
| `plugins list` | - | `--type, -t` (validator/reporter/hook/datasource/action/custom), `--state, -s` (discovered/loading/loaded/active/inactive/error/unloading), `--verbose, -v`, `--json` |
| `plugins info` | NAME (필수) | `--json` |
| `plugins load` | NAME (필수) | `--activate/--no-activate` (--activate) |
| `plugins unload` | 이름 (필수) | - |
| `plugins enable` | 이름 (필수) | - |
| `plugins disable` | 이름 (필수) | - |
| `plugins create` | NAME (필수) | `--output, -o` (.), `--type, -t` (validator/reporter/hook/custom), `--author` |

## 전역 설정

이러한 옵션은 모든 명령에 사용할 수 있습니다.

| 옵션 | 설명 |
|--------|-------------|
| `--help` | 도움말 메시지 표시 및 종료 |
| `--version` | 버전 표시 및 종료 |

## 명령 그룹

### [Core 명령](core/index.md)

필수 데이터 품질 운영:

| 명령 | 설명 |
|---------|-------------|
| [`learn`](core/learn.md) | 데이터에서 스키마 배우기 |
| [`check`](core/check.md) | 데이터 품질 검증 |
| [`scan`](core/scan.md) | PII 스캔 |
| [`mask`](core/mask.md) | 민감한 데이터 마스크 |
| [`profile`](core/profile.md) | 데이터 프로필 생성 |
| [`compare`](core/compare.md) | 데이터 표류 감지 |

### [프로파일러 명령](profiler/index.md)

고급 프로파일링 및 규칙 생성:

| 명령 | 설명 |
|---------|-------------|
| [`auto-profile`](profiler/auto-profile.md) | 자동 감지 기능을 갖춘 프로필 |
| [`generate-suite`](profiler/generate-suite.md) | 프로필에서 유효성 검사 규칙 생성 |
| [`quick-suite`](profiler/quick-suite.md) | 한 단계의 프로파일링 및 규칙 생성 |
| `list-formats` | 지원되는 출력 형식 목록 |
| `list-presets` | 사용 가능한 사전 설정 목록 |
| `list-categories` | 목록 규칙 카테고리 |

### [체크포인트 명령](checkpoint/index.md)

CI/CD 파이프라인 통합:

| 명령 | 설명 |
|---------|-------------|
| [`checkpoint run`](checkpoint/run.md) | 검증 파이프라인 실행 |
| [`checkpoint list`](checkpoint/list.md) | 사용 가능한 체크포인트 목록 |
| [`checkpoint validate`](checkpoint/validate.md) | 설정 검사 |
| [`checkpoint init`](checkpoint/init.md) | 샘플 설정 초기화 |

### [ML 명령](ml/index.md)

기계 학습 기반 탐지:

| 명령 | 설명 |
|---------|-------------|
| [`ml anomaly`](ml/anomaly.md) | 이상 을 탐지 함 |
| [`ml drift`](ml/drift.md) | 데이터 표류 감지 |
| [`ml learn-rules`](ml/learn-rules.md) | 검증 규칙 학습 |

### 계보 명령 요약

| 명령 | 인수 | 옵션 |
|---------|-----------|---------|
| `lineage show` | LINEAGE_FILE (필수) | `--node, -n`, `--direction, -d` (upstream/downstream/both), `--format, -f` (console/json/dot) |
| `lineage impact` | LINEAGE_FILE NODE (필수) | `--max-depth` (-1), `--output, -o` |
| `lineage visualize` | LINEAGE_FILE (필수) | `--output, -o` (필수), `--renderer, -r` (d3/cytoscape/graphviz/mermaid), `--theme, -t` (light/dark), `--focus, -f` |

### [계보 명령](lineage/index.md)

데이터 계보 추적:

| 명령 | 설명 |
|---------|-------------|
| [`lineage show`](lineage/show.md) | 계보 정보 표시 |
| [`lineage impact`](lineage/impact.md) | 변경 영향 분석 |
| [`lineage visualize`](lineage/visualize.md) | 계보 시각화 생성 |

### [문서 명령](docs/index.md)

문서 생성:

| 명령 | 설명 |
|---------|-------------|
| [`docs generate`](docs/generate.md) | HTML/PDF 보고서 생성 |
| [`docs themes`](docs/themes.md) | 사용 가능한 테마 목록 |

### 로컬 프로파일 뷰어

프로파일을 탐색하는 선택형 UI이며 `dashboard` extra를 별도로 설치합니다:

| 명령 | 설명 |
|---------|-------------|
| [로컬 프로파일 뷰어](dashboard.md) | 선택형 Reflex UI로 프로파일 조회, 정적 리포트 생성과 별개 |

### [실시간 명령](realtime/index.md)

스트리밍 검증:

| 명령 | 설명 |
|---------|-------------|
| [`realtime validate`](realtime/validate.md) | 스트리밍 데이터 검증 |
| [`realtime monitor`](realtime/monitor.md) | 검증 지표 모니터링 |
| [`realtime checkpoint`](realtime/checkpoint/index.md) | 검증 체크포인트 관리 |

### [벤치마크 명령](benchmark/index.md)

성능 테스트:

| 명령 | 설명 |
|---------|-------------|
| [`benchmark run`](benchmark/run.md) | 성능 벤치마크 실행 |
| [`benchmark list`](benchmark/list.md) | 사용 가능한 벤치마크 목록 |
| [`benchmark compare`](benchmark/compare.md) | 벤치마크 결과 비교 |
| [`benchmark parity`](benchmark/parity.md) | GX 패리티 스위트과의 릴리스 등급 Truthound 실행 |

### [기본 파일 생성 명령](scaffolding/index.md)

코드 생성:

| 명령 | 설명 |
|---------|-------------|
| [`new validator`](scaffolding/new-validator.md) | 사용자 정의 검증기 만들기 |
| [`new reporter`](scaffolding/new-reporter.md) | 사용자 지정 리포터 만들기 |
| [`new plugin`](scaffolding/new-plugin.md) | 플러그인 패키지 만들기 |
| [`new list`](scaffolding/new-list.md) | 생성할 수 있는 템플릿 유형 나열 |
| [`new templates`](scaffolding/new-templates.md) | 사용 가능한 템플릿 목록 |

### [플러그인 명령](plugin/index.md)

플러그인 관리:

| 명령 | 설명 |
|---------|-------------|
| [`plugins list`](plugin/list.md) | 발견된 플러그인 목록 |
| [`plugins info`](plugin/info.md) | 플러그인 상세 정보 보기 |
| [`plugins load`](plugin/load.md) | 플러그인 불러오기 |
| [`plugins unload`](plugin/unload.md) | 플러그인 언로드 |
| [`plugins enable`](plugin/enable.md) | 플러그인 활성화 |
| [`plugins disable`](plugin/disable.md) | 플러그인 비활성화 |
| [`plugin create`](plugin/create.md) | 플러그인 템플릿 생성 |

## 종료 코드

| 코드 | 의미 |
|------|---------|
| 0 | 성공 |
| 1 | 일반 오류 또는 유효성 검사 실패(`--strict` 사용) |
| 2 | 사용 오류 (잘못된 인자) |

## 간단한 예제

```bash
# Learn schema from data
truthound learn data.csv -o schema.yaml

# Validate data quality
truthound check data.csv --strict

# Scan for PII
truthound scan customers.csv

# Mask sensitive data
truthound mask data.csv -o masked.csv --strategy hash

# Generate data profile
truthound profile data.csv --format json -o profile.json

# Compare datasets for drift
truthound compare baseline.csv current.csv --method psi
```
