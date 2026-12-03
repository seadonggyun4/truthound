# 벤치마크 명령

Truthound 작업을 측정하고 비교하기 위한 성능 테스트 명령.

!!! note "HTML 보고서 종속성"
    HTML 벤치마크 보고서에는 Jinja2가 필요합니다. 설치: `pip install truthound[reports]`

## 빠른 시작

```bash
# Run quick benchmark suite
truthound benchmark run --suite quick

# Run single 'profile' benchmark
truthound benchmark run profile

# List available benchmarks
truthound benchmark list

# Compare results
truthound benchmark compare baseline.json current.json

# Run the Truthound vs GX parity suite
truthound benchmark parity --suite pr-fast --frameworks truthound
```

## 개요

| 명령 | 설명 | 주요 사용 사례 |
|---------|-------------|------------------|
| [`run`](run.md) | 성능 벤치마크 실행 | 성능 테스트 |
| [`list`](list.md) | 사용 가능한 벤치마크 목록 | 발견 |
| [`compare`](compare.md) | 벤치마크 결과 비교 | 회귀 감지 |
| [`parity`](parity.md) | 리포 트랙 Truthound 대 GX 패리티 스위트 실행 | 릴리스 등급 확인 |

!!! tip "일반적인 실수"
    `profile`, `check`, `scan`는 하위 명령이 아닌 **벤치마크 이름**입니다.
    `benchmark run profile`이 아닌 `benchmark profile`을 사용하십시오.

## 벤치마크란 무엇인가?

벤치 마크는 Truthound 작업의 성능을 측정합니다.

- **프로파일링 벤치마크** - 데이터 프로파일링 속도 측정
- **검증 벤치마크** - 검증 처리량 측정
- **I/O 벤치마크** - 읽기/쓰기 성능 측정
- **회귀 감지** - 기준선과 비교

## 벤치마크 스위트

| 검증 스위트 | 예상 시간 | 설명 | 사용 사례 |
|-------|---------------|-------------|----------|
| `quick` | ~5 초 | 빠른 검증 (1K 행) | 빠른 검사 |
| `ci` | ~15 초 | CI/CD 최적화(10K 행) | 자동 파이프라인 |
| `full` | ~30 초 | 핵심 벤치마크 (10K 행) | 종합적인 테스트 |
| `profiling` | ~10 초 | 프로파일링 관련 벤치마크 | 프로필 성능 |
| `validation` | ~10 초 | Validation 관련 벤치마크 | 검증기 성능 |

## 리뷰 쓰기

| 검증 스위트 | 설명 |
| --- | --- |
| `pr-fast` | 리포 트랙된 로컬 정확한 워크로드에서의 Truthound 전용 연기 |
| `nightly-core` | 지역 정확한 Truthound 대 GX 패리티 스위트 |
| `nightly-sql` | SQLite 패리티와 DuckDB 그림자 작업 부하 |
| `release-ga` | 로컬 정확한 + SQLite 정확한 고정 실행기 검증 스위트 |

## 데이터 크기 사전 설정

| 크기 | 설명 | 대략적인 행 |
|------|-------------|------------------|
| `tiny` | 매우 작은 데이터 세트 | ~1,000 |
| `small` | 작은 데이터셋 (기본값) | ~10,000 |
| `medium` | 중간 데이터 세트 | ~100,000 |
| `large` | 큰 데이터 세트 | ~1,000,000 |
| `xlarge` | 매우 큰 데이터 세트 | ~10,000,000 |

## 워크플로우

```mermaid
graph LR
    A[benchmark list] --> B[Select Benchmark]
    B --> C[benchmark run]
    C --> D[Results]
    C --> E[--save-baseline]
    E --> F[baseline.json]
    C --> G[--compare-baseline]
    G --> H[Regression Report]
    D --> I[benchmark compare]
    I --> H
```

## 간단한 예제

### 벤치마크 실행

```bash
# Run specific benchmark
truthound benchmark run profile --size small

# Run benchmark suite (~5 seconds)
truthound benchmark run --suite quick

# CI/CD suite (~15 seconds)
truthound benchmark run --suite ci

# Custom row count
truthound benchmark run check --rows 1000000
```

### 목록 벤치마크

```bash
# List all benchmarks
truthound benchmark list

# JSON output
truthound benchmark list --format json
```

### 결과 비교

```bash
# Compare two benchmark results (JSON format auto-detected from .json extension)
truthound benchmark compare baseline.json current.json

# Custom threshold
truthound benchmark compare old.json new.json --threshold 5.0

# Run the nightly local comparison suite
truthound benchmark parity --suite nightly-core --frameworks both --backend local --strict
```

[최근 검증한 벤치마크 결과](../../releases/latest-benchmark-summary.md)에 게시된 결과를 참조하십시오.

## CI/CD 연동

### GitHub 액션

```yaml
jobs:
  benchmark:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Run Benchmarks
        run: |
          truthound benchmark run --suite ci \
            -o benchmark_results.json \
            --format json

      - name: Compare with Baseline
        run: |
          truthound benchmark compare \
            benchmarks/baseline.json \
            benchmark_results.json \
            --threshold 10.0

      - name: Upload Results
        uses: actions/upload-artifact@v4
        with:
          name: benchmark-results
          path: benchmark_results.json
```

### 기준 관리

```bash
# Save new baseline
truthound benchmark run --suite ci --save-baseline

# Compare against saved baseline
truthound benchmark run --suite ci --compare-baseline
```

## 성능 지표

| 지표 | 설명 |
|--------|-------------|
| `execution_time` | 총 실행 시간(초) |
| `throughput` | 초당 처리되는 기록 |
| `memory_peak` | 피크 메모리 사용량(MB) |
| `iterations` | 벤치마크 반복 횟수 |

## 사용 사례

### 1. 빠른 개발 피드백

```bash
# Fast verification during development (~5 seconds)
truthound benchmark run --suite quick
```

### 2. CI/CD 성능 테스트

```bash
# CI-optimized suite (~15 seconds)
# JSON format auto-detected from .json extension
truthound benchmark run --suite ci -o results.json
```

### 3. 회귀 탐지

```bash
# Before changes
truthound benchmark run --suite ci --save-baseline

# After changes
truthound benchmark run --suite ci --compare-baseline
```

### 4. 크기 스케일링 분석

```bash
# Test different data sizes (JSON format auto-detected)
for size in tiny small medium large; do
  truthound benchmark run profile --size $size -o "results_${size}.json"
done
```

### 5. 포괄적인 테스트

```bash
# Full suite for thorough testing (~30 seconds)
truthound benchmark run --suite full --iterations 5
```

## 명령 참조

- [run](run.md) - 성능 벤치마크 실행
- [list](list.md) - 사용 가능한 벤치 마크 목록
- [compare](compare.md) - 벤치마크 결과 비교
- [parity](parity.md) - GX 패리티 스위트와 Truthound 실행

## 관련 문서

- [공연안내](../../guides/performance.md)
- [CI/CD 연동](../../guides/ci-cd.md)
