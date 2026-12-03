# truthound benchmark run

성능 벤치마크를 실행합니다.

## 명령 구문

```bash
truthound benchmark run [BENCHMARK] [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `benchmark` | 아니요 | 실행 할 특정 벤치 마크 (e.g., 프로필, 확인, 스캔) |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--suite` | `-s` | None | 벤치 마크 스위트 (빠른, 시, 전체, 프로파일 링, 검증) |
| `--size` | | `small` | 행 수 프리셋: tiny, small, medium, large, xlarge, stress |
| `--rows` | `-r` | None | 행 수 (과대 --size) |
| `--iterations` | `-i` | `3` | 반복 횟수 |
| `--warmup` | `-w` | `1` | 워밍업 반복 |
| `--output` | `-o` | None | 출력 파일 경로 |
| `--format` | `-f` | 자동 | 출력 형식 (json, html). `-o` 파일 확장자에서 자동 감지 |
| `--save-baseline` | | `false` | 결과를 기준점으로 저장 |
| `--compare-baseline` | | `false` | 기존 기준선과 비교 |
| `--verbose` | `-v` | `false` | 축 어적 기록 |

콘솔과 JSON 출력에는 선택적인 HTML 리포트 의존성이 필요하지 않습니다. HTML 출력을 사용하려면 `truthound[reports]`를 설치하세요.

## 설명

`benchmark run` 명령은 성능 벤치마크를 실행합니다.

1. **준비** 테스트 데이터(크기 사전 설정 기준)
2. **따뜻하게** 초기 반복
3. **실행** 벤치마크 반복
4. **수집** 타이밍 및 메모리 측정
5. **보고서** 결과 및 통계

## 벤치마크 스위트

| 검증 스위트 | 예상 시간 | 설명 | 포함되는 benchmarks |
|-------|---------------|-------------|---------------------|
| `quick` | ~5 초 | 빠른 검증 | 프로필, 확인, 학습 (1K 행) |
| `ci` | ~15 초 | CI/CD 최적화 | 프로필, 확인, 학습, 비교, 스캔 (10K 행) |
| `full` | ~30 초 | 핵심 벤치마크 | 프로파일, 확인, 학습, 비교, 스캔, 처리량 (10K 행) |
| `profiling` | ~10 초 | 프로파일링 집중 | 모든 프로파일링 카테고리 벤치마크 |
| `validation` | ~10 초 | 검사 집중 | 모든 검증 카테고리 벤치마크 |

## 데이터 크기 사전 설정

| 크기 | 행 | 메모리 | 사용 사례 |
|------|------|--------|----------|
| `tiny` | ~1,000 | < 10MB 이상 | 빠른 테스트 |
| `small` | ~10,000 | < 50MB 이상 | 개발 |
| `medium` | ~100,000 | ~ 200메가바이트 | 기본값 |
| `large` | ~1,000,000 | ~ 1GB의 | 성능 테스트 |
| `xlarge` | 약 10,000,000 | 약 5 GB | 대규모 성능 검증 |
| `stress` | 100,000,000 | 작업에 따라 달라짐 | 명시적 대규모 스트레스 검증 |

## 예제

### 특정 벤치마크 실행

```bash
truthound benchmark run profile --size small
```

출력:
```
======================================================================
  BENCHMARK: single:profile
======================================================================

Environment: Python 3.13 on Darwin
Polars: 1.x, Truthound: 1.x

Results: 1/1 passed (100%)
Total Duration: 142.58ms

  [PROFILING]
    ✓ profile: 0.72ms (13.84M rows/s)

======================================================================
```

### 벤치마크 스위트 실행

```bash
# Quick suite for fast verification (~5 seconds)
truthound benchmark run --suite quick

# CI/CD optimized suite (~15 seconds)
truthound benchmark run --suite ci

# Full benchmark suite (~30 seconds)
truthound benchmark run --suite full
```

### 사용자 정의 행 수

```bash
# Override size preset with exact row count
truthound benchmark run check --rows 1000000
```

### 사용자 지정 반복

```bash
# More iterations for accuracy
truthound benchmark run profile --iterations 10 --warmup 2
```

### 결과 저장

```bash
# JSON output (auto-detected from .json extension)
truthound benchmark run --suite ci -o results.json

# HTML report (auto-detected from .html extension)
truthound benchmark run --suite full -o report.html

# Explicit format (overrides auto-detection)
truthound benchmark run --suite ci -o results.dat --format json
```

!!! note "자동 감지 형식"
    출력 형식은 파일 확장자에서 자동으로 감지됩니다.

    - `.json` → JSON 형식 (`benchmark compare`에 필요)
    - `.html` / `.htm` → HTML 형식 (`pip install truthound[reports]` 필요)
    - 기타 확장 프로그램 → JSON 형식 (파일 출력의 기본값)

!!! warning "HTML 보고서 종속성"
    HTML 보고서에는 Jinja2가 필요합니다. 다음을 사용하여 설치합니다.
    ```bash
    pip install truthound[reports]
    ```

출력 파일(`results.json`):
```json
{
  "suite_name": "ci",
  "started_at": "2025-01-15T10:30:00Z",
  "completed_at": "2025-01-15T10:30:15Z",
  "environment": {
    "python_version": "3.13.1",
    "polars_version": "1.x",
    "truthound_version": "1.x",
    "platform": "Darwin",
    "architecture": "arm64",
    "cpu_count": 10,
    "memory_total_gb": 36.0
  },
  "results": [
    {
      "benchmark_name": "profile",
      "benchmark_category": "profiling",
      "parameters": {
        "row_count": 10000,
        "iterations": 3
      },
      "metrics": {
        "timing": {
          "mean_seconds": 0.00072,
          "std_dev_seconds": 0.00011,
          "min_seconds": 0.00060,
          "max_seconds": 0.00090
        },
        "throughput": {
          "rows_per_second": 13840000
        }
      },
      "status": "passed"
    }
  ]
}
```

### 기준 관리

```bash
# Save results as baseline
truthound benchmark run --suite ci --save-baseline
```

출력:
```
Baseline saved to: .benchmarks/baseline.json
```

```bash
# Compare against baseline
truthound benchmark run --suite ci --compare-baseline
```

출력:
```
Benchmark Comparison
====================
Baseline: 2025-01-14 (ci suite)
Current:  2025-01-15 (ci suite)

Benchmark    Baseline    Current     Change      Status
───────────────────────────────────────────────────────────────────
profile      0.376s      0.382s      +1.6%       OK
check        0.524s      0.498s      -5.0%       IMPROVED
scan         0.245s      0.289s      +18.0%      REGRESSION
───────────────────────────────────────────────────────────────────

Status: REGRESSION DETECTED (1 benchmark)
Exit code: 1
```

### 동사 출력

```bash
truthound benchmark run profile --verbose
```

벤치마크 내에서 각 작업에 대한 자세한 타이밍을 표시합니다.

## 사용 사례

### 1. 개발 테스트

```bash
# Quick check during development
truthound benchmark run profile --size tiny --iterations 3
```

### 2. 성능 최적화

```bash
# Detailed benchmark before optimization
truthound benchmark run --suite full -o before.json --format json

# ... make changes ...

# Compare after optimization
truthound benchmark compare before.json after.json
```

### 3. CI/CD 통합

```yaml
# GitHub Actions
- name: Performance Benchmark
  run: |
    truthound benchmark run --suite ci \
      --compare-baseline \
      --threshold 15.0
```

### 4. 크기 스케일링 분석

```bash
# Test performance at different scales
for size in tiny small medium large; do
  truthound benchmark run profile \
    --size $size \
    -o "profile_${size}.json" \
    --format json
done
```

### 5. 스트레스 테스트

```bash
# Large-scale stress test
truthound benchmark run --suite full \
  --size xlarge \
  --iterations 3 \
  -o stress_test.html \
  --format html
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류(--compare-baseline으로 회귀 감지, 유효하지 않은 인수 또는 벤치마크 오류) |

## 관련 명령

- [`benchmark list`](list.md) - 사용 가능한 벤치 마크 목록
- [`benchmark compare`](compare.md) - 벤치마크 결과 비교

## 관련 문서

- [벤치마크 개요](index.md)
- [공연안내](../../guides/performance.md)

### 네이티브 실행과 저장 증거

`BenchmarkConfig`는 양수 측정 횟수, 음수가 아닌 준비 반복 횟수와 유한한
시간·메모리·cooldown 설정을 검증합니다. 시간·프로세스 RSS 검사는 setup과
반복 전후에 적용하며 실행 중인 단일 반복을 강제로 중단하지 않습니다. 실행
실패에도 teardown을 수행합니다. 실패하거나 빈 측정은 네이티브 성능 임계값과
비교를 통과할 수 없습니다. 상대 임계값은 일치하는 성공 기준값이 필요합니다.

저장된 `SuiteResult` 증거는 모든 원본 측정 시간, 사용자 지표, 환경 시각,
실행 시각, 매개변수와 태그를 포함합니다. 쓰기는 원자적 교체를 사용합니다.
읽기는 실제 결과를 복원하며 중복 JSON 키, 비유한 값, 반복 횟수 불일치와
64 MiB 초과 파일을 거부합니다. 원본 측정값이 없는 과거 요약 파일은 손실 없이
복원할 수 없어 비교 전에 다시 실행해야 하며, 비어 있는 성공 기준으로 바꾸지
않습니다. 기존 기준·이력 파일의 손상은 오류로 전파합니다. 이력 재로딩은 모든
파일을 검증한 후 메모리 목록을 교체합니다.

`RegressionDetector.save_baseline`은 현재 기준과 고유 시각의 이력 파일을
기록합니다. 각 교체는 원자적이지만 두 파일이 단일 트랜잭션은 아니므로 오류 시
한 파일만 기록될 수 있습니다. 저장된 기준은 증거이며 그 자체로 릴리스 수준
parity 결과가 되지 않습니다.

네이티브 데이터 생성기는 `GeneratorConfig`를 캡처·검증합니다. 0을 포함한
지정 시드는 기본 표 값·사용자 열·UUID를 제어합니다. 중복 주입 후에도
`row_count`는 출력 행 수를 유지하고 null 주입은 열 dtype을 보존합니다.
`ColumnSpec.null_ratio=None`은 전역 비율을 상속하며 명시적 0은 해당 열의
null을 끕니다. Sparse 패턴은 의도적으로 최소 80% null을 적용합니다.
Cardinality 제한은 null 주입 전에 적용합니다. 수치 패턴은 범위를 지키고
JSON·URL 열은 지정 형식의 값을 생성합니다. 지원하지 않는 타입·패턴·매개변수
조합은 관련 없는 문자열을 조용히 생성하지 않고 실패합니다.

`parallelize`는 사용자 표 열의 작업자(최대 4개)를 제어하며 같은 시드의
병렬·순차 출력은 일치합니다. `chunk_size`는 출력 청크 배치를 제어합니다.
고정 스키마 생성기는 네이티브 경로를 사용하고 사용자 열 명세는 표 생성기에
적용됩니다. 시간 간격은 시계열·금융 타임스탬프에 실제 적용되며 0을 포함한
요청 행 수를 유지합니다. 생성은 여전히 프레임을 구체화하며 청크 배치나
`generate_lazy()`가 제한된 메모리 스트리밍을 보장하지는 않습니다.

Suite 비교는 비어 있지 않은 고유 벤치마크 이름이 양쪽에서 일치해야 합니다. 누락·중복 측정은 부분 비교 성공으로 처리하지 않고 오류를 발생시킵니다. 비교 판정 임계값은 유한한 음수가 아닌 수여야 합니다.
