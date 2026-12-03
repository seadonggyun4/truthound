# truthound benchmark compare

성능 회귀 또는 개선을 감지하기 위해 두 가지 벤치마크 결과를 비교합니다.

## 명령 구문

```bash
truthound benchmark compare <baseline> <current> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `baseline` | 예 | 기준점 벤치마크 결과 경로(JSON 형식 필요) |
| `current` | 예 | 현재 벤치마크 결과 경로(JSON 형식 필요) |

!!! note "JSON 형식 필요"
    두 입력 파일은 모두 `benchmark run`의 JSON 벤치마크 결과여야 합니다.
    이 명령은 파일 확장자가 `.json`이 아닌 경우 경고합니다.

    ```bash
    # Generate benchmark results (JSON format auto-detected from .json extension)
    truthound benchmark run --suite ci -o results.json
    ```

!!! warning "일반적인 실수"
    이 명령은 데이터 파일이 아닌 **벤치마크 결과 파일**을 비교합니다.
    데이터 파일(CSV, Parquet 등)을 전달하면 유용한 오류가 표시됩니다.

    ```
    Warning: baseline file 'data.csv' does not have .json extension.
    This command compares benchmark result JSON files, not data files.

    Did you mean to run a benchmark first?
      truthound benchmark run --suite ci -o baseline.json
    ```

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--threshold` | `-t` | `10.0` | 성능 차이 임계값 (%) |
| `--format` | `-f` | `console` | 출력 형식(console, json) |

## 설명

`benchmark compare` 명령은 벤치마크 결과를 비교합니다.

1. **로드** 기준선 및 현재 벤치마크 결과
2. **비교** 벤치마크 일치 측정 항목
3. **계산** 퍼센트 변화
4. **보고서** 회귀 및 개선
5. 회귀가 검출하는 경우에 **반환** 종료 부호 1

## 예제

### 기본 비교

```bash
truthound benchmark compare baseline.json current.json
```

출력:
```
Benchmark Comparison
====================
Baseline: baseline.json (2025-01-14)
Current:  current.json (2025-01-15)
Threshold: 10.0%

Results
───────────────────────────────────────────────────────────────────
Benchmark       Baseline    Current     Change      Status
───────────────────────────────────────────────────────────────────
profile         0.376s      0.382s      +1.6%       OK
check           0.524s      0.498s      -5.0%       IMPROVED
scan            0.245s      0.289s      +18.0%      REGRESSION
compare         0.412s      0.425s      +3.2%       OK
───────────────────────────────────────────────────────────────────

Summary
───────────────────────────────────────────────────────────────────
Total Benchmarks: 4
Improved: 1 (check: -5.0%)
Regressed: 1 (scan: +18.0%)
Unchanged: 2

Status: REGRESSION DETECTED
The following benchmarks exceeded the 10.0% threshold:
  - scan: +18.0% (0.245s → 0.289s)
───────────────────────────────────────────────────────────────────
```

### 사용자 지정 임계값

```bash
# Stricter threshold (5%)
truthound benchmark compare baseline.json current.json --threshold 5.0

# More lenient threshold (20%)
truthound benchmark compare baseline.json current.json --threshold 20.0
```

### JSON 출력

```bash
truthound benchmark compare baseline.json current.json --format json
```

출력:
```json
{
  "baseline_file": "baseline.json",
  "current_file": "current.json",
  "threshold_percent": 10.0,
  "regressions": [
    {
      "name": "scan",
      "baseline_seconds": 0.245,
      "current_seconds": 0.289,
      "change_percent": 18.0
    }
  ],
  "improvements": [
    {
      "name": "check",
      "baseline_seconds": 0.524,
      "current_seconds": 0.498,
      "change_percent": -5.0
    }
  ],
  "has_regressions": true
}
```

## 비교 상태

| 상태 | 조건 | 설명 |
|--------|-----------|-------------|
| `OK` | < threshold 변경 | 수락가능한 범위 안에 |
| `IMPROVED` | Change < 0 | 성능 향상 |
| `REGRESSION` | 변경 > 임계값 | 성능 저하 |

## 사용 사례

### 1. CI/CD 회귀 탐지

```yaml
# GitHub Actions
- name: Run Benchmarks
  run: truthound benchmark run --suite ci -o current.json --format json

- name: Check for Regression
  run: |
    truthound benchmark compare \
      benchmarks/baseline.json \
      current.json \
      --threshold 10.0
```

### 2. 최적화 전후

```bash
# Before optimization
truthound benchmark run --suite full -o before.json --format json

# ... make code changes ...

# After optimization
truthound benchmark run --suite full -o after.json --format json

# Compare
truthound benchmark compare before.json after.json
```

### 3. 출시 검증

```bash
# Compare against last release
truthound benchmark compare \
  releases/v1.0.0_benchmark.json \
  releases/v1.1.0_benchmark.json \
  --threshold 5.0
```

### 4. 매일 성과 추적

```bash
#!/bin/bash
# daily_benchmark.sh
TODAY=$(date +%Y%m%d)
YESTERDAY=$(date -d "yesterday" +%Y%m%d)

# Run today's benchmark
truthound benchmark run --suite ci -o "benchmarks/${TODAY}.json" --format json

# Compare with yesterday
if [ -f "benchmarks/${YESTERDAY}.json" ]; then
  truthound benchmark compare \
    "benchmarks/${YESTERDAY}.json" \
    "benchmarks/${TODAY}.json" \
    --threshold 15.0
fi
```

## 비교 알고리즘

1. **벤치마크 일치** 기준선과 전류 사이의 이름으로
2. **변경 계산**: `((current - baseline) / baseline) * 100`
3. **임계값 적용**: 변경 >= 임계값인 경우 회귀로 표시
4. **상태 보고**: OK, 개선 또는 갱신

## 임계값 지침

| 임계값 | 사용 사례 |
|-----------|----------|
| 5% | 엄격한 운영 출시 |
| 10% | 표준, CI/CD 파이프라인 |
| 15% | 개발, 기능 지점 |
| 20% | 초기 개발, Early Development |

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 (회귀가 감지되지 않음) |
| 1 | 오류 (회귀가 감지되었거나, 유효하지 않은 인수 또는 파일을 찾을 수 없음) |

!!! note "CI/CD 연동"
    회귀에 대한 코드 1을 종료하면 이 명령이 CI/CD 파이프라인에 이상적입니다.
    성능이 임계값을 넘어 저하되면 빌드가 실패합니다.

## 관련 명령

- [`benchmark run`](run.md) - 벤치마크 실행
- [`benchmark list`](list.md) - 사용 가능한 벤치 마크 목록

## 관련 문서

- [벤치마크 개요](index.md)
- [CI/CD 연동](../../guides/ci-cd.md)
