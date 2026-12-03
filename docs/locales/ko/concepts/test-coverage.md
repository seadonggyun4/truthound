# 테스트 범위

이 문서에서는 Truthound의 테스트 스위트, 커버리지 지표 및 품질 보증 관행에 대한 포괄적인 개요를 제공합니다.

---

## 목차

1. [개요](#1-overview)
2. [테스트 요약](#2-test-summary)
3. [시험 종류](#3-test-categories)
4. [검증자 범위](#4-validator-coverage)
5. [PII 감지 범위](#5-pii-detection-coverage)
6. [성능 벤치마크](#6-performance-benchmarks)
7. [실행 중인 테스트](#7-running-tests)

---

## 1. 개요 <span id="1-overview"></span>

Truthound은 모든 검증 기능의 신뢰성과 정확성을 보장하기 위해 포괄적인 테스트 커버리지를 유지합니다.

### 시험 통계

| 지표 | 값 |
|--------|-------|
| **총 시험** | 8,260+ |
| **테스트 파일** | 340+ |
| **비율 전달** | 100% |
| **적용 대상** | 90%+ |

---

## 2. 시험 개요 <span id="2-test-summary"></span>

| 테스트 스위트 | 설명 | 상태 |
|------------|-------------|--------|
| 단위 테스트 | 핵심 기능 | 패스 |
| 스트레스 테스트 | 엣지 케이스, 데이터 타입 | 패스 |
| 극단적 인 스트레스 테스트 | 10M+ 행, 동시성 | 패스 |
| 검증기 테스트 | 21 카테고리 / 263 검증인에 걸쳐 레지스트리 적용 범위 실행 | 패스 |
| 저장소 테스트 | 파일시스템, S3, GCS, Azure, DB 등 | 패스 |
| 리포터 테스트 | 콘솔, JSON, HTML, 마크다운, JUnit | 패스 |
| 데이터 소스 테스트 | Polars, 팬더, Spark, SQL | 패스 |
| 체크포인트 테스트 | CI/CD, 알림, 에스컬레이션 | 패스 |
| 프로파일러 테스트 | 자동 프로파일링, 스키마 진화 | 패스 |
| Data Docs 테스트 | HTML 생성, 테마, PDF | 패스 |
| 플러그인 테스트 | 보안, 수명 주기, 핫 리로드 | 패스 |
| ML 모듈 테스트 | 이상 탐지, 드리프트, 규칙 학습 | 패스 |
| 계보 테스트 | 그래프, 추적기, 영향 분석 | 패스 |
| 실시간 테스트 | 스트리밍, 증분 검증 | 패스 |
| 통합 테스트 | 엔드 투 엔드 워크플로우 | 패스 |
| **전체** | **8,260+의 시험 기능** | **모든 패스** |

> **참고**: 테스트 카운트가 동적입니다. 현재 카운트에 대해 `grep -r "def test_" tests/ | wc -l`을 실행합니다.

---

## 3. 시험 종류 <span id="3-test-categories"></span>

### 3.1 단위 테스트

개별 기능과 클래스를 다루는 핵심 기능 테스트.

```
tests/
├── test_inputs.py           # Input adapter tests
├── test_schema.py           # Schema inference tests
├── test_fingerprint.py      # Data fingerprint tests
├── test_types.py            # Type system tests
└── test_utils.py            # Utility function tests
```

### 3.2 스트레스 테스트 (`test_stress.py`)

엣지 케이스 및 견고성 테스트:

- Edge 케이스 (데이터가 비어 있고, 행/열이 하나 있음)
- 모든 Polars 데이터 유형 (Int8-Int64, Float32/64, 문자열, 부울, 날짜, Datetime, 기간, 범주형, 목록, 구조)
- 실제 패턴(높은 카디널성, 희소 데이터, 시계열)
- 악성 입력 (SQL 인젝션 패턴, XSS, null 바이트, 유니코드)
- 메모리 압력 시나리오

### 3.3 극단적 인 스트레스 테스트 (`test_extreme_stress.py`)

대규모와 동시 가동 테스트:

- 10M 행 데이터 세트
- 금융 틱 데이터 시뮬레이션 (주식 / 암호)
- 혼합형 열
- 높은 중복률
- 넓은 데이터 세트 (100+ 열)
- 동시 작업

### 3.4 인프라 테스트

스토리지 백엔드, 리포터 및 데이터 원본에 대한 테스트:

```
tests/
├── stores/
│   ├── test_filesystem_store.py
│   ├── test_memory_store.py
│   ├── test_s3_store.py
│   ├── test_gcs_store.py
│   └── test_database_store.py
├── reporters/
│   ├── test_json_reporter.py
│   ├── test_console_reporter.py
│   ├── test_html_reporter.py
│   └── test_markdown_reporter.py
├── datasources/
│   ├── test_polars_source.py
│   ├── test_pandas_source.py
│   ├── test_file_source.py
│   └── test_sql_sources.py
└── mocks/
    ├── cloud_mocks.py
    ├── database_mocks.py
    └── reporter_mocks.py
```

### 3.5 통합 테스트

전체 검증 워크플로우를 포괄하는 엔드 투 엔드 테스트:

```
tests/
├── test_check_api.py          # th.check() integration
├── test_compare_api.py        # truthound.drift.compare() integration
├── test_scan_api.py           # th.scan() integration
├── test_profile_api.py        # th.profile() integration
├── test_cli.py                # CLI integration
└── e2e/
    ├── test_full_pipeline.py
    ├── test_cicd_workflow.py
    └── test_checkpoint.py
```

---

## 4. 검증자 적용 <span id="4-validator-coverage"></span>

### 4.1 분류에 의한 적용

| 분류 | 검증기 | 적용 범위 |
|----------|------------|----------|
| 스키마 | 15 | 100% |
| 완전성 | 12 | 100% |
| 고유성 | 17 | 100% |
| 분포 | 15 | 100% |
| 문자열 | 19 | 100% |
| 날짜 | 10 | 100% |
| 집합 | 8 | 100% |
| 크로스테이블 | 5 | 100% |
| 다 란 | 21 | 100% |
| 쿼리 | 20 | 100% |
| 표 | 18 | 100% |
| 지리 공간 | 13 | 100% |
| 드리프트 | 14 | 100% |
| 이례적인 | 18 | 100% |
| 개인정보 | 16 | 100% |
| 사업규칙 | 8 | 100% |
| 지역화 | 9 | 100% |
| ML 특징 | 5 | 100% |
| 프로파일링 | 7 | 100% |
| 참조 | 14 | 100% |
| 시계열 | 14 | 100% |
| 스트리밍 | 12 | 100% |
| 메모리 | 8 | 100% |
| 최적화 | 15 | 100% |
| SDK | 80 | 100% |
| 보안 | 3 | 100% |
| i18n | 3 | 100% |
| 시간 초과 | - | 100% |

> **참고**: 검증기 개수는 기본 클래스와 믹스인을 포함합니다. 현재 개수에 대해 `grep -r "class.*Validator" src/truthound/validators/ | wc -l`을 실행합니다.

### 4.2 시험 구조

각 검증자 카테고리는 일관된 테스트 구조를 따릅니다.

```python
import pytest
import polars as pl
from truthound.validators.completeness import NullCheckValidator

class TestNullCheckValidator:
    """Tests for NullCheckValidator."""

    def test_pass_no_nulls(self):
        """Test passes when no nulls present."""
        df = pl.DataFrame({"a": [1, 2, 3]})
        validator = NullCheckValidator(column="a")
        issues = validator.validate(df.lazy())
        assert len(issues) == 0

    def test_fail_with_nulls(self):
        """Test fails when nulls present."""
        df = pl.DataFrame({"a": [1, None, 3]})
        validator = NullCheckValidator(column="a")
        issues = validator.validate(df.lazy())
        assert len(issues) == 1
        assert issues[0].column == "a"

    def test_threshold_respected(self):
        """Test threshold is respected."""
        df = pl.DataFrame({"a": [1, None, 3, 4, 5]})
        validator = NullCheckValidator(column="a", max_null_ratio=0.25)
        issues = validator.validate(df.lazy())
        assert len(issues) == 0  # 20% nulls < 25% threshold
```

---

## 5. PII 탐지 적용 <span id="5-pii-detection-coverage"></span>

### 5.1 패턴 감지 정확도

| PII 유형 | 패턴 | 신뢰감 |
|----------|---------|------------|
| 이메일 | RFC 5322 준수 | 95% |
| 미국 SSN | `XXX-XX-XXXX` | 98% |
| 전화 (국제) | ITU-T E.164는으로 | 90% |
| 신용카드 | Luhn 알고리즘 검증됨 | 85% |
| 대한민국 주민등록번호 | `XXXXXX-XXXXXXX` | 98% |
| 한국 전화 | `0XX-XXXX-XXXX` | 90% |
| 한국 은행 계좌 | 은행별 형식 | 80% |
| 한국 여권 | `MXXXXXXXX` | 85% |
| 일본 개인번호(마이넘버) | `XXXX-XXXX-XXXX` | 95% |
| 중국 신분증 | 18자리 형식 | 95% |

### 5.2 규정 적용 범위

| 규제 | 패턴 | 테스트 |
|------------|----------|-------|
| GDPR 준수 | 8 | 15 |
| CCPA (캘리포니아) | 6 | 12 |
| LGPD (브라질) | 5 | 10 |
| PIPEDA (캐나다) | 4 | 8 |
| APPI (일본) | 3 | 6 |

---

## 6. 성과 벤치 마크 <span id="6-performance-benchmarks"></span>

### 6.1 목표

| 작동 | 데이터 세트 크기 | 목표 시간 | 처리량 |
|-----------|--------------|-------------|------------|
| `th.check()` | 10M 줄 | < 5s | 2.83M 줄/SEC |
| `th.profile()` | 10M 줄 | < 0.2s | 66.7M 줄/SEC |
| `th.learn()` | 10M 줄 | < 0.3s | 37.0M 줄/SEC |
| `truthound.drift.compare()` (샘플) | 5M 줄 | < 1s | N/A |

### 6.2 벤치마크 테스트

```python
class TestPerformance:
    """Performance benchmark tests."""

    @pytest.mark.benchmark
    def test_check_10m_rows(self, large_df):
        """Benchmark th.check() on 10M rows."""
        start = time.time()
        report = th.check(large_df)
        elapsed = time.time() - start

        assert elapsed < 5.0
        assert report.throughput > 2_000_000

    @pytest.mark.benchmark
    def test_drift_5m_rows_sampled(self, baseline_5m, current_5m):
        """Benchmark drift detection with sampling."""
        start = time.time()
        drift = compare(baseline_5m, current_5m, sample_size=10000)
        elapsed = time.time() - start

        assert elapsed < 1.0  # 92x speedup with sampling
```

---

## 7. 테스트 실행 <span id="7-running-tests"></span>

### 7.1 전체 테스트 스위트

```bash
# Run all tests
hatch run test

# Or with pytest directly
pytest tests/

# With coverage
pytest tests/ --cov=truthound --cov-report=html
```

### 7.2 특정 테스트 범주

```bash
# Run validator tests
pytest tests/validators/

# Run specific validator category
pytest tests/validators/test_drift_validators.py

# Run stress tests
pytest tests/test_stress.py
pytest tests/test_extreme_stress.py

# Run integration tests
pytest tests/e2e/

# Run performance benchmarks
pytest tests/benchmark/ -m benchmark
```

### 7.3 테스트 마커

```bash
# Run only fast tests
pytest -m "not slow"

# Run only benchmark tests
pytest -m benchmark

# Skip optional dependency tests
pytest -m "not optional"
```

### 7.4 보고서

```bash
# Generate HTML coverage report
pytest --cov=truthound --cov-report=html

# View report
open htmlcov/index.html

# Generate XML for CI
pytest --cov=truthound --cov-report=xml
```

### 7.5 CI 구성

```yaml
# .github/workflows/tests.yml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ['3.11', '3.12']

    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}

      - name: Install dependencies
        run: |
          pip install hatch
          hatch env create

      - name: Run tests
        run: hatch run test

      - name: Upload coverage
        uses: codecov/codecov-action@v4
```

---

## 관련 문서

- [아키텍처 개요](architecture.md) — 시스템 설계
- [Python API 레퍼런스](../python-api/index.md) — 완벽한 API 문서
- [예제](../tutorials/examples.md) — 사용 예
