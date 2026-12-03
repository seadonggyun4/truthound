# truthound benchmark list

카테고리별로 사용 가능한 벤치마크를 나열합니다.

## 명령 구문

```bash
truthound benchmark list [OPTIONS]
```

## 인수

없어

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--format` | `-f` | `console` | 출력 형식(console, json) |

## 설명

`benchmark list` 명령은 모든 사용 가능한 벤치마크를 표시합니다.

1. 카테고리별 **목록** 벤치마크
2. **표시 내용** 벤치마크 설명
3. **표시** 포함 스위트

## 예제

### 콘솔 출력

```bash
truthound benchmark list
```

출력:
```
Available Benchmarks:
============================================================

[PROFILING]
  profile              - Basic data profiling
  auto-profile         - Advanced profiling with pattern detection
  quick-suite          - Profile and generate rules

[VALIDATION]
  check                - Data quality validation
  scan                 - PII scanning
  mask                 - Data masking

[COMPARISON]
  compare              - Dataset drift comparison
  ml-drift             - ML-based drift detection
```

### JSON 출력

```bash
truthound benchmark list --format json
```

출력:
```json
[
  {
    "name": "profile",
    "category": "profiling",
    "description": "Basic data profiling"
  },
  {
    "name": "check",
    "category": "validation",
    "description": "Data quality validation"
  },
  {
    "name": "compare",
    "category": "comparison",
    "description": "Dataset drift comparison"
  }
]
```

## 벤치마크 카테고리

### 프로파일링

| 벤치마크 | 설명 |
|-----------|-------------|
| `profile` | 기본 데이터 프로파일링 |
| `auto-profile` | 패턴이 있는 고급 프로파일링 |
| `quick-suite` | 프로필 및 규칙 생성 |

### 검사

| 벤치마크 | 설명 |
|-----------|-------------|
| `check` | 데이터 품질 검증 |
| `scan` | PII 스캔 |
| `mask` | 데이터 마스킹 |

### 비교

| 벤치마크 | 설명 |
|-----------|-------------|
| `compare` | 데이터셋 간 드리프트 비교 |
| `ml-drift` | ML 기반 드리프트 감지 |

### 스키마

| 벤치마크 | 설명 |
|-----------|-------------|
| `learn` | 스키마 추론 |
| `schema-validate` | 스키마 유효성 검사 |

### I/O

| 벤치마크 | 설명 |
|-----------|-------------|
| `read-csv` | CSV 읽기 성능 |
| `read-parquet` | Parquet 독서 성과 |
| `write-csv` | CSV 기록 성능 |
| `write-parquet` | Parquet 쓰기 성능 |

## 스위트 구성

| 검증 스위트 | 벤치마크 |
|-------|------------|
| `quick` | 프로필, 확인 |
| `ci` | 프로필, 확인, 스캔, 비교 |
| `full` | 모든 벤치마크 |
| `profiling` | 프로필, 자동 프로필, 퀵 스위트 |
| `validation` | 체크, 스캔, 마스크 |

## 사용 사례

### 1. 벤치마크 찾기

```bash
# See what benchmarks are available
truthound benchmark list
```

### 2. 카테고리별 필터링

```bash
# Find benchmarks in profiling category
truthound benchmark list --format json | jq '.[] | select(.category == "profiling")'
```

### 3. 스크립트 통합

```bash
# Get benchmark names for scripting
truthound benchmark list --format json | jq -r '.[].name'
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |

## 관련 명령

- [`benchmark run`](run.md) - 벤치마크 실행
- [`benchmark compare`](compare.md) - 벤치마크 결과 비교

## 관련 문서

- [벤치마크 개요](index.md)
