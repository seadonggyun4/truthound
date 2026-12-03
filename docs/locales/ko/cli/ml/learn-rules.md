# truthound ml learn-rules

기계 학습 분석을 사용하여 데이터에서 검증 규칙을 학습합니다.

## 명령 구문

```bash
truthound ml learn-rules <file> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `file` | 예 | 데이터 파일 경로(CSV, JSON, Parquet, NDJSON, JSONL) |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--output` | `-o` | `learned_rules.json` | 출력 파일 경로 |
| `--strictness` | `-s` | `medium` | 규칙 엄격성 (느슨한, 중간, 엄격한) |
| `--min-confidence` | | `0.9` | 최소 신뢰 임계값 (0.0-1.0) |
| `--max-rules` | | `100` | 생성할 규칙의 최대 수 |

## 설명

`ml learn-rules` 명령은 데이터에서 유효성 검사 규칙을 자동으로 생성합니다.

1. **분석** 데이터 패턴 및 분포
2. **인페르스** 조건과 관계
3. **생성** 신뢰 점수 검증 규칙
4. **출력** 사용 가능한 형식 규칙

## 배운 규칙 유형

| 규칙 유형 | 설명 | 예제 |
|-----------|-------------|---------|
| `not_null` | 열에 null이 없어야 함 | `email` 0 %의 null을 가지고 있습니다. |
| `unique` | 열이 고유해야 함 | `id`에는 100% 유일한 가치가 있습니다 |
| `range` | 숫자 경계 | `age` 0에서 120 사이 |
| `pattern` | 문자열 형식 | `email` 일치 이메일 패턴 |
| `allowed_values` | 범주형 값 | `status` 값이 [active, inactive]에 속하는 경우 |
| `dtype` | 데이터 형식 | `price` 플로트64 |
| `correlation` | 열 관계 | `total = quantity * price` |

## 예제

### 기본 규칙 학습

```bash
truthound ml learn-rules data.csv
```

출력:
```
Learning Validation Rules
=========================
File: data.csv
Rows: 10,000
Columns: 8

Analyzing patterns...
Generating rules...

Learned Rules: 15

Rules by Category
─────────────────────────────────────────────────────────
Category        Count     Confidence Range
─────────────────────────────────────────────────────────
completeness    3         0.95 - 1.00
uniqueness      2         0.99 - 1.00
range           4         0.92 - 0.98
format          3         0.94 - 0.99
allowed_values  3         0.97 - 1.00
─────────────────────────────────────────────────────────

Top Rules (by confidence):
  1. [1.00] id: unique
  2. [1.00] created_at: not_null
  3. [0.99] email: pattern(email)
  4. [0.98] age: range(0, 120)
  5. [0.97] status: allowed_values([active, inactive, pending])

Output: learned_rules.json
```

### 사용자 지정 출력 경로

```bash
truthound ml learn-rules data.csv -o validation_rules.json
```

### 엄격함 수준

```bash
# Loose: Fewer rules, higher tolerance
truthound ml learn-rules data.csv --strictness loose

# Medium (default): Balanced rules
truthound ml learn-rules data.csv --strictness medium

# Strict: More rules, tighter constraints
truthound ml learn-rules data.csv --strictness strict
```

### 신뢰의 한계점

```bash
# Only high-confidence rules (>= 95%)
truthound ml learn-rules data.csv --min-confidence 0.95

# Include lower-confidence rules
truthound ml learn-rules data.csv --min-confidence 0.8
```

### 규칙의 수

```bash
# Generate at most 50 rules
truthound ml learn-rules data.csv --max-rules 50

# Generate comprehensive ruleset
truthound ml learn-rules data.csv --max-rules 200
```

## 출력 형식

### JSON 출력 (기본값)

```json
{
  "source_file": "data.csv",
  "generated_at": "2024-01-15T10:30:00Z",
  "strictness": "medium",
  "min_confidence": 0.9,
  "summary": {
    "total_rules": 15,
    "avg_confidence": 0.96
  },
  "rules": [
    {
      "id": "rule_001",
      "type": "not_null",
      "column": "id",
      "confidence": 1.0,
      "severity": "critical",
      "evidence": {
        "null_count": 0,
        "null_ratio": 0.0
      }
    },
    {
      "id": "rule_002",
      "type": "unique",
      "column": "id",
      "confidence": 1.0,
      "severity": "critical",
      "evidence": {
        "unique_count": 10000,
        "unique_ratio": 1.0
      }
    },
    {
      "id": "rule_003",
      "type": "range",
      "column": "age",
      "confidence": 0.98,
      "severity": "high",
      "parameters": {
        "min_value": 0,
        "max_value": 120
      },
      "evidence": {
        "actual_min": 18,
        "actual_max": 85,
        "buffer_applied": true
      }
    },
    {
      "id": "rule_004",
      "type": "pattern",
      "column": "email",
      "confidence": 0.99,
      "severity": "high",
      "parameters": {
        "pattern": "email"
      },
      "evidence": {
        "match_ratio": 0.99,
        "sample_matches": ["john@example.com", "jane@test.org"]
      }
    },
    {
      "id": "rule_005",
      "type": "allowed_values",
      "column": "status",
      "confidence": 0.97,
      "severity": "medium",
      "parameters": {
        "values": ["active", "inactive", "pending"]
      },
      "evidence": {
        "observed_values": ["active", "inactive", "pending"],
        "value_counts": {
          "active": 6000,
          "inactive": 3500,
          "pending": 500
        }
      }
    }
  ]
}
```

## 엄격함 수준

| 수준 | 설명 | 규칙 생성 |
|-------|-------------|-----------------|
| `loose` | 허용 규칙 | 더 넓은 범위, 더 적은 제약 조건 |
| `medium` | 균형 잡힌 규칙 | 합리적인 버퍼 적용 |
| `strict` | 단단한 규칙 | 관찰된 데이터 가까이 |

### 범위 규칙(Range Rule)

`age` 값 18-85 데이터:

| 엄격함 | 생성 된 범위 | 버퍼 |
|------------|-----------------|--------|
| loose | 0-150 | ±100% |
| medium | 0-120 | ±40% |
| strict | 15-90 | ±10% |

## 사용 사례

### 1. 부트 스트랩 검증

```bash
# Generate rules from reference data
truthound ml learn-rules reference_data.csv -o rules.json --strictness medium

# Use rules for validation
truthound check new_data.csv --rules rules.json
```

### 2. 스키마 발견

```bash
# Discover schema from unknown data
truthound ml learn-rules unknown_data.csv -o schema_rules.json --strictness loose
```

### 3. 연속 규칙 정제

```bash
# Learn rules from production data periodically
truthound ml learn-rules weekly_data.csv -o rules_$(date +%Y%m%d).json --min-confidence 0.95
```

### 4. CI/CD 통합

```yaml
# GitHub Actions
- name: Learn and Validate
  run: |
    # Learn rules from baseline
    truthound ml learn-rules baseline.csv -o rules.json --strictness medium

    # Validate new data against learned rules
    truthound check new_data.csv --rules rules.json --strict
```

### 5. 문서 생성

```bash
# Generate rules with high confidence for documentation
truthound ml learn-rules production_data.csv -o data_contract.json --strictness strict --min-confidence 0.98
```

## 비교: `ml learn-rules` 대 `generate-suite`

| 기능 | `ml learn-rules` | `generate-suite` |
|---------|------------------|------------------|
| 입력 | 데이터 파일 | 프로필 파일 |
| 접근 | ML 기반 학습 | 프로필 기반 생성 |
| 속도 | 느린 (데이터 분석) | 더 빠른 (사용 프로필) |
| 출력 | JSON | YAML, JSON, 파이썬, TOML, YAML, JSON, 파이썬 |
| 사용자 정의 | 엄격함, 신뢰 | 많은 사전 설정, 범주 |

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류 (잘못된 인수, 파일을 찾을 수 없음, 또는 다른 오류) |

## 관련 명령

- [`generate-suite`](../profiler/generate-suite.md) - 프로필에서 규칙 생성
- [`quick-suite`](../profiler/quick-suite.md) - 프로필 + 한 단계에서 생성
- [`check`](../core/check.md) - 규칙 검증

## 관련 문서

- [프로파일러 가이드](../../guides/profiler.md)
- [사용자 정의 검증기](../../tutorials/custom-validator.md)
- [고급 기능](../../concepts/advanced.md)
