# truthound generate-suite

프로필 파일에서 유효성 검사 스위트을 생성합니다. 이 명령은 데이터 특성을 기반으로 유효성 검사 규칙을 만듭니다.

## 명령 구문

```bash
truthound generate-suite <profile_file> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `profile_file` | 예 | 프로필 파일의 경로 (자동 프로필에서 JSON 또는 YAML) |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--output` | `-o` | None | 출력 파일 경로 |
| `--format` | `-f` | `yaml` | 출력 형식 (yaml, json, 파이썬, toml, 체크포인트) |
| `--strictness` | `-s` | `medium` | 규칙 엄격성 (느슨한, 중간, 엄격한) |
| `--include` | `-i` | 전체 | 포함 할 규칙 범주. 카테고리: 스키마, 완전성, 독창성, 체재, 분포, 패턴, 시간적, 관계, 이상 |
| `--exclude` | `-e` | None | 제외 할 규칙 범주. 카테고리: 스키마, 완전성, 독창성, 형식, 분포, 패턴, 시간적, 관계, 이상 |
| `--min-confidence` | | None | 최소 신뢰 수준(낮음, 중간, 높음) |
| `--name` | `-n` | 자동 | 스위트 이름 |
| `--preset` | `-p` | None | 사전 설정 사용 |
| `--config` | `-c` | None | 추가 설정 파일 |
| `--group-by-category` | | `false` | 분류별 그룹 규칙 |
| `--code-style` | | `functional` | 파이썬 코드 스타일 (기능적, class_based, 선언적) |

## 설명

`generate-suite` 명령은 데이터 프로파일에서 유효성 검사 규칙을 만듭니다.

1. **스키마 규칙**: 데이터 형식 유효성 검사, nullable 검사
2. **완전성 규칙**: null 비율 임계값
3. **유일성 규칙**: 중복 감지
4. **범위 규칙**: 최소/최대 값 범위
5. **형식 규칙**: 감지된 형식에 대한 패턴 매칭
6. **일관성 규칙**: 교차 열 검증

## 예제

### 기본 세대

```bash
truthound generate-suite profile.json -o suite.yaml
```

출력 파일(`suite.yaml`):
```yaml
name: data_validation_suite
version: "1.0"
generated_at: "2024-01-15T10:30:00Z"

validators:
  - type: not_null
    columns: [id, created_at]
    severity: high

  - type: unique
    columns: [id]
    severity: critical

  - type: range
    column: age
    min_value: 18
    max_value: 85
    severity: medium

  - type: pattern
    column: email
    pattern: email
    severity: high

  - type: allowed_values
    column: status
    values: [active, inactive, pending]
    severity: medium
```

### 엄격함 수준

```bash
# Loose: Relaxed thresholds, fewer rules
truthound generate-suite profile.json -o suite.yaml --strictness loose

# Medium (default): Balanced rules
truthound generate-suite profile.json -o suite.yaml --strictness medium

# Strict: Tight thresholds, comprehensive rules
truthound generate-suite profile.json -o suite.yaml --strictness strict
```

### 사전 설정 사용

```bash
# Production-ready rules
truthound generate-suite profile.json -o suite.yaml --preset production

# CI/CD optimized
truthound generate-suite profile.json -o checkpoint.yaml --preset ci_cd

# Development friendly
truthound generate-suite profile.json -o validators.py --preset development
```

### 카테고리 포함/제외

```bash
# Only schema and completeness rules
truthound generate-suite profile.json -o suite.yaml --include schema,completeness

# Exclude format rules
truthound generate-suite profile.json -o suite.yaml --exclude format
```

### 신뢰 필터링

```bash
# Only high-confidence rules
truthound generate-suite profile.json -o suite.yaml --min-confidence high

# Include medium and high confidence
truthound generate-suite profile.json -o suite.yaml --min-confidence medium
```

### 출력 형식

#### YAML 출력 (기본값)

```bash
truthound generate-suite profile.json -o suite.yaml --format yaml
```

#### JSON 출력

```bash
truthound generate-suite profile.json -o suite.json --format json
```

#### 파이썬 출력

```bash
truthound generate-suite profile.json -o validators.py --format python
```

출력 파일(`validators.py`):
```python
import truthound as th
from truthound.validators import NotNullValidator, UniqueValidator, RangeValidator

# Generated validation suite
validators = [
    NotNullValidator(columns=["id", "created_at"]),
    UniqueValidator(columns=["id"]),
    RangeValidator(column="age", min_value=18, max_value=85),
]

def validate(data):
    return th.check(data, validators=validators)
```

#### TOML 출력

```bash
truthound generate-suite profile.json -o suite.toml --format toml
```

#### 체크포인트 출력

```bash
truthound generate-suite profile.json -o checkpoint.yaml --format checkpoint
```

출력 파일(`checkpoint.yaml`):
```yaml
name: data_checkpoint
version: "1.0"
schedule: daily

data_assets:
  - name: data
    path: data/*.csv

expectations:
  - asset: data
    validators:
      - type: not_null
        columns: [id]
      - type: unique
        columns: [id]
```

### 파이썬 코드 스타일

```bash
# Functional style (default)
truthound generate-suite profile.json -o validators.py --format python --code-style functional

# Class-based style
truthound generate-suite profile.json -o validators.py --format python --code-style class_based

# Declarative style
truthound generate-suite profile.json -o validators.py --format python --code-style declarative
```

### 분류별 그룹

```bash
truthound generate-suite profile.json -o suite.yaml --group-by-category
```

출력:
```yaml
name: data_validation_suite

completeness:
  - type: not_null
    columns: [id, created_at]

uniqueness:
  - type: unique
    columns: [id]

range:
  - type: range
    column: age
    min_value: 18
    max_value: 85
```

### 사용자 정의 스위트 이름

```bash
truthound generate-suite profile.json -o suite.yaml --name "Customer Data Validation"
```

## 사용 가능한 사전 설정

| 프리셋 | 엄격함 | 신뢰감 | 형식 | 설명 |
|--------|------------|------------|--------|-------------|
| `default` | medium | medium | yaml | 균형 잡힌 설정 |
| `strict` | strict | high | yaml | 엄격한 검증 |
| `loose` | loose | low | yaml | 편안한 검증 |
| `minimal` | medium | high | yaml | 필수 규칙만 |
| `comprehensive` | strict | low | yaml | 가능한 규칙 |
| `schema_only` | medium | high | yaml | 스키마 규칙 |
| `format_only` | medium | medium | yaml | 형식 규칙만 |
| `ci_cd` | medium | medium | checkpoint | CI/CD 최적화 |
| `development` | loose | medium | python | Dev-friendly 코드 사용하기 |
| `production` | strict | high | yaml | 운영 준비 |

## 규칙 카테고리

| 분류 | 생성된 규칙 | 설명 |
|----------|-----------------|-------------|
| `schema` | 디타입, nullable | 데이터 형식 유효성 검사 |
| `completeness` | not_null, completeness_ratio | null 값 검사 |
| `uniqueness` | 독특한, no_duplicates | 중복 감지 |
| `format` | 패턴, 이메일, 전화 | 형식 유효성 검사 |
| `distribution` | 범위, 최소, 최대, 사이 | 숫자 경계 |
| `pattern` | 정규식 패턴 | 패턴 감지 |
| `temporal` | 날짜 범위, 신선도 | 시간 기반 검사 |
| `relationship` | cross_column, 참조 | 다 열 검사 |
| `anomaly` | 이상치 감지 | 통계적 이상 |

## 사용 사례

### 1. 데이터 파이프라인 검증

```bash
# Generate rules for data pipeline
truthound auto-profile source_data.csv -o profile.json --format json
truthound generate-suite profile.json -o pipeline_rules.yaml --preset ci_cd
```

### 2. 모델 교육 데이터

```bash
# Strict validation for ML training data
truthound generate-suite training_profile.json -o ml_rules.yaml --preset strict
```

### 3. 개발 테스트

```bash
# Generate Python validators for tests
truthound generate-suite profile.json -o test_validators.py --preset development --code-style class_based
```

### 4. 운영 감시

```bash
# Production-ready validation suite
truthound generate-suite profile.json -o production_suite.yaml --preset production
```

## 관련 명령

- [`auto-profile`](auto-profile.md) - 스위트 생성을위한 프로필 생성
- [`quick-suite`](quick-suite.md) - 프로필 + 한 단계에서 생성
- [`check`](../core/check.md) - 생성된 스위트으로 유효성 검사 실행

## 관련 문서

- [프로파일러 가이드](../../guides/profiler.md)
- [CI/CD 연동](../../guides/ci-cd.md)
- [사용자 정의 검증기](../../tutorials/custom-validator.md)
