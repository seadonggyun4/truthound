# truthound checkpoint validate

체크포인트 설정 파일을 검사합니다. 이 명령은 실행하기 전에 설정을 확인합니다.

## 명령 구문

```bash
truthound checkpoint validate <config_file> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `config_file` | 예 | 설정 파일 경로 (YAML/JSON) |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--strict` | `-s` | `false` | 엄격한 검증 (파일 존재 확인) |

## 설명

`checkpoint validate` 명령은 구성 파일을 확인합니다.

1. **문법 검사**: YAML/JSON 문법 검증
2. **스키마 검사**: 필수 필드 및 유형 확인
3. **참조 검사**: 상호 참조 검증 (with `--strict`)
4. **파일 존재**: 데이터 파일이 존재하는지 확인 (with `--strict`)

## 예제

### 기본 검증

```bash
truthound checkpoint validate truthound.yaml
```

산출 (유효한):
```
Validating truthound.yaml...

[OK]   Checkpoint 'daily_data_validation'
[OK]   Checkpoint 'hourly_metrics_check'

Validation passed: 2 checkpoint(s) are valid.
(Use --strict to also validate file existence)
```

출력(잘못됨):
```
Validating truthound.yaml...

[FAIL] Checkpoint 'daily_data_validation':
       - Invalid min_severity 'super_high'. Must be one of: critical, high, low, medium

Validation failed: 1 error(s) found in 1 checkpoint(s).
```

### 엄격한 검증

참조된 모든 파일이 존재하는지 확인:

```bash
truthound checkpoint validate truthound.yaml --strict
```

출력 (파일 없음):
```
Validating truthound.yaml...

[FAIL] Checkpoint 'daily_data_validation':
       - Data source file not found: data/production.csv
[FAIL] Checkpoint 'hourly_metrics_check':
       - Data source file not found: data/metrics.parquet

Validation failed: 2 error(s) found in 2 checkpoint(s).
```

### JSON 설정

JSON 설정 검증:

```bash
truthound checkpoint validate truthound.json
```

## 검증 규칙

### 필수 필드

| 필드 | 필수 | 설명 |
|-------|----------|-------------|
| `checkpoints` | 예 | 적어도 하나의 체크포인트 (list) |
| `name` | 예 | 고유 체크포인트 식별자 |
| `data_source` | 예 | 데이터 파일의 경로 |
| `validators` | 아니요 | 검증기 목록 (선택 사항) |

### 체크포인트 스키마

```yaml
checkpoints:
- name: my_checkpoint       # Required: unique identifier
  data_source: data.csv     # Required: data file path
  validators:               # List of validator names
  - 'null'
  - duplicate
  validator_config:         # Optional: validator configurations
    range:
      columns:
        age:
          min_value: 0
          max_value: 150
  min_severity: medium      # Optional: minimum severity level
```

### 유효한 검증기 유형

| 분류 | 종류 |
|----------|-------|
| 완전성 | `null`, `not_null`, `completeness_ratio` |
| 고유성 | `duplicate`, `unique`, `no_duplicates` |
| 범위 | `range`, `min`, `max`, `between` |
| 형식 | `regex`, `pattern`, `email`, `phone`, `url` |
| 일관성 | `allowed_values`, `foreign_key` |
| 스키마 | `dtype`, `schema` |

### 심각도

| 수준 | 설명 |
|-------|-------------|
| `low` | 정보 제공 |
| `medium` | 경고 |
| `high` | 오류 |
| `critical` | 심각한 실패 |

## 오류 메시지

### 일반적인 오류

| 오류 | 원인 | 해결책 |
|-------|-------|----------|
| `Unknown validator type` | 검증기 이름에 오타가 있음 | 맞춤법 검사 |
| `Missing required field` | 필수 입력란이 제공되지 않음 | 필드 추가 |
| `Invalid severity` | 알 수 없는 심각도 수준 | 낮은/중간/높은/임계 사용 |
| `File not found` | 데이터 파일이 없습니다 | 검사 경로 (와 --strict) |
| `Invalid YAML syntax` | YAML 구문 분석 오류 | 들여쓰기/구문 수정 |

### 경고

| 경고 | 설명 |
|---------|-------------|
| `Environment variable` | 변수는 런타임에 해결됩니다. |
| `Deprecated field` | 필드는 더 이상 사용되지 않습니다. |
| `Empty validators` | 검사점에 검증기가 없음 |

## 사용 사례

### 1. 미리 커밋 후크

커밋하기 전에 설정 확인:

```bash
# .pre-commit-config.yaml
repos:
  - repo: local
    hooks:
      - id: validate-truthound-config
        name: Validate Truthound Config
        entry: truthound checkpoint validate truthound.yaml --strict
        language: system
        files: truthound\.ya?ml$
```

### 2. CI/CD 파이프라인

```yaml
# GitHub Actions
- name: Validate Configuration
  run: truthound checkpoint validate truthound.yaml --strict

- name: Run Checkpoint
  run: truthound checkpoint run daily_data_validation --strict
```

### 3. 개발 작업 흐름

```bash
# Edit configuration
vim truthound.yaml

# Validate before running
truthound checkpoint validate truthound.yaml --strict && \
  truthound checkpoint run daily_data_validation
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 설정이 올바르다 |
| 1 | 오류 (검증 오류를 발견, 파일을 찾을 수 없습니다, 읽을 수 없거나, 다른 오류) |

## 관련 명령

- [`checkpoint run`](run.md) - 체크포인트 실행
- [`checkpoint list`](list.md) - 목록 체크포인트
- [`checkpoint init`](init.md) - 구성 초기화

## 관련 문서

- [설정 레퍼런스](../../guides/configuration.md)
- [CI/CD 통합 가이드](../../guides/ci-cd.md)
