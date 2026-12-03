# 목록- 사전

스위트 생성에 사용할 수 있는 구성 사전 설정을 나열합니다.

## 명령 구문

```bash
truthound list-presets
```

## 설명

`generate-suite` 및 `quick-suite` 명령에 대한 설명과 함께 지원되는 모든 사전 설정을 표시합니다. 사전 설정은 다양한 사용 사례에 대해 사전 구성된 설정을 제공합니다.

## 사용 가능한 사전 설정

| 프리셋 | 설명 |
|--------|-------------|
| `default` | 균형 설정(중간 엄격함, 모든 범주) |
| `strict` | 높은 신뢰도를 가진 엄격한 검증 규칙 |
| `loose` | 유연한 데이터를 위한 간편한 검증 |
| `minimal` | 높은 신뢰도 스키마 규칙 |
| `comprehensive` | 상세 출력을 갖춘 모든 발전기 |
| `schema_only` | 스키마 및 완전성 규칙만 |
| `format_only` | 형식 및 패턴 규칙만 |
| `ci_cd` | CI/CD 파이프라인에 최적화(체크포인트 형식) |
| `development` | 개발 친화적 (파이썬 코드 출력) |
| `production` | 운영 준비 (엄격한, 높은 신뢰도) |

## 예제

```bash
$ truthound list-presets
Available configuration presets:

  default          - Balanced settings (medium strictness, all categories)
  strict           - Strict validation rules with high confidence
  loose            - Relaxed validation for flexible data
  minimal          - Only high-confidence schema rules
  comprehensive    - All generators with detailed output
  schema_only      - Schema and completeness rules only
  format_only      - Format and pattern rules only
  ci_cd            - Optimized for CI/CD pipelines (checkpoint format)
  development      - Development-friendly (Python code output)
  production       - Production-ready (strict, high confidence)
```

## 생성 스위트와 함께 사용

```bash
# Use the strict preset
truthound generate-suite profile.json --preset strict

# Use the ci_cd preset for checkpoint output
truthound generate-suite profile.json --preset ci_cd
```

## 관련 명령

- [`generate-suite`](generate-suite.md) - 프로필에서 유효성 검사 규칙 생성
- [`quick-suite`](quick-suite.md) - 한 단계의 규칙을 프로파일링하고 생성
- [`list-formats`](list-formats.md) - 사용 가능한 출력 형식 목록
- [`list-categories`](list-categories.md) - 사용 가능한 규칙 범주 목록
