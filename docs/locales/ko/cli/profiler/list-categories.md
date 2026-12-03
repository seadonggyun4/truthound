# 목록-카테고리

스위트 생성에 사용할 수 있는 규칙 범주를 나열합니다.

## 명령 구문

```bash
truthound list-categories
```

## 설명

모든 지원되는 규칙 카테고리를 설명과 함께 표시합니다. 범주는 스위트 생성 중에 특정 유형의 유효성 검사 규칙을 포함하거나 제외하는 데 사용할 수 있습니다.

## 사용 가능한 분류

| 분류 | 설명 |
|----------|-------------|
| `schema` | 열의 존재 여부, 자료형 및 구조 |
| `completeness` | null 값과 데이터 완성도 |
| `uniqueness` | 독특한 제약 조건과 카디널리티 |
| `format` | 데이터 형식 유효성 검사(이메일, 전화 등) |
| `distribution` | 통계 분포 검사 |
| `pattern` | Regex 패턴 매칭 |
| `temporal` | 날짜/시간 유효성 검사 |
| `relationship` | 교차 열 관계 |
| `anomaly` | 이상 감지 규칙 |

## 예제

```bash
$ truthound list-categories
Available rule categories:

  schema         - Column existence, types, and structure
  completeness   - Null values and data completeness
  uniqueness     - Unique constraints and cardinality
  format         - Data format validation (email, phone, etc.)
  distribution   - Statistical distribution checks
  pattern        - Regex pattern matching
  temporal       - Date/time validation
  relationship   - Cross-column relationships
  anomaly        - Anomaly detection rules
```

## 생성 스위트와 함께 사용

```bash
# Include only schema and completeness rules
truthound generate-suite profile.json --include schema,completeness

# Exclude anomaly detection rules
truthound generate-suite profile.json --exclude anomaly

# Generate only format validation rules
truthound generate-suite profile.json --include format
```

## 관련 명령

- [`generate-suite`](generate-suite.md) - 프로필에서 유효성 검사 규칙 생성
- [`quick-suite`](quick-suite.md) - 한 단계의 규칙을 프로파일링하고 생성
- [`list-formats`](list-formats.md) - 사용 가능한 출력 형식 목록
- [`list-presets`](list-presets.md) - 사용 가능한 구성 사전 설정 목록
