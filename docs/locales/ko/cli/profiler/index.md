# 프로파일러 명령

고급 데이터 프로파일링 및 검증 규칙 생성 명령.

## 개요

| 명령 | 설명 | 주요 사용 사례 |
|---------|-------------|------------------|
| [`auto-profile`](auto-profile.md) | 고급 데이터 프로파일링 | 심층 데이터 분석 |
| [`generate-suite`](generate-suite.md) | 프로필에서 유효성 검사 규칙 생성 | 규칙 자동화 |
| [`quick-suite`](quick-suite.md) | 한 단계의 프로파일링 및 규칙 생성 | 빠른 설정 |
| [`list-formats`](list-formats.md) | 지원되는 출력 형식 목록 | 레퍼런스 |
| [`list-presets`](list-presets.md) | 사용 가능한 사전 설정 목록 | 레퍼런스 |
| [`list-categories`](list-categories.md) | 목록 규칙 카테고리 | 레퍼런스 |

## 워크플로우

```mermaid
graph LR
    A[Data File] --> B[auto-profile]
    B --> C[profile.json]
    C --> D[generate-suite]
    D --> E[validation_suite.yaml]
    E --> F[truthound check]

    A --> G[quick-suite]
    G --> E
```

### 두 단계 워크플로우

1. **먼저 프로파일을 작성한 다음 규칙을 생성합니다.**

```bash
# Step 1: Generate detailed profile
truthound auto-profile data.csv -o profile.json --format json

# Step 2: Generate validation suite from profile
truthound generate-suite profile.json -o suite.yaml --strictness medium
```

### 원스텝 워크플로우

2. **프로파일과 하나의 명령으로 생성:**

```bash
# Combined: profile + generate
truthound quick-suite data.csv -o suite.yaml --strictness medium
```

## 사용 가능한 사전 설정

사전 설정은 일반적인 사용 사례에 대해 미리 구성된 설정을 제공합니다.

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

## 규칙 카테고리

카테고리는 어떤 유형의 유효성 검사 규칙이 생성되는지 결정합니다.

| 분류 | 설명 |
|----------|-------------|
| `completeness` | null 검사, 누락된 데이터 검증 |
| `uniqueness` | 중복 감지, 기본 키 유효성 검사 |
| `format` | 패턴 매칭, 형식 검증 |
| `range` | 숫자 범위 유효성 검사 |
| `consistency` | 교차 열 일관성 검사 |
| `schema` | 데이터 유형 및 구조 검증 |

## 출력 형식

### 프로필 형식(자동 프로필)

| 형식 | 확장 기능 | 설명 |
|--------|-----------|-------------|
| `console` | - | 사람이 읽을 수 있는 단자 출력 |
| `json` | `.json` | 기계 판독 가능한 JSON |
| `yaml` | `.yaml` | YAML 형식 |

### 스위트 형식 (일반 스위트, 빠른 스위트)

| 형식 | 확장 기능 | 설명 |
|--------|-----------|-------------|
| `yaml` | `.yaml` | YAML 구성 |
| `json` | `.json` | JSON 설정 |
| `python` | `.py` | 파이썬 코드 |
| `toml` | `.toml` | TOML 설정 |
| `checkpoint` | `.yaml` | 체크포인트 호환 YAML |

## 사용 사례

### 1. 데이터 검색

알 수없는 데이터를 프로파일하여 구조를 이해합니다.

```bash
truthound auto-profile unknown_data.csv --patterns --correlations
```

### 2. 자동 규칙 생성

기존 데이터에서 유효성 검사 규칙 생성:

```bash
truthound quick-suite production_data.csv -o rules.yaml --preset production
```

### 3. CI/CD 파이프라인 설정

CI/CD에 대한 체크포인트 호환 규칙 생성:

```bash
truthound quick-suite data.csv -o checkpoint.yaml --preset ci_cd
```

### 4. 개발 환경

Python 검증 코드 생성:

```bash
truthound generate-suite profile.json -o validators.py --format python --code-style class_based
```

## 다음 단계

- [자동 프로필](auto-profile.md) - 고급 데이터 프로파일링
- [generate-suite](generate-suite.md) - 유효성 검사 규칙 생성
- [quick-suite](quick-suite.md) - 빠른 프로필 + 규칙 생성
