# truthound mask

파일에 민감한 데이터를 마스크합니다. 이 명령은 다양한 마스킹 전략을 사용하여 PII 및 민감한 열을 익명화합니다.

## 명령 구문

```bash
truthound mask [FILE] -o <output> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `file` | 아니요 | 데이터 파일 경로(CSV, JSON, Parquet, NDJSON, JSONL) |

## 데이터 소스 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--connection` | `--conn` | None | 데이터베이스 연결 문자열 |
| `--table` | | None | 데이터베이스 테이블 이름 |
| `--query` | | None | SQL 쿼리(`--table` 대신 사용) |
| `--source-config` | `--sc` | None | 데이터 소스 설정 파일 경로 (JSON/YAML) |
| `--source-name` | | None | 데이터 소스에 사용할 레이블 |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--output` | `-o` | **필수** | 출력 파일 경로 |
| `--columns` | `-c` | 자동 감지 | 콤마로 구분된 열은 마스크로 |
| `--strategy` | `-s` | `redact` | 마스킹 전략 (편집, 해시, 가짜) |
| `--strict` | | `false` | 지정된 열이 존재하지 않으면 실패 |

## 설명

`mask` 명령은 데이터 익명화 기능을 제공합니다.

1. **자동 감지 모드**: PII 열을 자동으로 감지하고 마스크합니다.
2. **명시적 모드**: 지정한 마스크 특정 열
3. **여러 전략**: 데이터 변환 방법 선택

### 마스킹 전략

| 전략 | 설명 | 가역 | 예제 |
|----------|-------------|------------|---------|
| `redact` | 별표로 바꾸기 | 아니요 | `john@example.com` → `****` |
| `hash` | SHA-256 해시 (절단) | 아니요 | `john@example.com` → `a8b9c0d1e2f3...` |
| `fake` | 현실적인 가짜 데이터 | 아니요 | `john@example.com` → `alice@fake.net` |

## 예제

### 기본 마스킹(자동 감지)

PII 열을 자동으로 감지하고 마스크합니다.

```bash
truthound mask data.csv -o masked.csv
```

출력:
```
Masked data written to masked.csv
```

참고: 열을 지정하지 않으면 명령에서 PII 열을 자동으로 감지합니다. 지정된 열이 없는 경우 경고가 표시됩니다(`--strict`이 사용되지 않는 경우).

### 마스크 특정 열

마스크할 열을 명시적으로 지정합니다:

```bash
truthound mask data.csv -o masked.csv -c email,phone,ssn
```

### 해시 전략

일관된 익명화를 위해 해싱을 사용:

```bash
truthound mask data.csv -o masked.csv --strategy hash
```

해시의 장점:
- 동일한 입력 → 동일한 출력 (결정적)
- 해시 값에 테이블 결합 가능
- 원래 값으로 되돌릴 수 없음

### 가짜 데이터 전략

가짜 데이터로 대체하십시오 :

```bash
truthound mask data.csv -o masked.csv --strategy fake
```

장점 :
- 데이터는 테스트를 위해 현실적입니다.
- 데이터 유형 및 형식 유지
- 데모 환경에 유용

### 엄격한 모드

지정된 열이 존재하지 않는 경우 실패:

```bash
# This will fail if 'nonexistent' column doesn't exist
truthound mask data.csv -o masked.csv -c email,nonexistent --strict
```

`--strict`이 없으면 누락된 열은 경고를 생성하지만 계속됩니다.

```bash
# This will warn but continue with existing columns
truthound mask data.csv -o masked.csv -c email,nonexistent
# Warning: Column 'nonexistent' not found. Skipping.
```

## 전략 비교

### 편집

```
Original:     john.doe@example.com
Redacted:     ****

Original:     +1-555-123-4567
Redacted:     ****

Original:     123-45-6789
Redacted:     ****
```

최상의 대상: 최대 개인 정보 보호, 규정 준수 보고서

### 해시

```
Original:     john.doe@example.com
Hashed:       a8b9c0d1e2f34567

Original:     +1-555-123-4567
Hashed:       b2c3d4e5f6a78901

Original:     123-45-6789
Hashed:       c3d4e5f6a7890123
```

가장 적합한 용도: 데이터 분석, 데이터 집합 연결, 참조 무결성

### 가짜

```
Original:     john.doe@example.com
Fake:         alice.smith@fake.net

Original:     +1-555-123-4567
Fake:         +1-555-987-6543

Original:     123-45-6789
Fake:         987-65-4321
```

용도: 테스트, 데모, 개발 환경

## 출력 형식

출력 형식은 파일 확장자에 의해 결정됩니다.

```bash
# CSV output
truthound mask data.csv -o masked.csv

# Parquet output
truthound mask data.csv -o masked.parquet

# JSON output
truthound mask data.csv -o masked.json
```

## 사용 사례

### 1. 데이터 공유

외부 공유를 위한 데이터 준비:

```bash
# Scan to identify PII
truthound scan production.csv

# Mask detected PII
truthound mask production.csv -o shareable.csv --strategy hash
```

### 2. 테스트 데이터 생성

운영에서 테스트 데이터 생성:

```bash
truthound mask production.parquet -o test_data.parquet --strategy fake
```

### 3. 준법관

GDPR/CCPA 준수 워크플로우:

```bash
# Export data with PII masked
truthound mask customer_export.csv -o compliant_export.csv -c email,phone,address
```

### 4. CI/CD 통합

배포 전 마스크 데이터:

```yaml
- name: Anonymize Test Data
  run: |
    truthound mask fixtures/users.csv -o fixtures/users_safe.csv --strategy hash
    truthound mask fixtures/orders.csv -o fixtures/orders_safe.csv --strategy hash
```

## 워크플로 예제

```mermaid
graph TD
    A[Production Data] --> B[truthound scan]
    B --> C{PII Found?}
    C -->|Yes| D[Identify Columns]
    C -->|No| E[Use As-Is]
    D --> F[truthound mask]
    F --> G[Verify: truthound scan]
    G --> H{Clean?}
    H -->|Yes| I[Safe Data]
    H -->|No| J[Review Masking]
    J --> F
```

## 성능

대규모 데이터 집합의 경우 마스킹 용도:

- **스트리밍 모드**: 파일 >1M 행에 Polars 스트리밍 엔진 사용
- **네이티브 표현식**: 모든 연산은 벡터화된 Polars 표현식을 사용
- **메모리 효율**: 청크로 데이터 처리

```bash
# Large file masking (handled efficiently)
truthound mask large_file.parquet -o masked_large.parquet --strategy hash
```

## 관련 명령

- [`scan`](scan.md) - PII 스캔(마스크하기 전에 권장)
- [`check`](check.md) - 데이터 품질 검증

## 관련 문서

- [파이썬 API: th.mask()](../../python-api/core-functions.md#thmask)
- [데이터 개인 정보 보호 가이드](../../guides/privacy.md)
- [마스킹 전략](../../concepts/masking.md)
