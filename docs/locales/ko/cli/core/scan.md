# truthound scan

데이터 파일에서 개인 식별 정보(PII)를 스캔합니다. 이 명령은 보호가 필요할 수 있는 민감한 데이터 패턴을 감지합니다.

## 명령 구문

```bash
truthound scan [FILE] [OPTIONS]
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
| `--format` | `-f` | `console` | 출력 형식 (콘솔, json, html) |
| `--output` | `-o` | None | 출력 파일 경로 (html 형식에 필요) |

## 설명

`scan` 명령은 개인 식별 정보(PII)를 감지하기 위해 데이터를 분석합니다.

- **연락처 정보**: 이메일 주소, 전화번호
- **인증 문서**: SSN, 여권 번호, 국가 ID
- **재무 데이터**: 신용카드 번호, 은행 계좌
- **위치 데이터**: 주소, 좌표
- **이름**: 사람 이름 감지

각 발견은 PII 존재 가능성을 나타내는 신뢰 점수를 포함합니다.

## 예제

### 기본 PII 스캔

```bash
truthound scan customers.csv
```

출력:
```
PII Scan Report
===============
File: customers.csv
Rows: 1000
Columns: 8

Potential PII Detected:

  Column          Type              Confidence    Samples
  ──────────────────────────────────────────────────────────
  email           Email             98%           john@example.com, ...
  phone           Phone Number      95%           +1-555-123-4567, ...
  ssn             SSN               99%           123-45-6789, ...
  full_name       Person Name       85%           John Smith, ...

Recommendations:
  - Consider masking 'email', 'phone', 'ssn' columns before sharing
  - Use 'truthound mask' to anonymize sensitive data
```

### JSON 출력

```bash
truthound scan data.csv --format json -o pii_report.json
```

출력 파일:
```json
{
  "file": "data.csv",
  "rows": 1000,
  "columns": 8,
  "findings": [
    {
      "column": "email",
      "pii_type": "email",
      "confidence": 0.98,
      "match_count": 950,
      "sample_values": ["john@example.com", "jane@test.org"]
    },
    {
      "column": "ssn",
      "pii_type": "ssn",
      "confidence": 0.99,
      "match_count": 1000,
      "sample_values": ["***-**-****"]
    }
  ],
  "summary": {
    "total_pii_columns": 4,
    "high_confidence": 3,
    "medium_confidence": 1
  }
}
```

### HTML 보고서

```bash
# Requires: pip install truthound[reports]
truthound scan customers.csv --format html -o pii_report.html
```

다음을 사용하여 대화식 HTML 보고서를 생성합니다.

- PII 결과의 시각적 요약
- 열별 열 분해
- 신뢰 지표
- 치료 권고

!!! warning "HTML 보고서 종속성"
    HTML 보고서에는 Jinja2가 필요합니다. 다음을 사용하여 설치합니다.
    ```bash
    pip install truthound[reports]
    ```

## 감지된 PII 유형

### 연락처 정보

| 유형 | 패턴 | 예제 |
|------|---------|---------|
| 이메일 | RFC 5322 이메일 형식 | `john@example.com` |
| 전화 | 국제 전화 번호 | `+1-555-123-4567` |
| 관련기관 | 거리 주소 | `123 Main St, City` |

### 인증 문서

| 유형 | 패턴 | 예제 |
|------|---------|---------|
| SSN | 미국 사회 보장 번호 | `123-45-6789` |
| 여권 | 여권 번호 형식 | `AB1234567` |
| 대한민국 주민등록번호 | 한국 주민등록 | `123456-1234567` |
| 국가 ID | 다양한 국가 ID 형식 | 다양한 |

### 재무 데이터

| 유형 | 패턴 | 예제 |
|------|---------|---------|
| 신용카드 | 비자, MC, 아멕스 등 | `4111-1111-1111-1111` |
| 은행 계좌 | 은행 계좌 패턴 | `****1234` |
| IBAN | 국제 은행 계좌 | `DE89370400440532013000` |

### 기타

| 유형 | 패턴 | 예제 |
|------|---------|---------|
| IP 주소 | IPv4/IPv6를 지원합니다 | `192.168.1.1` |
| 생년월일 | 컨텍스트에서 날짜 패턴 | `1990-01-15` |
| 담당자 이름 | 이름 패턴 | `John Smith` |

## 신뢰 수준

| 수준 | 점수 | 통역 |
|-------|-------|----------------|
| 높음 | 90-100% | 매우 가능성 있는 PII, 액션 추천 |
| 중간 | 70-89% | 가능한 PII, 권장 검토 |
| 낮음 | 50-69% | PII, 수동 검토를 포함 할 수 있음 |

## 사용 사례

### 1. 데이터 사전 검토

외부에서 데이터를 공유하기 전에:

```bash
# Scan for PII
truthound scan export_data.csv

# If PII found, mask it
truthound mask export_data.csv -o safe_export.csv
```

### 2. 준수 감사

준수를 위한 감사 보고서 생성:

```bash
truthound scan *.csv --format json -o compliance_audit.json
```

### 3. CI/CD 파이프라인

데이터 파이프라인에서 PII 누출 방지:

```yaml
- name: Check for PII
  run: |
    truthound scan output/*.csv --format json -o pii_scan.json
    if grep -q '"total_pii_columns": [1-9]' pii_scan.json; then
      echo "PII detected! Review required."
      exit 1
    fi
```

### 4. 데이터 카탈로그 통합

데이터 카탈로그에 대한 자동화된 PII 태그 지정:

```bash
for file in data/*.parquet; do
  truthound scan "$file" --format json -o "scans/$(basename $file .parquet)_pii.json"
done
```

## 마스킹과 작업 흐름

```mermaid
graph LR
    A[Raw Data] --> B[truthound scan]
    B --> C{PII Found?}
    C -->|Yes| D[truthound mask]
    C -->|No| E[Safe to Use]
    D --> F[Masked Data]
    F --> E
```

```bash
# Step 1: Scan for PII
truthound scan customers.csv --format json -o scan_result.json

# Step 2: If PII found, mask the columns
truthound mask customers.csv -o customers_safe.csv -c email,phone,ssn

# Step 3: Verify masking
truthound scan customers_safe.csv
```

## 관련 명령

- [`mask`](mask.md) - 마스크에 민감한 데이터
- [`check`](check.md) - 데이터 품질 검증

## 관련 문서

- [파이썬 API: th.scan()](../../python-api/core-functions.md#thscan)
- [데이터 마스킹 가이드](../../guides/data-masking.md)
- [개인정보 준수](../../guides/privacy.md)
