# Core 명령

핵심 명령은 검증, 프로파일링 및 데이터 보호를 위해 필수 데이터 품질 작업을 제공합니다.

## 개요

| 명령 | 설명 | 주요 사용 사례 |
|---------|-------------|------------------|
| [`learn`](learn.md) | 데이터에서 스키마 배우기 | 스키마 추론 |
| [`check`](check.md) | 데이터 품질 검증 | 데이터 유효성 검사 |
| [`scan`](scan.md) | PII 스캔 | 개인정보 보호 준수 |
| [`mask`](mask.md) | 민감한 데이터 마스크 | 데이터 익명화 |
| [`profile`](profile.md) | 데이터 프로필 생성 | 데이터 탐색 |
| [`read`](read.md) | 데이터 읽기 및 미리보기 | 데이터 검사 |
| [`compare`](compare.md) | 데이터 표류 감지 | 모델 모니터링 |

## 일반적인 작업 흐름

```mermaid
graph LR
    A[Raw Data] --> B[learn]
    B --> C[schema.yaml]
    A --> D[check]
    C --> D
    D --> E{Issues?}
    E -->|Yes| F[Fix Data]
    E -->|No| G[scan]
    G --> H{PII Found?}
    H -->|Yes| I[mask]
    H -->|No| J[Ready]
    I --> J
```

### 1. 스키마 학습

먼저, 참조 데이터에서 스키마를 학습합니다.

```bash
truthound learn reference_data.csv -o schema.yaml
```

### 2. 데이터 검증

스키마에 대해 새 데이터 검증:

```bash
truthound check new_data.csv --schema schema.yaml --strict
```

### 3. PII 탐지

개인 식별 정보를 스캔:

```bash
truthound scan customer_data.csv
```

### 4. 자료 복면

공유하기 전에 민감한 열 마스크 :

```bash
truthound mask customer_data.csv -o safe_data.csv --strategy hash
```

### 5. 자료 윤곽

분석을 위한 통계 프로파일 생성:

```bash
truthound profile data.csv --format json -o profile.json
```

### 6. 드리프트 감지

데이터 세트를 비교하여 분포 변경 사항을 검색합니다.

```bash
truthound compare baseline.csv production.csv --method psi
```

## 일반적인 옵션

모든 핵심 명령은 이러한 공통 패턴을 공유합니다.

### 출력 형식 (`-f, --format`)

```bash
# Console output (default)
truthound check data.csv

# JSON output
truthound check data.csv --format json

# HTML report
truthound check data.csv --format html -o report.html
```

### 출력 파일 (`-o, --output`)

```bash
truthound check data.csv -o results.json --format json
```

### 엄격한 모드 (`--strict`)

문제가 발견되면 코드 1로 종료하십시오 (CI / CD에 유용합니다).

```bash
truthound check data.csv --strict
truthound compare baseline.csv current.csv --strict
```

## 데이터 소스 옵션

모든 핵심 명령어는 파일 대신 데이터베이스에서 직접 읽어들이는 데이터 소스 옵션을 허용합니다. 이러한 옵션을 사용할 때, file 인수는 선택사항이 됩니다.

| 옵션 | 짧은 옵션 | 설명 |
|--------|-------|-------------|
| `--connection` | `--conn` | 데이터베이스 연결 문자열 (e.g., `postgresql://user:pass@host/db`) |
| `--table` | | 데이터베이스 테이블 이름 |
| `--query` | | SQL 쿼리(`--table` 대신 사용) |
| `--source-config` | `--sc` | 데이터 원본 설정 파일의 경로 (JSON/YAML) |
| `--source-name` | | 데이터 소스에 사용할 레이블 |

```bash
# Validate a database table directly
truthound check --connection "postgresql://user:pass@host/db" --table users --strict

# Profile from a source config file
truthound profile --source-config prod_db.yaml

# Read and preview database data
truthound read --connection "sqlite:///data.db" --table orders --head 20
```

연결 문자열 형식, 설정 파일 및 보안 모범 사례에 대한 자세한 내용은 [CLI 데이터 원본 가이드](../../guides/datasources/cli-datasource-guide.md)을 참조하십시오.

## CI/CD 연동

CI/CD 파이프라인에서 핵심 명령을 사용하십시오.

```yaml
# GitHub Actions example
- name: Validate Data Quality
  run: truthound check data/*.csv --strict

- name: Check for PII
  run: truthound scan data/*.csv --format json -o pii_report.json
```

## 다음 단계

- [read](read.md) - 데이터 읽기 및 미리보기
- [learn](learn.md) - 데이터에서 스키마 알아보기
- [check](check.md) - 데이터 품질 검증
- [scan](scan.md) - PII 스캔
- [mask](mask.md) - 마스크에 민감한 데이터
- [profile](profile.md) - 데이터 프로필 생성
- [compare](compare.md) - 데이터 드리프트 감지
