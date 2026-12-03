# truthound read

파일 또는 데이터베이스 연결에서 데이터를 읽고 미리 봅니다. 행/열 선택, 여러 출력 형식 및 스키마 검사를 지원합니다.

## 명령 구문

```bash
truthound read [FILE] [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `file` | 아니요 | 데이터 파일 경로(CSV, JSON, Parquet, NDJSON) |

## 데이터 소스 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--connection` | `--conn` | None | 데이터베이스 연결 문자열 |
| `--table` | | None | 데이터베이스 테이블 이름 |
| `--query` | | None | SQL 쿼리(`--table` 대신 사용) |
| `--source-config` | `--sc` | None | 데이터 소스 설정 파일 경로 (JSON/YAML) |
| `--source-name` | | None | 데이터 소스에 사용할 레이블 |

## 선택 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--head` | `-n` | None | 첫 번째 N행만 보이기 |
| `--sample` | `-s` | None | N행의 무작위 샘플 |
| `--columns` | `-c` | None | 포함할 열(쉼표로 구분) |

## 출력 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--format` | `-f` | `table` | 출력 형식 (테이블, CSV, JSON, 쪽모이 세공, NDJSON) |
| `--output` | `-o` | None | 출력 파일 경로 |

## 검사 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--schema-only` | | `false` | 열 이름과 형식만 표시 |
| `--count-only` | | `false` | 행 수만 보이기 |

## 예제

### 기본 읽기

```bash
truthound read data.csv
truthound read data.parquet --head 20
truthound read data.csv --columns id,name,age
```

### 데이터베이스 읽기

```bash
truthound read --connection "postgresql://user:pass@host/db" --table users
truthound read --connection "sqlite:///data.db" --table orders --head 10
truthound read --source-config db.yaml --sample 1000
```

### Schema 검사

```bash
truthound read data.csv --schema-only
truthound read --connection "postgresql://host/db" --table users --schema-only
```

### 형식 변환

```bash
truthound read data.csv --format json -o output.json
truthound read data.csv --format parquet -o output.parquet
truthound read data.csv --format csv --head 100
```

### 행 수

```bash
truthound read data.csv --count-only
```

## 관련 명령

- [`check`](check.md) - 데이터 품질 검증
- [`profile`](profile.md) - 데이터 프로필 생성
- [`learn`](learn.md) - 데이터에서 스키마 알아보기

## 관련 문서

- [파이썬 API: th.read()](../../python-api/core-functions.md#thread)
- [데이터 소스 옵션](../../guides/datasources/cli-datasource-guide.md)
