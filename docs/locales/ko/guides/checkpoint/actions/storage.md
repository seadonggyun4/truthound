# 저장소 작업

결과를 저장하고 문서를 생성하는 동작.

## StoreValidationResult

파일 시스템, S3, GCS 및 기타 스토리지 백엔드에 유효성 검사 결과를 저장합니다.

### 기본 사용법

```python
from truthound.checkpoint.actions import StoreValidationResult

action = StoreValidationResult(
    store_path="./results",
    format="json",
    partition_by="date",
)
```

### 구성 (StoreResultConfig)

| 속성 | 유형 | 기본값 | 설명 |
|----------|------|---------|-------------|
| `store_path` | `str \| Path` | `"./truthound_results"` | 저장 경로 (로컬, `s3://`, `gs://`) |
| `store_type` | `str` | `"file"` | 저장 유형: `file`, `s3`, `gcs` |
| `format` | `str` | `"json"` | 체재: `json`, `yaml` |
| `partition_by` | `str` | `"date"` | 분할: `date`, `checkpoint`, `status`, `` |
| `retention_days` | `int` | `0` | 보존 기간 (0 = 무제한) |
| `include_validation_details` | `bool` | `True` | 자세한 검증 결과 포함 |
| `compress` | `bool` | `False` | gzip 압축 사용하기 |
| `notify_on` | `str` | `"always"` | 실행 조건 |

### 저장 경로 구조

`partition_by`에 근거한 저장 경로:

```
# partition_by="date"
./results/2024/01/15/{run_id}.json

# partition_by="checkpoint"
./results/daily_data_validation/{run_id}.json

# partition_by="status"
./results/failure/{run_id}.json

# partition_by="" (none)
./results/{run_id}.json
```

### 로컬 파일 시스템

```python
action = StoreValidationResult(
    store_path="./truthound_results",
    store_type="file",
    format="json",
    partition_by="date",
    compress=True,  # Saves as .json.gz
)
```

### AWS S3에서

```python
action = StoreValidationResult(
    store_path="s3://my-bucket/dq-results",
    store_type="s3",
    format="json",
    partition_by="date",
)

# AWS credentials use environment variables or AWS configuration files
# AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION
```

요구 사항: `pip install boto3`

### Google Cloud Storage

```python
action = StoreValidationResult(
    store_path="gs://my-bucket/dq-results",
    store_type="gcs",
    format="json",
    partition_by="checkpoint",
)

# GCP credentials use GOOGLE_APPLICATION_CREDENTIALS environment variable
```

요구 사항: `pip install google-cloud-storage`

### 결과 형식

저장된 JSON 구조:

```json
{
  "run_id": "20240115_120000_abc123",
  "checkpoint_name": "daily_data_validation",
  "run_time": "2024-01-15T12:00:00",
  "status": "failure",
  "data_asset": "users.csv",
  "duration_ms": 1523.5,
  "validation_run": {
    "run_id": "run_20260321_120000_abcd1234",
    "suite_name": "daily_data_validation",
    "source": "users.csv",
    "checks": [...],
    "issues": [...]
  },
  "validation_result": {
    "statistics": {
      "total_issues": 150,
      "critical_issues": 5,
      "high_issues": 25,
      "medium_issues": 70,
      "low_issues": 50,
      "pass_rate": 0.85,
      "total_rows": 100000,
      "total_columns": 15
    },
    "results": [...]  // Optional compatibility DTO when include_validation_details=True
  },
  "action_results": [...],
  "metadata": {...}
}
```

`validation_run`은 표준 3.0 결과 페이로드입니다. `validation_result`은 `include_validation_details=True`에서만 작성된 추가 지속성 지향 호환성 스냅샷입니다.

---

## UpdateDataDocs

HTML 형식 유효성 검사 보고서를 생성합니다.

### 기본 사용법

```python
from truthound.checkpoint.actions import UpdateDataDocs

action = UpdateDataDocs(
    site_path="./docs",
    format="html",
    include_history=True,
)
```

### 설정

| 속성 | 유형 | 기본값 | 설명 |
|----------|------|---------|-------------|
| `site_path` | `str \| Path` | `"./truthound_docs"` | 출력 디렉터리 |
| `format` | `str` | `"html"` | 출력 형식 : `html`, `markdown` |
| `include_history` | `bool` | `True` | 방문 기록 포함 |
| `max_history_items` | `int` | `100` | 최대 방문 기록 항목 |
| `template` | `str` | `"default"` | 템플릿: `default`, `minimal`, `detailed` |
| `notify_on` | `str` | `"always"` | 실행 조건 |

### 생성된 파일 구조

```
./docs/
├── index.html                 # Dashboard
├── checkpoints/
│   └── daily_data_validation/
│       ├── index.html         # Checkpoint overview
│       └── runs/
│           ├── 20240115_120000.html
│           └── 20240114_120000.html
├── history/
│   └── trend.json            # Trend data
└── assets/
    ├── style.css
    └── script.js
```

### 템플릿 설정

```python
# Default template - includes all information
action = UpdateDataDocs(template="default")

# Minimal template - essential information only
action = UpdateDataDocs(template="minimal")

# Detailed template - all issue details
action = UpdateDataDocs(template="detailed")
```

### YAML 설정

```yaml
actions:
  - type: store_result
    store_path: ./truthound_results
    partition_by: date
    format: json
    compress: true

  - type: update_docs
    site_path: ./truthound_docs
    format: html
    include_history: true
    max_history_items: 50
    template: default
```
