# 플러그인 명령

Truthound 플러그인을 검색, 로드 및 관리하기 위한 플러그인 관리 명령.

## 개요

| 명령 | 설명 | 주요 사용 사례 |
|---------|-------------|------------------|
| [`plugins list`](list.md) | 발견된 플러그인 목록 | 발견 |
| [`plugins info`](info.md) | 플러그인 상세 정보 보기 | 검사 |
| [`plugins load`](load.md) | 플러그인 불러오기 | 활성화 |
| [`plugins unload`](unload.md) | 플러그인 언로드 | 청소 |
| [`plugins enable`](enable.md) | 플러그인 활성화 | 활성화 |
| [`plugins disable`](disable.md) | 플러그인 비활성화 | 비활성화 |
| [`plugins create`](create.md) | 플러그인 템플릿 생성 | 개발 |

## 플러그인 종류

| 유형 | 설명 |
|------|-------------|
| `validator` | 사용자 정의 검증기 플러그인 |
| `reporter` | 사용자 지정 리포터 플러그인 |
| `hook` | 이벤트 훅 플러그인 (인증 전후) |
| `datasource` | 데이터 소스 연결 플러그인 |
| `action` | 알림/액션 플러그인 |
| `custom` | 범용 커스텀 플러그인 |

## 플러그인 상태

| 상태 | 설명 | 색상 |
|-------|-------------|-------|
| `discovered` | 발견 (로드되지 않음) | 노란색 |
| `loading` | 로드 중 | 청록색 |
| `loaded` | 로드 완료 | 파란색 |
| `active` | 활성화됨 | 녹색 |
| `inactive` | 비활성화됨 | 회색 |
| `error` | 오류 발생 | 빨간색 |
| `unloading` | 불러오는 중 | 노란색 |

## 플러그인 수명 주기

```mermaid
graph LR
    A[discovered] --> B[loading]
    B --> C[loaded]
    C --> D[active]
    D --> E[inactive]
    E --> D
    C --> F[unloading]
    F --> A
    B --> G[error]
    C --> G
```

## 간단한 예제

### 목록 플러그인

```bash
# List all plugins
truthound plugins list

# Filter by type
truthound plugins list --type validator

# Filter by state
truthound plugins list --state active

# Verbose output with details
truthound plugins list --verbose

# JSON output
truthound plugins list --json
```

### 플러그인 관리

```bash
# Load and activate plugin
truthound plugins load my-validator

# Load without activating
truthound plugins load my-validator --no-activate

# Enable/disable plugin
truthound plugins enable my-validator
truthound plugins disable my-validator

# Unload plugin
truthound plugins unload my-validator
```

### 플러그인 만들기

```bash
# Create validator plugin
truthound plugins create my-validator --type validator

# Create with author info
truthound plugins create my-reporter --type reporter --author "John Doe"

# Create in specific directory
truthound plugins create my-hook --type hook --output ./plugins
```

## 플러그인 개발 워크플로

```bash
# 1. Create plugin template
truthound plugins create my-custom-validator --type validator

# 2. Develop and install
cd truthound-plugin-my-custom-validator
pip install -e .

# 3. Verify plugin
truthound plugins list

# 4. Load and test
truthound plugins load my-custom-validator
truthound check data.csv --validators my-custom-validator

# 5. Disable/unload when done
truthound plugins disable my-custom-validator
truthound plugins unload my-custom-validator
```

## 생성된 플러그인 구조

```
truthound-plugin-my-validator/
├── my_validator/
│   ├── __init__.py
│   └── plugin.py      # Plugin implementation
├── pyproject.toml     # Package config (entry-point)
└── README.md          # Documentation
```

## 사용 사례

### 1. 사용 가능한 플러그인 찾기

```bash
# See all plugins with their states
truthound plugins list --verbose

# Find validator plugins
truthound plugins list --type validator
```

### 2. 플러그인 수명 관리

```bash
# Load plugin for use
truthound plugins load my-validator

# Temporarily disable
truthound plugins disable my-validator

# Re-enable when needed
truthound plugins enable my-validator

# Unload when no longer needed
truthound plugins unload my-validator
```

### 3. 사용자 지정 플러그인 만들기

```bash
# Create a custom validator
truthound plugins create company-validators \
  --type validator \
  --author "Data Team" \
  --output ./plugins
```

## 명령 참조

- [플러그인 목록](list.md) - 발견된 플러그인 목록
- [플러그인 정보](info.md) - 플러그인 세부 정보 표시
- [플러그인 로드](load.md) - 플러그인 불러오기
- [플러그인 언로드](unload.md) - 플러그인 언로드
- [플러그인 활성화](enable.md) - 플러그인 활성화
- [플러그인 비활성화](disable.md) - 플러그인 사용안함
- [플러그인 만들기](create.md) - 플러그인 템플릿 만들기

## 관련 문서

- [플러그인 시스템](../../concepts/plugins.md)
- [사용자 정의 검증기 튜토리얼](../../tutorials/custom-validator.md)
- [기본 파일 생성 명령](../scaffolding/index.md)
