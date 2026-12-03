# 목록 형식

스위트 생성에 사용할 수 있는 출력 형식을 나열합니다.

## 명령 구문

```bash
truthound list-formats
```

## 설명

`generate-suite` 및 `quick-suite` 명령에 대한 설명과 함께 지원되는 모든 출력 형식을 표시합니다.

## 사용 가능한 형식

| 형식 | 설명 |
|--------|-------------|
| `yaml` | 사람이 읽을 수 있는 YAML 형식(기본값) |
| `json` | 기계 판독 가능한 JSON 형식 |
| `python` | 검증자를 사용한 실행 가능한 파이썬 코드 |
| `toml` | TOML 설정 형식 |
| `checkpoint` | CI/CD를 위한 Truthound의 체크포인트 체재 |

## 예제

```bash
$ truthound list-formats
Available output formats:

  yaml         - Human-readable YAML format (default)
  json         - Machine-readable JSON format
  python       - Executable Python code with validators
  toml         - TOML configuration format
  checkpoint   - Truthound checkpoint format for CI/CD
```

## 관련 명령

- [`generate-suite`](generate-suite.md) - 프로필에서 유효성 검사 규칙 생성
- [`quick-suite`](quick-suite.md) - 한 단계의 규칙을 프로파일링하고 생성
- [`list-presets`](list-presets.md) - 사용 가능한 구성 사전 설정 목록
- [`list-categories`](list-categories.md) - 사용 가능한 규칙 범주 목록
