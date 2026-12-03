# truthound plugins info

특정 플러그인에 대한 자세한 정보를 표시합니다.

## 명령 구문

```bash
truthound plugins info <NAME> [OPTIONS]
```

## 인수

| 인수 | 필수 | 설명 |
|----------|----------|-------------|
| `NAME` | 예 | 플러그인 이름 |

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--json` | | `False` | JSON 형식으로 출력 |

## 설명

`plugins info` 명령은 플러그인에 대한 자세한 정보를 표시합니다.

1. **표시 내용** 이름, 버전, 유형 및 상태
2. **표시** 설명, 저자 및 홈페이지
3. **목록** 호환성 요구 사항
4. **표시 내용** 종속성 (플러그인 및 파이썬 패키지)
5. **표시** 태그 및 메타데이터

## 예제

### 기본 정보

```bash
truthound plugins info my-validator
```

출력:
```
╭─────────────── Plugin: my-validator ───────────────╮
│ Name: my-validator                                  │
│ Version: 0.1.0                                      │
│ Type: validator                                     │
│ Description: Custom validators for data quality    │
│ Author: John Doe                                    │
│ Homepage: https://github.com/johndoe/my-validator  │
│ License: MIT                                        │
│                                                     │
│ Compatibility:                                      │
│   Min Truthound: 1.0.0                              │
│   Max Truthound: Any                                │
│                                                     │
│ Dependencies:                                       │
│   Plugins: None                                     │
│   Python: pandas>=2.0                               │
│                                                     │
│ Tags: validation, custom                            │
╰─────────────────────────────────────────────────────╯
```

### JSON 출력

```bash
truthound plugins info my-validator --json
```

출력:
```json
{
  "name": "my-validator",
  "version": "0.1.0",
  "type": "validator",
  "state": "active",
  "description": "Custom validators for data quality",
  "author": "John Doe",
  "homepage": "https://github.com/johndoe/my-validator",
  "license": "MIT",
  "min_truthound_version": "1.0.0",
  "max_truthound_version": null,
  "dependencies": [],
  "python_dependencies": ["pandas>=2.0"],
  "tags": ["validation", "custom"]
}
```

## 정보 필드

| 필드 | 설명 |
|-------|-------------|
| 이름 | 플러그인 식별자 |
| 버전 | 플러그인 버전 (semver) |
| 유형 | 플러그인 유형 (검증기/리포터/훅/등) |
| 상태 | 현재 상태 (발견/로드/활성/등.) |
| 설명 | 플러그인 설명 |
| 작성자 | 플러그인 작성자 |
| 홈페이지 | 프로젝트 홈페이지 URL |
| 라이선스 | 라이선스 종류 |
| 분 Truthound | 최소 호환 버전 Truthound |
| 최대 Truthound | 최대 호환 가능 Truthound 버전 |
| 플러그인 의존성 | 필수 플러그인 |
| 파이썬 의존성 | 필요한 Python 패키지 |
| 태그 | 분류를 위한 플러그인 태그 |

## 사용 사례

### 1. 플러그인 호환성 확인

```bash
# Verify plugin is compatible with your Truthound version
truthound plugins info my-validator
```

### 2. 보기 의존성

```bash
# Check what dependencies a plugin needs
truthound plugins info custom-reporter
```

### 3. 플러그인 정보 내보내기

```bash
# Export to JSON for documentation
truthound plugins info my-validator --json > plugin-info.json
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류 (플러그인을 찾을 수 없습니다, 인스턴스화에 실패했습니다) |

## 관련 명령

- [`plugins list`](list.md) - 모든 플러그인 목록
- [`plugins load`](load.md) - 플러그인 불러오기
- [`plugins enable`](enable.md) - 플러그인 활성화

## 관련 문서

- [플러그인 명령 개요](index.md)
- [플러그인 시스템](../../concepts/plugins.md)
