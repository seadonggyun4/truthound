# truthound new list

사용 가능한 스캐폴드 형식 목록입니다.

## 명령 구문

```bash
truthound new list [OPTIONS]
```

## 옵션

| 옵션 | 짧은 옵션 | 기본값 | 설명 |
|--------|-------|---------|-------------|
| `--verbose` | `-v` | `False` | 자세한 설명 보기 |

## 설명

`new list` 명령은 `new` 명령으로 생성할 수 있는 모든 템플릿 유형을 보여줍니다:

1. **표시 내용** 템플릿 유형 이름
2. **표시** 간단한 설명
3. **목록** 사용 가능한 옵션 (동사 모드 포함)

## 예제

### 기본 목록

```bash
truthound new list
```

출력:
```
Available Scaffolds:
  validator  - Create custom validator
  reporter   - Create custom reporter
  plugin     - Create plugin package
```

### 동사 목록

```bash
truthound new list --verbose
```

출력:
```
Available Scaffolds:

validator
  Create custom validator with boilerplate code
  Templates: basic, column, pattern, range, comparison, composite, full
  Options: --template, --author, --description, --category, --tests, --docs

reporter
  Create custom reporter with boilerplate code
  Templates: basic, full
  Options: --template, --author, --description, --extension, --content-type

plugin
  Create plugin package with multiple components
  Types: validator, reporter, hook, datasource, action, full
  Options: --type, --author, --description, --tests, --min-version, --python
```

## 생성 템플릿 유형

| 유형 | 설명 | 사용 사례 |
|------|-------------|----------|
| `validator` | 사용자 정의 검증 로직 | 데이터 품질 검사 |
| `reporter` | 사용자 정의 출력 형식 | 보고서 생성 |
| `plugin` | 패키지 확장 기능 | 배포 가능한 구성 요소 |

## 사용 사례

### 1. 사용 가능한 옵션 찾기

```bash
# See what can be scaffolded
truthound new list

# Get details about each scaffold type
truthound new list -v
```

### 2. 컴포넌트를 생성하기 전에

```bash
# Check available scaffold types
truthound new list

# Then create the appropriate type
truthound new validator my_check
```

### 3. 문서 참조

```bash
# Quick reference for available scaffolds
truthound new list --verbose
```

## 종료 코드

| 코드 | 조건 |
|------|-----------|
| 0 | 성공 |
| 1 | 오류 |

## 관련 명령

- [`new validator`](new-validator.md) - 사용자 정의 검증기 만들기
- [`new reporter`](new-reporter.md) - 사용자 지정 리포터 만들기
- [`new plugin`](new-plugin.md) - 플러그인 패키지 만들기
- [`new templates`](new-templates.md) - 사용 가능한 템플릿 목록

## 관련 문서

- [스캐폴딩 개요](index.md)
- [플러그인 시스템](../../concepts/plugins.md)
