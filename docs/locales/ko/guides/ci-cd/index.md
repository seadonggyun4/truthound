# CI/CD 검증 가이드

Truthound 검증을 풀 리퀘스트, 정기 파이프라인, 배포 전 점검에 추가하는 방법을 설명합니다.

## 대상 독자

- GitHub Actions, GitLab CI, Jenkins 또는 유사한 파이프라인에 유효성 검사를 추가하는 데이터 엔지니어
- 여러 저장소에 걸쳐 Truthound를 표준화하는 플랫폼 팀
- 애드혹 스크립트에서 반복 가능한 체크포인트 기반 검증으로 전환하는 팀

## 이 가이드를 사용할 때

다음 결과 중 하나를 원할 때 이 가이드를 사용하십시오.

- 10분 이내에 CI에서 첫 번째 유효성 검사를 실행
- 파이프라인 주석 및 아티팩트에 대해 기계 판독 가능한 출력 게시
- 일회성 검사를 재사용 가능한 체크포인트로 전환
- 실패한 검사를 담당 팀에 알리고 메타데이터를 활용해 알림 빈도와 에스컬레이션을 관리

## 첫 번째 CI 검증 작업 {#_3}

단일 저장소 수준 유효성 검사 작업으로 시작한 다음 체크포인트, 라우팅 및 릴리스 게이팅을 추가하면 됩니다.

```yaml
name: data-quality

on:
  pull_request:
  push:
    branches: [main]

jobs:
  validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install "truthound[dev]"
      - run: truthound check data/customers.csv --format github
```

실행 결과

- 풀 리퀘스트에 Truthound 검증의 통과 또는 실패 상태가 표시됩니다.
- CI 로그에는 이슈 요약이 포함됩니다.
- 이 검사를 나중에 체크포인트로 정의해 재사용할 수 있습니다.

## 권장 읽기 순서 {#_4}

1. [시작하기: 첫 번째 유효성 검사](../../getting-started/first-validation.md) 첫 번째 검증 워크플로 선택
2. [체크포인트 가이드](../checkpoints.md) 재사용 가능한 실행 단위를 이해
3. [CI 플랫폼 통합](../checkpoint/ci-platforms.md) 환경 감지 및 메타데이터 캡처
4. [체크포인트 CLI](../../cli/checkpoint/index.md) : 팀이 파이프라인 우선 작업을 선호하는 경우
5. [문서 배포 검증](../docs-deployment-verification.md) 파이프라인에 Data Docs 또는 문서 아티팩트가 게시되는 경우

## 목적에 맞는 시작 경로 {#_5}

### 경로 1. CI에서 첫 검증 실행

기존 파이프라인에 검증을 빠르게 도입하려는 팀에 적합합니다.

- 파이프라인에 Truthound 설치
- `truthound check ...` 실행
- 콘솔, JSON 또는 GitHub/GitLab용 결과 형식 선택
- 지정한 심각도 이상에서만 작업이 실패하도록 설정

여기서 시작:

- [CLI 체크](../../cli/core/check.md)
- [리포터 가이드](../reporters/index.md)
- [시작하기](../../getting-started/index.md)

### 경로 2. 체크포인트 기반 파이프라인

여러 데이터 세트, 환경 또는 승인 게이트가 있는 팀에 가장 적합합니다.

- 이름을 지정해 체크포인트 정의
- 브랜치, 커밋, 액터, 실행 ID에 대한 메타데이터 저장
- 검증 실패 알림의 전달 경로와 에스컬레이션 조건 설정
- 로컬 및 CI에서 동일한 체크포인트 재사용

여기서 시작:

- [체크포인트 기본](../checkpoint/basics.md)
- [체크포인트 CLI](../../cli/checkpoint/index.md)
- [체크포인트 라우팅](../checkpoint/routing.md)
- [체크포인트 에스컬레이션](../checkpoint/escalation.md)

### 경로 3. 여러 시스템의 검증 자동화 {#path-3}

여러 시스템을 중앙에서 운영하는 플랫폼 팀에 적합합니다.

- 설정과 자격 증명의 관리 방식 표준화
- 아티팩트 및 HTML 보고서 첨부
- 프로파일링 및 규칙 생성 작업 통합
- 워크플로우 모델을 다시 작성하지 않고 여러 CI 벤더 지원

여기서 시작:

- [설정 가이드](../configuration/index.md)
- [프로파일러 가이드](../profiler/index.md)
- [Data Docs 안내](../datadocs/index.md)
- [벤치마크 방법론](../benchmark-methodology.md)

## 구현 패턴 {#_6}

### 1단계. 실행 방식 선택

- 직접 파일 또는 데이터 소스 검증을 위한 `truthound check ...`
- `truthound checkpoint run ...`: 재사용 가능한 명명된 실행
- 파이프라인이 이미 코드로 데이터 액세스를 조정하는 경우 Python API

### 2단계. 출력 형식 선택

- 빠른 운영자 피드백을 위한 콘솔 출력
- 다운스트림 구문 분석용 JSON 또는 YAML
- CI 네이티브 주석 및 테스트 뷰를 위한 GitHub 또는 JUnit 스타일 리포터
- 사람이 읽을 수 있는 릴리스 아티팩트를 원할 때의 HTML 보고서

### 3단계. 실행 메타데이터 기록 {#3}

Truthound는 CI 제공자를 자동으로 감지하고 환경 컨텍스트를 첨부할 수 있습니다.

```python
from truthound.checkpoint.ci import get_ci_environment

env = get_ci_environment()
print(env.platform, env.branch, env.commit_sha, env.run_id)
```

지원되는 공급자 및 사용 가능한 메타데이터는 [CI 플랫폼 통합](../checkpoint/ci-platforms.md)을 참조하십시오.

### 4단계. 병합을 차단할 조건 선택

일반적인 선택:

- 중요한 테이블에서는 문제가 하나라도 발견되면 병합 차단
- 풀 리퀘스트에서 심각도가 high 또는 critical인 경우에만 병합 차단
- 드리프트 또는 프로파일링 델타에 경고하지만 차단하지 않음
- 유효성 검사에 실패하더라도 전체 아티팩트 게시

### 5단계. 알림 정책 설정

첫 번째 검증 작업이 안정적으로 실행되면 다음 정책을 적용할 수 있습니다.

- 잦은 정기 작업의 알림 빈도를 제한하는 [스로틀링](../checkpoint/throttling.md)
- 반복 경보를 위한 [중복 제거](../checkpoint/deduplication.md)
- 담당 팀으로 실패 알림을 보내는 [라우팅](../checkpoint/routing.md)
- 사고 워크플로우를 위한 [에스컬레이션](../checkpoint/escalation.md)

## 예제. GitHub Actions에서 체크포인트 CLI 실행 {#github-cli}

```yaml
name: checkpoint-validation

on:
  pull_request:

jobs:
  validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install "truthound[dev]"
      - run: truthound checkpoint init orders-pr --datasource data/orders.parquet
      - run: truthound checkpoint validate orders-pr
      - run: truthound checkpoint run orders-pr --format github
```

이 작업에서 확인할 수 있는 산출물

- 유효성 검사 요약이 포함된 작업 로그
- CI 컨텍스트로 강화된 체크포인트 메타데이터
- 다운스트림 시스템에 대한 JSON, JUnit 또는 HTML 출력 옵션

## 일반적인 실패 모드 {#_7}

### 로컬에서 통과한 검사가 CI에서 실패할 때 {#ci}

- 동일한 Truthound 버전이 두 환경에 설치되어 있는지 확인
- 파일 경로, 클라우드 자격 증명 및 환경 변수 기반 구성을 확인합니다.
- 샘플된 로컬 실행이 전체 데이터 문제를 마스킹하지 않는지 확인

### CI 결과를 읽거나 처리하기 어려울 때 {#ci_1}

- 작업을 다시 작성하기 전에 리포터를 변경해 보기
- [CI 리포터](../reporters/ci-reporters.md) 또는 [공통 출력 형식](../../cli/common/output-formats.md) 사용
- 기계 처리를 위한 JSON/JUnit 아티팩트 게시

### 같은 실패가 반복해서 보고될 때 {#_8}

- 반복된 실행을 체크포인트로 이동
- 조절 및 중복 제거 추가
- 검증 실패를 담당자나 데이터셋별 알림 경로로 전달

### 여러 CI 서비스를 함께 사용할 때 {#ci_2}

- [CI 플랫폼 통합](../checkpoint/ci-platforms.md) 환경 감지에 의존
- 유효성 검사 명령을 안정적으로 유지하고 러너 래퍼 만 변경하십시오.

## 관련 문서 {#_9}

- [체크포인트 가이드](../checkpoints.md)
- [체크포인트 CI 플랫폼](../checkpoint/ci-platforms.md)
- [체크포인트 CLI](../../cli/checkpoint/index.md)
- [설정 가이드](../configuration/index.md)
- [리포터 가이드](../reporters/index.md)
- [Data Docs 안내](../datadocs/index.md)
