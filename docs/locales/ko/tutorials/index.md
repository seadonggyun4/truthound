# 튜토리얼

작은 데이터셋을 검사하는 첫 실습부터 검증 규칙을 만들고 운영 환경에서 자동으로 실행하는 과정까지, 예제를 따라 하며 배울 수 있습니다.

## 학습 순서

```mermaid
graph LR
    A[First Validation] --> B[Data Profiling]
    B --> C[Custom Validator]
    C --> D[Enterprise Setup]
    D --> E[Examples]
```

## 실습 선택

<div class="grid cards" markdown>

-   :material-chart-bar: **데이터 프로파일링**

    ---

    데이터의 분포와 통계를 살펴보고 검증 규칙을 자동 생성합니다.

    [:octicons-arrow-right-24: 데이터 프로파일링](data-profiling.md)

-   :material-play-circle: **첫 데이터 검증**

    ---

    첫 데이터셋을 검증하고 `ValidationRunResult`와 `.truthound/`에 저장된 결과를 확인합니다.

    [:octicons-arrow-right-24: 첫 데이터 검증](first-validation.md)

-   :material-puzzle: **사용자 정의 검증기**

    ---

    데코레이터, 클래스, 빌더로 프로젝트에 필요한 검증기를 만듭니다.

    [:octicons-arrow-right-24: 사용자 정의 검증기](custom-validator.md)

-   :material-server: **운영 환경 설정**

    ---

    CI/CD, 체크포인트, 알림과 운영 설정을 연결합니다.

    [:octicons-arrow-right-24: 운영 환경 설정](enterprise-setup.md)

-   :material-code-tags: **활용 예제**

    ---

    드리프트·이상치 탐지, 개인정보 마스킹 등 목적에 맞는 예제를 실행합니다.

    [:octicons-arrow-right-24: 활용 예제](examples.md)

</div>

## 난이도와 소요 시간

| 실습 | 난이도 | 예상 시간 | 주요 내용 |
|----------|-------|------|--------|
| 첫 데이터 검증 | 입문 | 15분 | 기본 설정, 컨텍스트, 표준 결과 모델 |
| 데이터 프로파일링 | 입문 | 20분 | 프로파일 API, 스키마 학습, 규칙 생성 |
| 사용자 정의 검증기 | 중급 | 30분 | 데코레이터, 빌더, 테스트 도구 |
| 운영 환경 설정 | 고급 | 45분 | CI/CD, 체크포인트, 알림, 모니터링 |
| 활용 예제 | 전체 | 45분 | 드리프트, 이상치, 개인정보, 테이블 간 검증, 시계열 |

## 처음 실습한다면

다음 순서로 진행하세요.

1. [첫 데이터 검증](first-validation.md)으로 검증과 결과 확인을 한 번 실행합니다.
2. [데이터 프로파일링](data-profiling.md)으로 데이터를 이해하고 검사 모음을 구성합니다.
3. [사용자 정의 검증기](custom-validator.md)에 업무 규칙을 추가합니다.
4. [운영 환경 설정](enterprise-setup.md)에서 실행을 자동화합니다.
5. [활용 예제](examples.md)에서 필요한 작업을 더 살펴봅니다.

## 관련 문서

참조 문서와 기능별 사용법은 아래에서 찾을 수 있습니다.

- [시작하기](../getting-started/index.md)에서 설치 및 첫 실행
- [CLI 레퍼런스](../cli/index.md)에서 명령과 옵션 조회
- [Python API](../python-api/index.md)에서 프로그래밍 인터페이스 확인
- [가이드](../guides/index.md)에서 기능별 사용법 확인
