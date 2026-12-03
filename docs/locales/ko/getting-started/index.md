# 시작하기

Truthound를 설치하고 데이터셋을 처음 검증하는 과정을 안내합니다. 검사가 끝나면 결과를 읽고 저장된 파일을 확인할 수 있습니다.

## 이런 분께 권합니다

다음 중 하나에 해당하면 이 문서부터 읽어보세요.

- Truthound를 GX, Pandera, Soda 또는 자체 검증 도구와 비교하는 분
- 팀에 합류해 검증 환경을 처음 설정하는 분
- 일회성 스크립트를 반복 가능한 로컬 검증 절차로 바꾸려는 분
- 심화 가이드에 앞서 3.x의 작동 방식을 이해하려는 분

## 권장 순서

1. [설치](installation.md)
2. [빠른 시작](quickstart.md)
3. [첫 데이터 검증](first-validation.md)
4. [기본 설정과 컨텍스트](../concepts/zero-config.md)
5. [아키텍처](../concepts/architecture.md)

## 사용 환경별 시작 지점

| 사용 환경 | 시작할 문서 | 적합한 경우 |
|----------|-----------------|-------------------|
| Python | [빠른 시작](quickstart.md) | 노트북, 스크립트, 서비스, 데이터 애플리케이션에서 사용할 때 |
| 명령줄 | [명령줄에서 실행](quickstart.md#cli-workflow) | 셸이나 CI에서 검증할 때 |
| 실습 | [튜토리얼](../tutorials/index.md) | 예제를 처음부터 끝까지 직접 실행할 때 |
| 운영 배포 | [체크포인트 가이드](../guides/checkpoints.md) | 검증 자동화, 결과 라우팅, 알림을 설정할 때 |

## 여기서 다루는 내용

- 기본 패키지와 선택 기능 설치
- 별도 설정 없이 `th.check()`와 `truthound check` 실행
- `.truthound/` 작업 공간의 용도와 구성
- 기본값을 사용할 때와 검사 모음·오케스트레이션을 직접 구성할 때의 차이

## 다음 단계

- [튜토리얼](../tutorials/index.md)에서 단계별 예제를 실행하세요.
- [가이드](../guides/index.md)에서 작업별 사용법을 찾으세요.
- [레퍼런스](../reference/index.md)에서 Python API와 CLI 명령을 확인하세요.
- 기존 환경을 업그레이드한다면 [3.0 마이그레이션](../guides/migration-3.0.md)을 참고하세요.
