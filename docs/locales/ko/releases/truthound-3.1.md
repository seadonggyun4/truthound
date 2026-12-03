# Truthound 3.1 릴리스 노트

## 주요 변경 사항

Truthound 3.1은 기존 검증 커널과 기본 작업 공간에 선택형 AI 검토 기능을 추가합니다.

- 공식 AI 네임스페이스는 `truthound.ai`입니다.
- 최상위 패키지의 `truthound.has_ai_support()`와 `truthound.get_ai_support_status()`로 AI 지원 여부를 확인할 수 있습니다.
- `suggest_suite(...)`는 제안한 검증 모음을 검토하고 다시 조회할 수 있도록 저장합니다.
- `explain_run(...)`은 실행 결과를 분석해 표준 형식으로 저장합니다.
- 제안 승인·거부·적용에는 타입을 명시한 API가 있습니다.
- 제안 생성과 실행 분석에 쓰이는 두 OpenAI 연동 경로를 실제 호출로 점검하는 도구를 추가했습니다.
- 공개 문서에서 대시보드의 역할과 범위를 개요로 안내합니다.

## 공개 API

다음 AI 기능을 추가했습니다.

- 지원 여부 조회: `has_ai_support()`, `get_ai_support_status()`
- 검토 자료 생성: `suggest_suite(...)`, `explain_run(...)`
- 제안 처리: `approve_proposal(...)`, `reject_proposal(...)`, `apply_proposal(...)`
- 목록 및 상세 조회: `list_proposals(...)`, `show_proposal(...)`, `list_analyses(...)`, `show_analysis(...)`

AI 의존성을 설치하지 않아도 기존처럼 `truthound`를 가져와 사용할 수 있습니다.

## 제품별 문서 범위

- 오케스트레이션은 공식 제품 계층으로 계속 상세히 문서화합니다.
- 대시보드는 공개 포털의 개요 페이지에서 소개합니다.
- 공개 문서 빌드에는 별도 대시보드 매뉴얼의 복사본이 필요하지 않습니다.
- 새 `AI` 섹션에서는 지원 범위, 저장 형식, 민감 정보 제거 정책, 제공자 계약, 릴리스 검증 기준을 설명합니다.

## 업그레이드

AI 기능이 필요하면 선택 의존성을 함께 설치합니다.

```bash
pip install truthound[ai]
```

기본 검증 기능은 기존처럼 `pip install truthound`로 설치합니다.
