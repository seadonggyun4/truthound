# Truthound 3.1.1 릴리스 노트

## 주요 변경 사항

3.1 계열의 패치 버전입니다. AI 검토 결과를 사용하는 다른 프로그램이 원본 데이터의 표준 식별 키를 구할 수 있도록 함수를 추가했습니다.

## 추가된 기능

- `truthound.ai.resolve_source_key(...)`를 `truthound.ai`에서 직접 호출할 수 있습니다.
- 대시보드와 다른 검토 도구에서 `TruthoundContext`의 내부 구현에 접근하지 않고도 원본 데이터의 키를 구할 수 있습니다.
- 기존 제안·분석·승인 API인 `suggest_suite(...)`, `explain_run(...)`, `approve_proposal(...)`, `reject_proposal(...)`, `apply_proposal(...)`도 그대로 사용할 수 있습니다.

## 호환성

- AI 의존성을 설치하지 않아도 `truthound`를 가져올 수 있습니다.
- AI 기능은 `truthound[ai]`로 선택 설치합니다.
- 기존 Core 검증 실행 경로와 작업 공간 계약을 유지합니다.

## 업그레이드

```bash
pip install --upgrade truthound
```

AI 기능도 함께 사용하려면 다음 명령을 실행합니다.

```bash
pip install --upgrade truthound[ai]
```
