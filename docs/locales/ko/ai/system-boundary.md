# AI와 검증 커널의 경계

AI 기능은 검증 커널 외부에 있는 선택 모듈입니다.

## 설계 규칙

1. AI 의존성이 없어도 `import truthound`가 동작해야 합니다.
2. `truthound.core`는 `truthound.ai`를 가져오지 않습니다.
3. AI 결과는 `.truthound/ai/`에, 적용된 검사 모음은 `.truthound/suites/`에 저장합니다.
4. 공급자, 대시보드, 승인 절차 없이도 Core 검증을 실행할 수 있습니다.
5. 기본 개인정보 보호 정책은 요약 정보만 허용합니다.

## 이 경계를 두는 이유

공급자, 프롬프트 형식, 검토 절차가 바뀌어도 검증 커널의 동작을 유지할 수 있습니다. 저장할 경로, 파일 형식, 전송에서 제외할 정보를 명시하므로 AI 모듈을 따로 감사할 수도 있습니다.

## 작업 공간 구성

| 경로 | 용도 |
| --- | --- |
| `.truthound/ai/proposals/` | 검사 모음 제안 |
| `.truthound/ai/analyses/` | 실행 분석 결과 |
| `.truthound/ai/approvals/approval-log.jsonl` | 승인 및 적용 이력 |
| `.truthound/suites/` | 검증 실행에 사용하는 승인된 검사 모음 |

## 사용 가능 여부 확인

루트 패키지에서 다음 함수를 호출하면 `truthound.ai`를 직접 가져오지 않고도 준비 상태를 확인할 수 있습니다.

- `has_ai_support() -> bool`
- `get_ai_support_status() -> AISupportStatus`

대시보드와 서비스는 이 공개 인터페이스를 이용해 공급자가 준비된 경우에만 AI 기능을 표시하거나 실행할 수 있습니다.
