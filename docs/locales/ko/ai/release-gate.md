# AI 동작 점검과 릴리스 기준

새 AI 기능을 릴리스하기 전에 다음 동작을 검증합니다.

## 릴리스 조건

- 컴파일한 제안의 내용을 사람이 검토할 수 있어야 합니다.
- 실행 분석은 데이터를 변경하지 않습니다.
- 승인과 적용은 명시적으로 수행합니다.
- 공급자 연동은 별도로 선택한 실제 호출 검사에서 확인합니다.
- AI 선택 패키지를 설치하지 않은 환경에서도 주요 Core 검증이 통과해야 합니다.

## 검증 범위

OpenAI를 실제로 호출하는 검사는 두 가지입니다.

- `suggest_suite(...)`로 제안 생성
- `explain_run(...)`으로 실행 분석

두 검사 모두 임시 작업 공간을 사용합니다. 환경 변수로 실행을 명시적으로 켜고, 모델 응답의 문구 대신 인터페이스가 요구하는 필수 동작을 검증합니다.

공급자 없이 실행하는 프롬프트 검사에는 다음 기준을 적용합니다.

- 한국어 기준 프롬프트 200개 이상
- 한국어·영어 혼합 프롬프트 50개 이상
- 모호한 프롬프트 50개 이상
- 기준 및 혼합 프롬프트 중 90% 이상이 `ready` 또는 `partial`
- 모호한 입력 중 95% 이상에서 추가 설명 요청
- 지원하지 않는 입력이나 잘못된 형식으로 인한 라우팅·컴파일러 비정상 종료 0건

실제 공급자 호출은 수동으로 실행합니다. 한 모델의 동작을 빠르게 확인하거나, `TRUTHOUND_AI_SMOKE_MODEL_MATRIX`로 여러 모델의 구조화 응답과 JSON 모드 지원을 비교할 수 있습니다.

```bash
TRUTHOUND_AI_RUN_LIVE_SMOKE=1 \
TRUTHOUND_AI_SMOKE_MODEL=gpt-5.4-mini \
truthound ai smoke openai
```

```bash
TRUTHOUND_AI_RUN_LIVE_SMOKE=1 \
TRUTHOUND_AI_SMOKE_MODEL_MATRIX='[{"model":"gpt-5.4-mini","expected_format":"json_schema"}]' \
truthound ai smoke openai-prompt-canary --json
```

## 수동 검사를 병행하는 이유

모델과 공급자 SDK 업데이트에 따라 구조화 응답 동작이 달라질 수 있습니다. 릴리스 검증에는 다음 항목을 사용합니다.

- API 계약 테스트
- `doctor` 진단
- 결정론적 프롬프트 검사
- 실제 공급자 호출 검사
- 선택 의존성 사용 가능 여부 검사
