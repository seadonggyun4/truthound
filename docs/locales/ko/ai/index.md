# Truthound AI

Truthound AI는 자연어 요청과 검증 실행 결과를 사람이 검토할 수 있는 제안·분석 파일로 만듭니다. 검증은 기존의 `th.check()`, `ValidationRunResult`, 검사 모음과 실행 엔진을 그대로 사용합니다. 검토자는 제안을 읽고 승인·거절하고, 승인한 규칙을 적용할 수 있습니다.

## 주요 기능

- **제안 컴파일**. 프롬프트를 검사 모음 제안으로 변환해 저장합니다.
- **실행 분석**. 검증 실행에서 얻은 근거를 모아 운영 분석 결과를 저장합니다.
- **승인 및 적용**. 검토자가 상태를 전환해야 실제 검사 설정이 바뀝니다.
- **공급자와 개인정보 보호**. 공급자에게 전달할 수 있는 요약 항목을 제한하고 검사합니다.

3.1.3은 한국어, 영어, 두 언어가 섞인 요청을 공통된 검증 의도 후보로 정규화합니다. 공급자 응답의 구조를 검사하고, 지원하지 않거나 모호한 요청은 거절 이유와 함께 검토할 수 있도록 보관합니다.

## 설치와 공개 API

3.3.0부터 `ai` 선택 패키지에는 Pydantic 2.11 이상 3.0 미만이 필요합니다. `mcp`·`all`도 같은 범위를 사용합니다. 2.11 미만의 Pydantic 2.x를 사용 중이면 먼저 업그레이드하세요.

```bash
pip install truthound[ai]
```

루트 패키지에서 지원 상태를 확인한 뒤 제안을 생성할 수 있습니다.

```python
import truthound as th
import truthound.ai as thai

status = th.get_ai_support_status()
if status.ready:
    proposal = thai.suggest_suite(prompt="Require customer_id to be unique")
```

- `truthound.has_ai_support()`
- `truthound.get_ai_support_status()`
- `truthound.ai.suggest_suite(...)`
- `truthound.ai.explain_run(...)`
- `truthound.ai.approve_proposal(...)`
- `truthound.ai.reject_proposal(...)`
- `truthound.ai.apply_proposal(...)`

## 기능별 문서

- [AI와 검증 커널의 경계](system-boundary.md)
- [제안 컴파일러](proposal-compiler.md)
- [실행 분석 근거](run-analysis-evidence.md)
- [저장되는 JSON 형식](artifact-schema.md)
- [제안 승인과 적용](approval-apply.md)
- [개인정보 보호와 데이터 제외 규칙](privacy-redaction.md)
- [공급자 인터페이스](provider-contract.md)
- [프롬프트 처리와 검증](prompt-hardening.md)
- [동작 점검과 릴리스 기준](release-gate.md)

## 관련 문서

- [Python API 레퍼런스](../python-api/index.md)
- Truthound 워크플로우 문서
- [Truthound 3.1.3 릴리스 노트](../releases/truthound-3.1.3.md)
