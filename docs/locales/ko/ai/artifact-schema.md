# 저장되는 JSON 형식

Truthound AI는 제안과 분석 결과를 정해진 형식의 JSON 파일로 저장합니다.

## 주요 자료형

| 자료형 | 저장 내용 |
| --- | --- |
| `SuiteProposalArtifact` | 프롬프트에서 컴파일한 검사 모음 제안 |
| `RunAnalysisArtifact` | 검증 실행 한 건에 대한 운영 분석 |
| `ApprovalLogEvent` | 검토 및 적용 이력. 이벤트는 로그 끝에 추가합니다. |

## 버전 필드

- `schema_version`은 저장 형식의 호환성을 나타냅니다.
- `compiler_version`은 제안 또는 분석을 만든 컴파일러 버전을 나타냅니다.

두 버전을 분리해 저장하므로 컴파일러를 개선한 뒤에도 이전 파일을 읽을 수 있는지 별도로 점검할 수 있습니다.

## 저장 경로

| 경로 | 용도 |
| --- | --- |
| `.truthound/ai/proposals/{artifact_id}.json` | 제안 |
| `.truthound/ai/analyses/{artifact_id}.json` | 실행 분석 |
| `.truthound/ai/approvals/approval-log.jsonl` | 승인·적용 이벤트 |

확장자를 제외한 파일 이름은 `artifact_id`와 같아야 합니다. 지정된 디렉터리 밖을 가리키는 경로는 거부합니다.

## 읽기 호환성

제안 파일은 다음 버전을 읽을 수 있습니다.

- `phase0-schema-v1`
- `phase1-suggest-suite-v1`
- `phase1-suggest-suite-v2`

실행 분석 파일은 다음 버전을 읽을 수 있습니다.

- `phase0-schema-v1`
- `phase2-explain-run-v1`

진단 명령은 컴파일러 버전이 지원 목록에 있는지 검사합니다.
