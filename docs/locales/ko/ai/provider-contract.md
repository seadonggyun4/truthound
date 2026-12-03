# 공급자 인터페이스

Truthound AI는 공급자별 SDK를 구조화된 요청·응답 인터페이스로 감쌉니다.

## 주요 자료형

- `ProviderConfig`
- `StructuredProviderRequest`
- `StructuredProviderResponse`
- `AIProvider`

기본 공급자는 OpenAI입니다. 대시보드와 다른 소비자는 Truthound AI의 공개 인터페이스를 통해 공급자를 사용합니다.

## 공급자와 모델 선택 순서

공급자는 다음 순서로 선택합니다.

1. 호출자가 직접 전달한 공급자 인스턴스
2. 호출자가 지정한 공급자 설정
3. 기본 OpenAI 공급자

모델 이름은 다음 순서로 결정합니다.

1. 호출 인자로 지정한 모델
2. 공급자 설정에 기록된 모델
3. 환경 설정에서 찾은 모델

모델을 결정할 수 없으면 요청을 보내기 전에 설정 오류를 반환합니다.

## 오류 유형

- `ProviderConfigurationError`: 공급자 설정 오류
- `ProviderTransportError`: 전송 오류
- `ProviderResponseError`: 응답 오류

CLI나 대시보드는 공급자별 예외 메시지를 해석할 필요 없이 위 오류 유형에 따라 적절한 안내를 표시할 수 있습니다.
