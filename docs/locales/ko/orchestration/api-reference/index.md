---
title: "API 레퍼런스"
---

# API 레퍼런스

## 공유 런타임 API

### 엔진 생성

```python
from common.engines import EngineCreationRequest, create_engine
```

`create_engine(...)`을 문자열 엔진 이름이나 `EngineCreationRequest`과 함께 사용합니다.

### 런타임 컨텍스트

```python
from common.engines import PlatformRuntimeContext, AutoConfigPolicy, normalize_runtime_context
```

런타임 컨텍스트 개체를 사용하여 플랫폼, 연결 힌트, 소스 설명자 및 제로 구성 정책을 설명합니다.

### 데이터 소스 결정

```python
from common.engines import resolve_data_source
```

지원되는 정규화된 소스 종류:

- dataframe
- 지역 경로
- 원격 URI
- SQL
- callable
- 일반 객체

### 겸용성과 preflight

```python
from common.engines import build_compatibility_report, run_preflight
```

이러한 API는 엔진 결정, 직렬화 준비 상태 및 소스에 제공되지 않은 자격 증명이 필요한지 여부를 확인합니다.

## 결과 직렬화

```python
from common.serializers import serialize_result_wire
```

공유 와이어 형식은 플랫폼 패키지가 구축해야 하는 계약입니다.
