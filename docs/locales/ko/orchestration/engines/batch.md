---
title: "배치 처리"
---

# 배치 처리

대규모 유효성 검사는 종종 단일의 열망적인 호출 대신 chunking, aggregation, worker control이 필요합니다. 엔진 계층은 해당 사용 사례에 대한 배치 실행기를 제공합니다.

## 주요 구성 요소

- `BatchExecutor`
- `AsyncBatchExecutor`
- `BatchConfig`
- `RowCountChunker`, `PolarsChunker` 및 `DatasetListChunker`와 같은 청커
- `LoggingBatchHook` 및 `MetricsBatchHook`과 같은 후크

## 기본 사용법

```python
from common.engines import BatchConfig, BatchExecutor, TruthoundEngine

engine = TruthoundEngine()
executor = BatchExecutor(engine, BatchConfig(batch_size=10000, max_workers=4))
result = executor.check_batch(large_dataframe, auto_schema=True)
```

## 일괄 실행을 사용할 때

- 하나의 간단한 인메모리 패스에 대해 데이터 세트가 너무 큽니다.
- 명시적 작업자와 청크 크기 제어가 필요함
- 연산자는 여러 청크에 걸쳐 집계된 결과를 원합니다.

## 운영 선택

선택:

- 더 간단한 실패 분석 또는 엄격한 자원 제한을 위한 순차적 실행
- 가능한 러너에서 대규모 워크로드를 병렬 실행
- 첫 번째 심각한 위반이 작업을 중지해야 할 때의 빠른 동작

## 관련 페이지

- [스트리밍 검증](streaming.md)
- [라이프사이클 관리](lifecycle.md)
